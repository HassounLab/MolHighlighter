import torch
import os
import numpy as np
import pickle
import tqdm
import pandas as pd

from src.utils.aux import log

import time
from datetime import timedelta
from typing import TYPE_CHECKING, Callable, IO, Optional

if TYPE_CHECKING:
    from src.data.batch import MCSBatch


class Trainer:
    """Training manager for PyTorch models with early stopping and checkpointing.

    Handles the full training loop over train/validation splits, tracks
    per-batch losses, applies early stopping based on validation loss, and
    saves the best model checkpoint to disk.

    Attributes
    ----------
    TRAIN : int
        Integer constant identifying the training split.
    VALID : int
        Integer constant identifying the validation split.
    TEST : int
        Integer constant identifying the test split.
    """

    TRAIN = 0
    VALID = 1
    TEST = 2

    def __init__(
        self,
        model: torch.nn.Module,
        model_dict: dict[str, torch.nn.Module],
        loss_dict: dict[str, Callable],
        lr: float,
        lr_flare: float,
        l2: float,
        max_epochs: int,
        patience: int,
        result_path: str,
        log_f: IO,
        stderr: IO,
        device: torch.device,
        best_metric: str = None,
    ) -> None:
        """Initialize the Trainer and configure optimizer parameter groups.

        Models in ``model_dict`` with names ``'flare_formula'`` or
        ``'flare_gcn'`` are assigned ``lr_flare``; all other parameters
        (including the primary ``model``) use ``lr``.

        Parameters
        ----------
        model : torch.nn.Module
            An MCS pipeline model from mcs_pipelines.py, which runs all models from `model_dict` togethor to form a final prediction
        model_dict : dict of {str, torch.nn.Module}
            Named sub-models that are composed by `model` to make the prediction. 
        loss_dict : dict of {str, callable}
            Named loss functions; each callable must return
            ``(scalar_value, loss_tensor)``.
        lr : float
            Learning rate for all non-flare models.
        lr_flare : float
            Learning rate for flare-specific model parameters.
        l2 : float
            L2 weight-decay coefficient for the Adam optimizer.
        max_epochs : int
            Maximum number of training epochs before stopping.
        patience : int
            Number of epochs without validation improvement before early stop.
        result_path : str
            Directory where logs and model checkpoints are written.
        log_f : file-like
            File handle used by :func:`src.utils.aux.log` for text logging.
        stderr : file-like
            File handle used as the tqdm progress-bar output stream.
        device : torch.device
            Device to which all models are moved.
        best_metric : str
            Name of metric in loss function to use for early stopping and saving models
        """
        self.model = model.to(device)
        self.model_dict = model_dict
        for model_name in model_dict:
            model_dict[model_name] = model_dict[model_name].to(device)
        self.device = device
        
        self.result_path = result_path

        self.log_f = log_f
        self.stderr = stderr
        
        self.log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'valid_loss'] + [f'train_{curr_loss_name}' for curr_loss_name in loss_dict] + [f'valid_{curr_loss_name}' for curr_loss_name in loss_dict])

        model_params = list(self.model.parameters())
        flare_params = []
        for model_name in self.model_dict:
            if model_name in ['flare_formula', 'flare_gcn']:
                flare_params += list(self.model_dict[model_name].parameters())
            else:
                model_params += list(self.model_dict[model_name].parameters())

        self.opt = torch.optim.Adam([{"params": model_params, 'lr': lr}, {"params": flare_params, 'lr': lr_flare}], weight_decay=l2)

        self.max_epochs = max_epochs
        self.patience = patience

        #self.loss = torch.nn.BCELoss(reduction='none')
        self.loss_dict = loss_dict
        
        self.epoch_losses = {'train_loss': [], 'valid_loss': []}
        for key in loss_dict:
            self.epoch_losses[f'train_{key}'] = []
            self.epoch_losses[f'valid_{key}'] = []

        self.epoch_batch_sizes_train = []
        self.epoch_batch_sizes_valid = []
        self.epoch_batch_sizes_test = []
        self.best_metric = best_metric

    def setup_data(
        self,
        train_loader: Optional[torch.utils.data.DataLoader] = None,
        valid_loader: Optional[torch.utils.data.DataLoader] = None,
        test_loader: Optional[torch.utils.data.DataLoader] = None,
    ) -> None:
        """Attach data loaders for each split.

        Parameters
        ----------
        train_loader : DataLoader, optional
            Loader for the training split.
        valid_loader : DataLoader, optional
            Loader for the validation split.
        test_loader : DataLoader, optional
            Loader for the test split.
        """
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader

    def calculate_aggregate(self) -> dict[str, float]:
        """Computes the loss averaged across all data-points in the entire dataset, by usign per-batch average losses and batch sizes to re-calculate epoch-wide averages

        Reads ``self.epoch_losses`` and the corresponding
        ``epoch_batch_sizes_*`` lists to produce a weighted mean for each
        tracked loss key.

        Returns
        -------
        res : dict of {str, float}
            Mapping from each loss key (e.g. ``'train_loss'``) to its
            weighted-average scalar value over the epoch.

        Raises
        ------
        Exception
            If a loss key has an unrecognised prefix (not ``'train'``,
            ``'valid'``, or ``'test'``).
        """
        res = {}
        for key in self.epoch_losses:
            prefix = key.split('_')[0]
            if prefix == 'train':
                batch_sizes = self.epoch_batch_sizes_train
            elif prefix == 'valid':
                batch_sizes = self.epoch_batch_sizes_valid
            elif prefix == 'test':
                batch_sizes = self.epoch_batch_sizes_test
            else:
                raise Exception(f'Unexpected prefix invalid {prefix}')


            res[key] = np.sum(np.array(batch_sizes) * np.array(self.epoch_losses[key]))/np.sum(batch_sizes)

        return res


    def step(self, batch: "MCSBatch", split: int) -> torch.Tensor:
        """Run a single forward pass (and backward pass for training).

        Computes predictions, evaluates all losses in ``self.loss_dict``,
        appends per-batch loss values to ``self.epoch_losses``, and—when
        ``split`` is ``Trainer.TRAIN``—performs the backward pass and
        optimizer step.

        Parameters
        ----------
        batch : src.data.batch.MCSBatch
            Batch object containing data to run through the model
        split : int
            One of ``Trainer.TRAIN``, ``Trainer.VALID``, or ``Trainer.TEST``. Train split will run back-propegation

        Returns
        -------
        pred : torch.Tensor
            Flattened model predictions for all nodes in the batch.

        Raises
        ------
        Exception
            If ``split`` is not one of the three recognised constants.
        """
        batch.set_device(self.device)

        if split == Trainer.TRAIN:
            prefix = 'train_'
            batch_size_list = self.epoch_batch_sizes_train
        elif split == Trainer.VALID:
            prefix = 'valid_'
            batch_size_list = self.epoch_batch_sizes_valid
        elif split == Trainer.TEST:
            prefix = 'test_'
            batch_size_list = self.epoch_batch_sizes_test
        else:
            raise Exception(f'invalid split value: {split}')

        if self.model.mlp_pred_k_name is None:
            pred_node_likelihood = self.model(batch, rep_dict={}).flatten()
        else:
            if self.model.PRED_NODE:
                pred_node_likelihood, pred_k_likelihood = self.model(batch, rep_dict={})
                pred_node_likelihood = pred_node_likelihood.flatten()
            else:
                pred_k_likelihood = self.model(batch, rep_dict={})

        labels = batch.ref_mol_batch.dgl_batch.ndata['label'].flatten()

        total_loss = 0

        for loss_name in self.loss_dict:
            if self.loss_dict[loss_name].LOSS_TYPE == 'node-likelihood':
                curr_loss_value, curr_loss = self.loss_dict[loss_name](batch.ref_mol_batch, pred_node_likelihood, labels) 
            elif self.loss_dict[loss_name].LOSS_TYPE == 'k-class':
                curr_loss_value, curr_loss = self.loss_dict[loss_name](batch.ref_mol_batch, pred_k_likelihood, labels) 
            elif self.loss_dict[loss_name].LOSS_TYPE == 'node-likelihood,k-class':
                curr_loss_value, curr_loss = self.loss_dict[loss_name](batch.ref_mol_batch, pred_node_likelihood, pred_k_likelihood, labels) 
            else:
                raise Exception(f'Unknown loss type: {self.loss_dict[loss_name].LOSS_TYPE}')

            self.epoch_losses[f'{prefix}{loss_name}'].append(curr_loss_value.item())

            if self.loss_dict[loss_name].TRAINABLE:
                total_loss += curr_loss

        num_nodes_per_mol = batch.ref_mol_batch.dgl_batch.batch_num_nodes()

        self.epoch_losses[f'{prefix}loss'].append(total_loss.item())
        batch_size_list.append(len(num_nodes_per_mol))

        if split == Trainer.TRAIN:
            total_loss.backward()
            self.opt.step()
            self.opt.zero_grad()

        if self.model.mlp_pred_k_name is None:
            return pred_node_likelihood
        elif not self.model.PRED_NODE:
            return pred_k_likelihood
        else:
            return pred_node_likelihood, pred_k_likelihood

    def build_iter(self, loader: torch.utils.data.DataLoader) -> tqdm.tqdm:
        """Wrap a data loader in an enumerated tqdm progress bar. Used to manage tqdm to stderr so it does not clog up our file of error messages

        Parameters
        ----------
        loader : DataLoader
            Data loader to iterate over.

        Returns
        -------
        iterable : tqdm.tqdm
            Enumerated, progress-bar-wrapped iterator over ``loader``.
        """
        iterable = enumerate(loader)
        iterable = tqdm.tqdm(iterable, leave=False, total=len(loader), file=self.stderr, bar_format='{desc:<5.5}{percentage:3.0f}%|{bar:50}{r_bar}')
        return iterable

    def fit(self) -> None:
        """Train the model with early stopping on validation loss.

        Iterates up to ``self.max_epochs`` epochs. Each epoch runs a full
        training pass followed by a validation pass, logs aggregate losses to
        ``logs.csv`` under ``self.result_path``, and saves a checkpoint
        whenever validation loss improves. Stops early if no improvement is
        seen for ``self.patience`` consecutive epochs.
        """
        best_valid_metric = None
        best_valid_epoch = None

        for epoch in range(self.max_epochs):
            start_time = time.time()

            self.model.train()
            for model_name in self.model_dict:
                self.model_dict[model_name].train()

            for batch_idx, train_batch in self.build_iter(self.train_loader):
                self.step(train_batch, Trainer.TRAIN)

            self.model.eval()
            for model_name in self.model_dict:
                self.model_dict[model_name].eval()
            
            for batch_idx, valid_batch in self.build_iter(self.valid_loader):
                self.step(valid_batch, Trainer.VALID)

            epoch_losses = self.calculate_aggregate()

            self.log_df.loc[len(self.log_df)] = epoch_losses | {'epoch': epoch}

            self.log_df.to_csv(os.path.join(self.result_path, 'logs.csv'))

            time_duration = time.time() - start_time

            log_str = "epoch = %d (%s); "%(epoch, str(timedelta(seconds=int(time_duration))))
            for key in epoch_losses:
                print(key, epoch_losses[key])
                log_str += "%s = %.3f; "%(key, epoch_losses[key])

            log(self.log_f, log_str)
            
            self.epoch_losses = {key:[] for key in self.epoch_losses}
            self.epoch_batch_sizes_train = []
            self.epoch_batch_sizes_valid = []
            self.epoch_batch_sizes_test = []

            if self.best_metric is None:
                curr_metric = epoch_losses['valid_loss']
                minimize_metric = True
            else:
                curr_metric = epoch_losses[f'valid_{self.best_metric}']
                minimize_metric = self.loss_dict[self.best_metric].MINIMIZE

            if best_valid_metric is None:
                best_valid_metric = curr_metric
                best_valid_epoch = epoch
                self.save_model()
                log(self.log_f, 'saving new best model')
            elif curr_metric < best_valid_metric and minimize_metric:
                best_valid_metric = curr_metric
                best_valid_epoch = epoch
                self.save_model()
                log(self.log_f, 'saving new best model')
            elif curr_metric > best_valid_metric and not minimize_metric:
                best_valid_metric = curr_metric
                best_valid_epoch = epoch
                self.save_model()
                log(self.log_f, 'saving new best model')

            if epoch-best_valid_epoch >= self.patience:
                log(self.log_f, 'paitence exceeded, ending early')
                break
            
    def save_model(self) -> None:
        """Save the current model and auxiliary model state dicts to disk.

        Writes a single ``.pt`` file at
        ``<result_path>/best_model.pt`` containing the state dicts of
        ``self.model`` and all models in ``self.model.model_dict``.
        """
        file_path = os.path.join(self.result_path, 'best_model.pt')
        model_params = {'model': self.model.state_dict()}
        for model_name in self.model.model_dict:
            model_params[model_name] = self.model.model_dict[model_name].state_dict()
        torch.save(model_params, file_path)

    def load_model(self, result_path: str) -> None:
        """Load model and auxiliary model weights from a checkpoint file.

        Parameters
        ----------
        result_path : str
            Path to the ``.pt`` checkpoint file produced by
            :meth:`save_model`.
        """
        if result_path is None:
            return

        model_params = torch.load(result_path)
        self.model.load_state_dict(model_params['model'])
        for model_name in self.model.model_dict:
            if model_name not in model_params:
                print(f'no checkpoint for {model_name}')
                continue
            self.model.model_dict[model_name].load_state_dict(model_params[model_name])

    def run_infer(self, split: int) -> None:
        """Run inference on a single split and persist predictions.

        Sets all models to eval mode, iterates over the requested loader,
        accumulates node-level predictions keyed by
        ``(ref_smiles, ref_spec_id, query_spec_id)``, writes aggregate losses
        to ``logs.csv``, and serialises the prediction dict to ``preds.pkl``
        under ``self.result_path``.

        Parameters
        ----------
        split : int
            One of ``Trainer.TRAIN``, ``Trainer.VALID``, or ``Trainer.TEST``.

        Raises
        ------
        Exception
            If ``split`` is not one of the three recognised constants.
        """
        log(self.log_f, 'starting inference:')
        # run each step, saving loss
        # create a df of the average of just this
        # accumulate predictions as dict (smile1, spec1, spec2) -> probability tensor of that molecule
        if split == Trainer.TRAIN:
            prefix = 'train_'
            loader = self.train_loader
        elif split == Trainer.VALID:
            prefix = 'valid_'
            loader = self.valid_loader
        elif split == Trainer.TEST:
            prefix = 'test_'
            loader = self.test_loader
        else:
            raise Exception(f'invalid split value: {split}')


        loss_names = [f'{prefix}loss'] + [f'{prefix}{loss_name}' for loss_name in self.loss_dict]

        self.log_df = pd.DataFrame(columns=['epoch'] + loss_names)
        
        self.epoch_losses = {loss_name: [] for loss_name in loss_names}
        self.epoch_batch_sizes_train = []
        self.epoch_batch_sizes_valid = []
        self.epoch_batch_sizes_test = []

        save_node_preds = {}
        save_k_preds = {}

        self.model.eval()
        for model_name in self.model_dict:
            self.model_dict[model_name].eval()

        for batch_idx, batch in self.build_iter(loader):
            if self.model.mlp_pred_k_name is None:
                pred_node_likelihood = self.step(batch, split)
            else:
                pred_node_likelihood, pred_k_likelihood = self.step(batch, split)


            num_nodes_per_mol = batch.ref_mol_batch.dgl_batch.batch_num_nodes().cpu().numpy()

            i = 0
            start_i = 0
            for curr_ref_smile, curr_ref_spec_id, curr_query_spec_id, curr_num_nodes in zip(batch.ref_mol_batch.smiles, batch.ref_spec_batch.spec_id, batch.query_spec_batch.spec_id, num_nodes_per_mol):
                end_i = start_i + curr_num_nodes
                save_node_preds[(curr_ref_smile, curr_ref_spec_id, curr_query_spec_id)] = pred_node_likelihood.cpu().detach().numpy()[start_i:end_i]
                if self.model.mlp_pred_k_name is not None:
                    save_k_preds[(curr_ref_smile, curr_ref_spec_id, curr_query_spec_id)] = pred_k_likelihood[i].cpu().detach().numpy()
                start_i = end_i
                i += 1

        epoch = 0
        
        epoch_losses = self.calculate_aggregate()
        self.log_df.loc[len(self.log_df)] = epoch_losses | {'epoch': epoch}
        self.log_df.to_csv(os.path.join(self.result_path, 'logs.csv'))

        log_str = "epoch = %d; "%epoch
        for key in epoch_losses:
            log_str += "%s = %.3f"%(key, epoch_losses[key])

        log(self.log_f, log_str)
        with open(os.path.join(self.result_path, 'preds.pkl'), 'wb') as f:
            pickle.dump(save_node_preds, f)
        if self.model.mlp_pred_k_name is not None:
            with open(os.path.join(self.result_path, 'preds_k.pkl'), 'wb') as f:
                pickle.dump(save_k_preds, f)
    
        
