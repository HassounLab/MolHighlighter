import torch
import os
import numpy as np
import pickle
import tqdm
import pandas as pd

from src.utils.aux import log


class Trainer:
    
    TRAIN = 0
    VALID = 1
    TEST = 2

    def __init__(self, model, lr, l2, max_epochs, patience, result_path, log_f, stderr, device):
        self.model = model.to(device)
        self.device = device
        
        self.result_path = result_path

        self.log_f = log_f
        self.stderr = stderr
        
        self.log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'valid_loss'])

        self.opt = torch.optim.Adam([{"params": self.model.parameters()}], lr=lr, weight_decay=l2)

        self.max_epochs = max_epochs
        self.patience = patience

        self.loss = torch.nn.BCELoss(reduction='none')
        
        self.epoch_losses = {'train_loss': [], 'valid_loss': []}
        self.epoch_batch_sizes_train = []
        self.epoch_batch_sizes_valid = []
        self.epoch_batch_sizes_test = []

    def setup_data(self, train_loader=None, valid_loader=None, test_loader=None):
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader

    def calculate_aggregate(self):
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


    def step(self, batch, split):
        batch['ref_mol'] = batch['ref_mol'].to(self.device)

        pred = self.model(batch).flatten()
        labels = batch['ref_mol'].ndata['label'].flatten()


        bce_loss = self.loss(pred, labels)
        num_nodes_per_mol = batch['ref_mol'].batch_num_nodes()
        bce_loss = (1/num_nodes_per_mol.repeat_interleave(num_nodes_per_mol)) * bce_loss
        bce_loss = torch.sum(bce_loss)
        bce_loss = bce_loss/len(num_nodes_per_mol)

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

        self.epoch_losses[f'{prefix}loss'].append(bce_loss.item())
        batch_size_list.append(len(num_nodes_per_mol))

        if split == Trainer.TRAIN:
            bce_loss.backward()
            self.opt.step()
            self.opt.zero_grad()

        return pred

    def build_iter(self, loader):
        iterable = enumerate(loader)
        iterable = tqdm.tqdm(iterable, leave=False, total=len(loader), file=self.stderr, bar_format='{desc:<5.5}{percentage:3.0f}%|{bar:50}{r_bar}')
        return iterable

    def fit(self):
        best_valid_loss = None
        best_valid_epoch = None

        for epoch in range(self.max_epochs):
            self.model.train()

            for batch_idx, train_batch in self.build_iter(self.train_loader):
                self.step(train_batch, Trainer.TRAIN)

            self.model.eval()
            
            for batch_idx, valid_batch in self.build_iter(self.valid_loader):
                self.step(valid_batch, Trainer.VALID)

            epoch_losses = self.calculate_aggregate()

            self.log_df.loc[len(self.log_df)] = epoch_losses | {'epoch': epoch}

            self.log_df.to_csv(os.path.join(self.result_path, 'logs.csv'))

            log_str = "epoch = %d; "%epoch
            for key in epoch_losses:
                log_str += "%s = %.3f; "%(key, epoch_losses[key])

            log(self.log_f, log_str)
            
            self.epoch_losses = {key:[] for key in self.epoch_losses}
            self.epoch_batch_sizes_train = []
            self.epoch_batch_sizes_valid = []
            self.epoch_batch_sizes_test = []

            if best_valid_loss is None:
                best_valid_loss = epoch_losses['valid_loss']
                best_valid_epoch = epoch
                self.save_model()
                log(self.log_f, 'saving new best model')
            elif epoch_losses['valid_loss'] < best_valid_loss:
                best_valid_loss = epoch_losses['valid_loss']
                best_valid_epoch = epoch
                self.save_model()
                log(self.log_f, 'saving new best model')

            if epoch-best_valid_epoch >= self.patience:
                log(self.log_f, 'paitence exceeded, ending early')
                break
            
    def save_model(self):
        file_path = os.path.join(self.result_path, 'best_model.pt')
        torch.save(self.model.state_dict(), file_path)

    def load_model(self, result_path):
        self.model.load_state_dict(torch.load(result_path))

    def run_infer(self, split):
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


        self.log_df = pd.DataFrame(columns=['epoch', f'{prefix}loss'])
        self.epoch_losses = {f'{prefix}loss': []}
        self.epoch_batch_sizes_train = []
        self.epoch_batch_sizes_valid = []
        self.epoch_batch_sizes_test = []

        save_preds = {}

        self.model.eval()
        for batch_idx, batch in self.build_iter(loader):
            preds = self.step(batch, split)
            num_nodes_per_mol = batch['ref_mol'].batch_num_nodes().cpu().numpy()

            start_i = 0
            for curr_ref_smile, curr_ref_spec_id, curr_query_spec_id, curr_num_nodes in zip(batch['ref_smiles'], batch['ref_spec_ids'], batch['query_spec_ids'], num_nodes_per_mol):
                end_i = start_i + curr_num_nodes
                save_preds[(curr_ref_smile, curr_ref_spec_id, curr_query_spec_id)] = preds.cpu().detach().numpy()[start_i:end_i]
                start_i = end_i

        epoch = 0
        
        epoch_losses = self.calculate_aggregate()
        self.log_df.loc[len(self.log_df)] = epoch_losses | {'epoch': epoch}
        self.log_df.to_csv(os.path.join(self.result_path, 'logs.csv'))

        log_str = "epoch = %d; "%epoch
        for key in epoch_losses:
            log_str += "%s = %.3f"%(key, epoch_losses[key])

        log(self.log_f, log_str)
        with open(os.path.join(self.result_path, 'preds.pkl'), 'wb') as f:
            pickle.dump(save_preds, f)
    
        
