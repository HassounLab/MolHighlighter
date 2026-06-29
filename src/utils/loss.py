import torch
from typing import Any

class NodeLevelBCELoss:
    """Node-level binary cross-entropy loss normalised by molecule size.

    Each atom's BCE contribution is divided by the number of atoms in its
    molecule so that large molecules do not dominate the gradient, then the
    per-molecule scores are averaged across the batch.

    Attributes
    ----------
    loss_weight : float
        Scalar multiplied onto the loss before it is returned as the
        backward-pass target.
    loss : torch.nn.BCELoss
        Underlying element-wise BCE criterion.
    """

    LOSS_TYPE = 'node-likelihood'

    def __init__(self, loss_weight: float) -> None:
        """Store the loss weight and instantiate the BCE criterion.

        Parameters
        ----------
        loss_weight : float
            Scale factor applied to the loss returned for backpropagation.
        """
        self.loss_weight = loss_weight
        self.loss = torch.nn.BCELoss(reduction='none')

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the normalised BCE loss for a batch of molecules.

        Parameters
        ----------
        ref_mol_batch : MolBatch
            Molecule batch exposing a ``dgl_batch`` attribute whose
            ``batch_num_nodes()`` returns per-molecule node counts.
        pred : torch.Tensor
            Flattened model predictions for all atoms, shape
            ``[T_total_atoms]``.
        labels : torch.Tensor
            Flattened ground-truth labels, shape ``[T_total_atoms]``.

        Returns
        -------
        bce_loss : torch.Tensor
            Scalar loss value (molecule-size-normalised, batch-averaged).
        weighted_loss : torch.Tensor
            ``bce_loss`` scaled by ``self.loss_weight``; used as the
            backpropagation target.
        """
        # pred/gt : [T_total_atoms x 1]

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()

        bce_loss = self.loss(pred, labels)
        bce_loss = (1/num_nodes_per_mol.repeat_interleave(num_nodes_per_mol)) * bce_loss

        bce_loss = torch.sum(bce_loss)
        bce_loss = bce_loss/len(num_nodes_per_mol)

        return bce_loss, bce_loss * self.loss_weight

class RCSMSELoss:
    """Node-level binary cross-entropy loss normalised by molecule size.

    Each atom's BCE contribution is divided by the number of atoms in its
    molecule so that large molecules do not dominate the gradient, then the
    per-molecule scores are averaged across the batch.

    Attributes
    ----------
    loss_weight : float
        Scalar multiplied onto the loss before it is returned as the
        backward-pass target.
    loss : torch.nn.BCELoss
        Underlying element-wise BCE criterion.
    """

    LOSS_TYPE = 'node-likelihood'

    def __init__(self, loss_weight: float, device) -> None:
        """Store the loss weight and instantiate the BCE criterion.

        Parameters
        ----------
        loss_weight : float
            Scale factor applied to the loss returned for backpropagation.
        """
        self.loss_weight = loss_weight
        self.loss = torch.nn.MSELoss(reduction='none')

        self.device = device

    def _batch_sum(self, data, batch_size):
        cum_sizes = torch.cumsum(batch_size, dim=0)
        cum_sum_data = torch.cumsum(data, dim=0)
        cum_sum_per_sample =  cum_sum_data[cum_sizes-1]
        cum_sum_per_sample[cum_sizes-1 < 0] = 0
        cum_sum_per_sample = torch.concat([torch.tensor([0]).to(self.device), cum_sum_per_sample])

        res = cum_sum_per_sample[1:] - cum_sum_per_sample[:-1]

        return res

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the normalised BCE loss for a batch of molecules.

        Parameters
        ----------
        ref_mol_batch : MolBatch
            Molecule batch exposing a ``dgl_batch`` attribute whose
            ``batch_num_nodes()`` returns per-molecule node counts.
        pred : torch.Tensor
            Flattened model predictions for all atoms, shape
            ``[T_total_atoms]``.
        labels : torch.Tensor
            Flattened ground-truth labels, shape ``[T_total_atoms]``.

        Returns
        -------
        bce_loss : torch.Tensor
            Scalar loss value (molecule-size-normalised, batch-averaged).
        weighted_loss : torch.Tensor
            ``bce_loss`` scaled by ``self.loss_weight``; used as the
            backpropagation target.
        """
        # pred/gt : [T_total_atoms x 1]

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()

        pred_rcs = self._batch_sum(pred, num_nodes_per_mol)
        gt_rcs = self._batch_sum(labels, num_nodes_per_mol)

        pred_rcs = pred_rcs.unsqueeze(0)
        gt_rcs = gt_rcs.unsqueeze(0)

        mse_loss = self.loss(pred_rcs, gt_rcs)
        mse_loss = torch.mean(mse_loss)

        return mse_loss, mse_loss * self.loss_weight

class MultiClassK:

    LOSS_TYPE = 'k-class'

    def __init__(self, loss_weight):
        self.ce_loss = CrossEntropyLoss()
        self.loss_weight = loss_weight

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the normalised BCE loss for a batch of molecules.

        Parameters
        ----------
        ref_mol_batch : MolBatch
            Molecule batch exposing a ``dgl_batch`` attribute whose
            ``batch_num_nodes()`` returns per-molecule node counts.
        pred : torch.Tensor
            Flattened model predictions for all atoms, shape
            ``[T_total_atoms]``.
        labels : torch.Tensor
            Flattened ground-truth labels, shape ``[T_total_atoms]``.
        """

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()
        last_i = cumsum(sizes, dim=0)-1
        cum_k = cumsum(x, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]

        ce_loss = self.ce_loss( torch.log(pred + 1e-8), gt_k-1 )

        return ce_loss, ce_loss * self.loss_weight
