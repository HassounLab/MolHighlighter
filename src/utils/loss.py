import torch
from typing import Any
from sklearn.metrics import average_precision_score as APS
from torch.nn.utils.rnn import pad_sequence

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
    TRAINABLE = True
    MINIMIZE = True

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
    TRAINABLE = True
    MINIMIZE = True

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
    TRAINABLE = True
    MINIMIZE = True

    def __init__(self, loss_weight):
        self.ce_loss = torch.nn.CrossEntropyLoss()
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
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]

        ce_loss = self.ce_loss(pred, gt_k-1 )

        return ce_loss, ce_loss * self.loss_weight

class EarthMoverK:

    LOSS_TYPE = 'k-class'
    TRAINABLE = True
    MINIMIZE = True

    def __init__(self, loss_weight):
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
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]


        pred_k = torch.arange(pred.shape[1]).unsqueeze(0).repeat(pred.shape[0], 1).to(pred.device)
        pred_k += 1

        pred_prob = torch.nn.functional.softmax(pred, dim=-1)

        loss = torch.abs(pred_k - gt_k.unsqueeze(1)) * pred_prob
        loss = torch.sum(loss, dim=1)
        loss = torch.mean(loss)

        return loss, loss * self.loss_weight

class AccuracyArgmaxK:
    LOSS_TYPE = 'k-class'
    TRAINABLE = False
    MINIMIZE = False

    def __init__(self):
        pass

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred_k = pred

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]

        start_i = torch.cat([torch.tensor([0], device=last_i.device), last_i[:-1] + 1])

        pred_k = torch.argmax(pred_k, dim=-1) + 1  # k count from 0 (this case only, other lines are counting from 1)
        pred_k = torch.minimum(pred_k, num_nodes_per_mol)  # can't pick more atoms than the mol has

        res = torch.mean( (pred_k == gt_k).to(torch.float) )

        return res, res

class NodeAP:

    LOSS_TYPE = 'node-likelihood'
    TRAINABLE = False
    MINIMIZE = False

    def __init__(self):
        pass

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()

        padded_pred = pad_sequence(pred.split(num_nodes_per_mol.cpu().numpy().tolist()), batch_first=True, padding_value=float('-inf'))
        padded_pred = torch.nn.functional.softmax(padded_pred, dim=-1)
        
        padded_gt = pad_sequence(labels.split(num_nodes_per_mol.cpu().numpy().tolist()), batch_first=True, padding_value=0.0)

        padded_pred = padded_pred.detach().cpu().numpy()
        padded_gt = padded_gt.detach().cpu().numpy()

        res = APS(padded_gt, padded_pred, average='samples')
        res = torch.tensor(res)

        return res, res

class PerfectRank:

    LOSS_TYPE = 'node-likelihood'
    TRAINABLE = False
    MINIMIZE = False

    def __init__(self):
        pass

    def __call__(self, ref_mol_batch: Any, pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()

        B = num_nodes_per_mol.shape[0]
        T = pred.shape[0]
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        start_i = torch.cat([torch.tensor([0], device=last_i.device), last_i[:-1] + 1])

        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]

        gt_end_i = start_i + (gt_k-1)

        mol_id = torch.repeat_interleave(torch.arange(B, device=pred.device), num_nodes_per_mol)
        start_per_atom = start_i[mol_id]

        # sort labels by pred, keep entries in same molecule partition togethor.
        # mol_id is the primary key (gap of 2 > max pred range) so partitions stay contiguous and
        # ordered; -pred is the secondary key so the highest-scoring atom comes first within a mol.
        order = torch.argsort(mol_id.to(pred.dtype) * 2.0 - pred)
        sorted_pos = (labels > 0.5).to(pred.dtype)[order]
        cum_pred = torch.cumsum(sorted_pos, dim=0)

        intersection = cum_pred[gt_end_i]
        intersection[1:] -= cum_pred[start_i[1:] - 1]
        
        res = torch.mean( (intersection == gt_k).to(torch.float) )

        return res, res

class IOUArgmaxK:
    LOSS_TYPE = 'node-likelihood,k-class'
    TRAINABLE = False
    MINIMIZE = False

    def __init__(self):
        pass

    def __call__(self, ref_mol_batch, pred, pred_k, labels):
        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k
        gt_k[1:] = gt_k[1:] - gt_k[:-1]

        start_i = torch.cat([torch.tensor([0], device=last_i.device), last_i[:-1] + 1])

        pred_k = torch.argmax(pred_k, dim=-1)  # k count from 0 (this case only, other lines are counting from 1)
        pred_k = torch.minimum(pred_k, num_nodes_per_mol - 1)  # can't pick more atoms than the mol has
        pred_k_i = start_i + pred_k  # flattened index of the last atom inside each mol's top-k

        # sort atoms by descending pred, but keep entries in same molecule partition togethor.
        # mol_id is the primary key (gap of 2 > max pred range) so partitions stay contiguous and
        # ordered; -pred is the secondary key so the highest-scoring atom comes first within a mol.
        mol_id = torch.repeat_interleave(
            torch.arange(num_nodes_per_mol.shape[0], device=pred.device), num_nodes_per_mol)
        order = torch.argsort(mol_id.to(pred.dtype) * 2.0 - pred)
        sorted_pos = (labels > 0.5).to(pred.dtype)[order]

        # cumsum the predicted-positive labels seen so far, then read it at each top-k boundary and
        # subtract the running total just before the partition to keep only this mol's contribution.
        cum_pred = torch.cumsum(sorted_pos, dim=0)
        cum_before = torch.zeros_like(cum_pred[:num_nodes_per_mol.shape[0]]) # exclude totals from prior molecules
        cum_before[1:] = cum_pred[start_i[1:] - 1]
        intersection = cum_pred[pred_k_i] - cum_before

        iou = intersection/(gt_k + (pred_k+1) - intersection)

        res = torch.mean(iou)

        return res, res


class ExpectedIOUAtK:

    LOSS_TYPE = 'node-likelihood,k-class'
    TRAINABLE = False
    MINIMIZE = False

    def __init__(self):
        pass

    def __call__(self, ref_mol_batch, pred, pred_k, labels):
        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()
        B = num_nodes_per_mol.shape[0]
        T = pred.shape[0]
        last_i = torch.cumsum(num_nodes_per_mol, dim=0)-1
        start_i = torch.cat([torch.tensor([0], device=last_i.device), last_i[:-1] + 1])

        cum_k = torch.cumsum(labels > 0.5, dim=0)[last_i]
        gt_k = cum_k.clone()
        gt_k[1:] = gt_k[1:] - cum_k[:-1]  # per-mol ground-truth count

        # per-atom molecule id (partition order) and the partition start broadcast back to atoms
        mol_id = torch.repeat_interleave(torch.arange(B, device=pred.device), num_nodes_per_mol)
        start_per_atom = start_i[mol_id]

        # sort labels by pred, keep entries in same molecule partition togethor.
        # mol_id is the primary key (gap of 2 > max pred range) so partitions stay contiguous and
        # ordered; -pred is the secondary key so the highest-scoring atom comes first within a mol.
        order = torch.argsort(mol_id.to(pred.dtype) * 2.0 - pred)
        sorted_pos = (labels > 0.5).to(pred.dtype)[order]

        # calc k of each partition: the K achieved at each atom is its 1-indexed rank within the
        # partition, i.e. picking top-K means picking the first K atoms.
        k_per_atom = torch.arange(T, device=pred.device) - start_per_atom + 1

        # cumsum the num labels seen so far for intersection, then subtract the running total just
        # before the partition to keep only cumsum in partition -> intersection at each K.
        cum_pred = torch.cumsum(sorted_pos, dim=0)
        cum_before = torch.zeros(B, dtype=cum_pred.dtype, device=pred.device)
        cum_before[1:] = cum_pred[start_i[1:] - 1]
        inter_per_atom = cum_pred - cum_before[mol_id]

        # calc iou at each k
        gt_per_atom = gt_k[mol_id].to(pred.dtype)
        iou = inter_per_atom / (gt_per_atom + k_per_atom - inter_per_atom)

        # prob of each k = pred_k[:, K-1]; renorm prob of each k by taking only top K <= num_atoms
        # in mol (gather valid columns per atom, then renormalise the mass over each partition).
        # valid K for each atom is 1..num_nodes_per_mol of its molecule; ignore logits past that.
        max_k = num_nodes_per_mol[mol_id]
        k_idx = k_per_atom - 1
        valid = k_idx < max_k
        # gather the logit for each atom's K, then mask out-of-range K so they get zero mass.
        logit_k = pred_k[mol_id, k_idx.clamp(max=pred_k.shape[1] - 1)]
        logit_k = logit_k.masked_fill(~valid, float('-inf'))
        # softmax over each molecule partition (stable: subtract per-partition max).
        part_max = torch.full((B,), float('-inf'), dtype=pred.dtype, device=pred.device)
        part_max = part_max.scatter_reduce(0, mol_id, logit_k, reduce='amax')
        prob = torch.exp(logit_k - part_max[mol_id])
        denom = torch.zeros(B, dtype=pred.dtype, device=pred.device).scatter_add_(0, mol_id, prob)
        prob = prob / (denom[mol_id] + 1e-12)

        # multiply iou by prob of each k, scatter_sum per batch, average result
        exp_iou = torch.zeros(B, dtype=pred.dtype, device=pred.device).scatter_add_(0, mol_id, iou * prob)

        res = torch.mean(exp_iou)
        return res, res
