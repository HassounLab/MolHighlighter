import torch
from torch_scatter import scatter_max
from torch_scatter import scatter_min
from torch_scatter import scatter_add

class Metric:
    def __init__(self):
        pass

class PercentPerfectRankingMetric(Metric):

    def __init__(self, device):
        super(PercentPerfectRankingMetric, self).__init__()
        self.device = device

    def  __call__(self, ref_mol_batch, pred, labels):

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()
        idx = torch.arange(len(num_nodes_per_mol)).to(self.device).repeat_interleave(num_nodes_per_mol)

        lowest_pos_pred = scatter_min(
            5 * (1-labels) + pred,
            idx, dim=0
        )

        highest_neg_pred = scatter_max(
            -5 * labels + pred,
            idx, dim=0
        )

        num_pos = scatter_add(labels.to(torch.long), idx, dim=0)
        valid_mask = (num_pos > 0) & (num_pos < num_nodes_per_mol)

        if not torch.any(valid_mask):
            return torch.tensor(0).to(self.device)
        else:
            return torch.mean( (lowest_pos_pred > highest_neg_pred)[valid_mask] )
