import torch
import torch.nn as nn
import torch.nn.functional as F

from dgl.nn import GINEConv


class GINELayer(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        edge_dim,
        dropout=0.0,
        learn_eps=True,
    ):
        super(GINELayer, self).__init__()

        mlp = nn.Linear(in_dim, out_dim)
        self.edge_proj = nn.Linear(edge_dim, in_dim)

        self.conv = GINEConv(
            apply_func=mlp,
            learn_eps=learn_eps,
        )

        self.bn = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)
        if in_dim == out_dim:
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Linear(in_dim, out_dim)

    def forward(self, g, node_feat, edge_feat):
        edge_feat = self.edge_proj(edge_feat)
        res_node_feat = node_feat

        node_feat = self.conv(g, node_feat, edge_feat)
        node_feat = self.bn(node_feat)
        node_feat = F.relu(node_feat)

        node_feat = self.residual_layer(res_node_feat) + node_feat

        node_feat = self.dropout(node_feat)
        return node_feat


class GINE(nn.Module):
    def __init__(
        self,
        node_in_dim,
        edge_in_dim,
        hidden_dims,
        dropout=0.1
    ):
        super(GINE, self).__init__()

        dim_sizes = [node_in_dim] + hidden_dims

        self.layers = nn.ModuleList([
            GINELayer(
                in_dim=in_dim,
                out_dim=out_dim,
                edge_dim=edge_in_dim,
                dropout=dropout
            )
            for in_dim, out_dim in zip(dim_sizes[:-1], dim_sizes[1:])
        ])


    def forward(self, g, node_feat, edge_feat):
        for layer in self.layers:
            node_feat = layer(g, node_feat, edge_feat)

        return node_feat
