import torch
from dgllife.model import GCN

class GCNModel(torch.nn.Module):
    def __init__(self, node_dim, gnn_channels, dropout, graph_dim=None):
        super(GCNModel, self).__init__()

        dropout = [dropout for _ in range(len(gnn_channels))]
        batchnorm = [True for _ in range(len(gnn_channels))]

        if graph_dim is None:
            self.gcn = GCN(node_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
            self.use_graph_feat = False

        else:
            self.gcn = GCN(node_dim + graph_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
            self.use_graph_feat = True

    def forward(self, dgl_graph, node_feat, graph_feat=None):
        if graph_feat is not None:
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        return self.gcn(dgl_graph, node_feat)

class GraphTransformer:
    def __init__(self):
        pass
