import torch
from dgllife.model import GCN
import dgl

class JointCrossAttentionGCNModel(torch.nn.Module):

    def __init__(self, node_dim, gnn_channels, dropout, graph_dim=None, graph_proj_dim=None, use_pool=False):
        super(JointCrossAttentionGCNModel, self).__init__()

        

    # forward pass: run gcn one layer at a time, and then do cross attention after each layer, also need support residuals yourself

class GCNModel(torch.nn.Module):
    def __init__(self, node_dim, gnn_channels, dropout, graph_dim=None, graph_proj_dim=None, use_pool=False):
        super(GCNModel, self).__init__()

        dropout = [dropout for _ in range(len(gnn_channels))]
        batchnorm = [True for _ in range(len(gnn_channels))]

        if graph_dim is None:
            self.gcn = GCN(node_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
            self.use_graph_feat = False

        else:
            if graph_proj_dim is None:
                self.gcn = GCN(node_dim + graph_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
                self.use_proj = False
            else:
                self.gcn = GCN(node_dim + graph_proj_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
                self.proj_lin = torch.nn.Linear(graph_dim, graph_proj_dim)
                self.use_proj = True
            self.use_graph_feat = True

        self.use_pool = use_pool
        if use_pool:
            self.pool = dgl.nn.pytorch.glob.MaxPooling()

    def _forward(self, dgl_graph, node_feat, edge_feat=None, graph_feat=None):
        if graph_feat is not None:
            if self.use_proj:
                graph_feat = self.proj_lin(graph_feat)
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        node_reps = self.gcn(dgl_graph, node_feat)

        if self.use_pool:
            graph_reps = self.pool(dgl_graph, node_reps)
            return graph_reps
        else:
            return node_reps

    def forward(self, mol_batch, node_rep=None, graph_rep=None):
        dgl_graph = mol_batch.dgl_batch
        
        if node_rep is None:
            node_feats = dgl_graph.ndata['h']
            
            if mol_batch.extra_node_features is not None:
                node_feats = torch.cat([node_feats, mol_batch.extra_node_features], dim=-1)
        else:
            node_feats = node_rep

        return self._forward(dgl_graph, node_feats, dgl_graph.edata['h'], graph_rep)

class FLARE_GCN(torch.nn.Module):

    def __init__(self, node_dim=78, gnn_channels=[128, 256, 512], dropout=0.23234950970370824, graph_dim=None):
        super().__init__()

        dropout_list = [dropout for _ in range(len(gnn_channels))]
        batchnorm_list = [True for _ in range(len(gnn_channels))]
        self.gcn = GCN(node_dim, gnn_channels, batchnorm = batchnorm_list, dropout = dropout_list)

    def _forward(self, dgl_graph, node_feat, edge_feat=None, graph_feat=None):
        if graph_feat is not None:
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        return self.gcn(dgl_graph, node_feat)

    def forward(self, mol_batch, graph_rep=None):
        dgl_graph = mol_batch.dgl_batch
        return self._forward(dgl_graph, dgl_graph.ndata['h'], dgl_graph.edata['h'], graph_rep)

    def load_pretrained(self, device, model_ckpt):
        pretrain_path = model_ckpt 
        state_dict = torch.load(pretrain_path, map_location=device)['state_dict']
        
        fix_state_dict = {}

        for key in state_dict:
            if 'mol_enc_model.GNN.' == key[:len('mol_enc_model.GNN.')]:
                splits = key.split('.')
                splits = ['gcn'] + splits[2:]
                new_key = '.'.join(splits)
                fix_state_dict[new_key] = state_dict[key]
                
        self.load_state_dict(fix_state_dict, strict=True)
        
