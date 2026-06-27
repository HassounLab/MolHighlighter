import torch
from dgllife.model import GCN
import dgl
from src.data.feature import get_from_batch
from types import SimpleNamespace
from src.data.feature import RepresentationFeature
from src.data.feature import FeatureGroup
from src.data.feature import MoleculeFeature

from src.model.GINE import GINE

class GCNModel(torch.nn.Module):

    def __init__(self, molecule_feature, gnn_channels, dropout, graph_proj_dim=None, pred_feature=None):
        super(GCNModel, self).__init__()

        use_pool = False
        if pred_feature is not None:
            assert type(pred_feature) == MoleculeFeature
            assert all( (isinstance(f, RepresentationFeature) or f is None) for f in [pred_feature.node_features, pred_feature.edge_features, pred_feature.graph_features])
            for feat in [pred_feature.node_features, pred_feature.edge_features, pred_feature.graph_features]:
                if feat is not None:
                    feat.dim = gnn_channels[-1]
            
            if pred_feature.graph_features is not None:
                use_pool = True

        self.molecule_feature = molecule_feature
        self.pred_feature = pred_feature

        self.hparam = SimpleNamespace(gnn_channels=gnn_channels, dropout=dropout, graph_proj_dim=graph_proj_dim, use_pool=use_pool)

        self.finished_construction = False
        if molecule_feature.is_complete():
            self.finish_construction()


    def _forward(self, dgl_graph, node_feat, edge_feat=None, graph_feat=None):
        if graph_feat is not None:
            if self.use_proj:
                graph_feat = self.proj_lin(graph_feat)
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        node_reps = self.gcn(dgl_graph, node_feat)

        if self.hparam.use_pool:
            graph_reps = self.pool(dgl_graph, node_reps)
            return node_reps, graph_reps
        else:
            return node_reps

    # NOTE: edge_reps may include self-loops if dgl-graph contains self loops
    def forward(self, mol_batch, rep_dict=None):
        dgl_graph = mol_batch.dgl_batch

        node_rep = get_from_batch(mol_batch.node_features, self.molecule_feature.node_features, rep_dict)
        edge_rep = get_from_batch(mol_batch.edge_features, self.molecule_feature.edge_features, rep_dict)
        graph_rep = get_from_batch(mol_batch.graph_features, self.molecule_feature.graph_features, rep_dict)


        if self.hparam.use_pool:
            node_rep, graph_rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
        else:
            node_rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
            graph_rep = None

        edge_rep = None

        if self.pred_feature is not None:
            if self.pred_feature.node_features is not None:
                rep_dict[self.pred_feature.node_features.name] = node_rep
            if self.pred_feature.edge_features is not None:
                src, dst = dgl_graph.edges()
                edge_rep =  (node_rep[src] + node_rep[dst]) / 2
                rep_dict[self.pred_feature.edge_features.name] = edge_rep
            if self.pred_feature.graph_features is not None:
                rep_dict[self.pred_feature.graph_features.name] = graph_rep
    
        return node_rep, edge_rep, graph_rep

    def finish_construction(self):
        if self.finished_construction:
            return

        gnn_channels = self.hparam.gnn_channels
        dropout = [self.hparam.dropout for _ in range(len(gnn_channels))]
        batchnorm = [True for _ in range(len(gnn_channels))]

        node_dim = self.molecule_feature.node_features.get_dim()

        if self.molecule_feature.graph_features is None:
            self.gcn = GCN(node_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
            self.use_graph_feat = False
        else:
            graph_dim = self.molecule_feature.graph_features.get_dim()

            if self.hparam.graph_proj_dim is None:
                self.gcn = GCN(node_dim + graph_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
                self.use_proj = False
            else:
                self.gcn = GCN(node_dim + self.hparam.graph_proj_dim, gnn_channels, batchnorm=batchnorm, dropout=dropout)
                self.proj_lin = torch.nn.Linear(graph_dim, self.hparam.graph_proj_dim)
                self.use_proj = True
            self.use_graph_feat = True

        if self.hparam.use_pool:
            self.pool = dgl.nn.pytorch.glob.MaxPooling()

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction

class GINEModel(torch.nn.Module):

    def __init__(self, molecule_feature, gnn_channels, dropout, graph_proj_dim=None, pred_feature=None):
        super(GINEModel, self).__init__()

        use_pool = False
        if pred_feature is not None:
            assert type(pred_feature) == MoleculeFeature
            assert all( (isinstance(f, RepresentationFeature) or f is None) for f in [pred_feature.node_features, pred_feature.edge_features, pred_feature.graph_features])
            for feat in [pred_feature.node_features, pred_feature.edge_features, pred_feature.graph_features]:
                if feat is not None:
                    feat.dim = gnn_channels[-1]
            
            if pred_feature.graph_features is not None:
                use_pool = True

        self.molecule_feature = molecule_feature
        self.pred_feature = pred_feature

        self.hparam = SimpleNamespace(gnn_channels=gnn_channels, dropout=dropout, graph_proj_dim=graph_proj_dim, use_pool=use_pool)

        self.finished_construction = False
        if molecule_feature.is_complete():
            self.finish_construction()


    def _forward(self, dgl_graph, node_feat, edge_feat, graph_feat=None):
        if graph_feat is not None:
            if self.use_proj:
                graph_feat = self.proj_lin(graph_feat)
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        node_reps = self.gine(dgl_graph, node_feat, edge_feat)

        if self.hparam.use_pool:
            graph_reps = self.pool(dgl_graph, node_reps)
            return node_reps, graph_reps
        else:
            return node_reps

    # NOTE: edge_reps may include self-loops if dgl-graph contains self loops
    def forward(self, mol_batch, rep_dict=None):
        dgl_graph = mol_batch.dgl_batch

        node_rep = get_from_batch(mol_batch.node_features, self.molecule_feature.node_features, rep_dict)
        edge_rep = get_from_batch(mol_batch.edge_features, self.molecule_feature.edge_features, rep_dict)
        graph_rep = get_from_batch(mol_batch.graph_features, self.molecule_feature.graph_features, rep_dict)

        if self.hparam.use_pool:
            node_rep, graph_rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
        else:
            node_rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
            graph_rep = None

        edge_rep = None

        if self.pred_feature is not None:
            if self.pred_feature.node_features is not None:
                rep_dict[self.pred_feature.node_features.name] = node_rep
            if self.pred_feature.edge_features is not None:
                src, dst = dgl_graph.edges()
                edge_rep =  (node_rep[src] + node_rep[dst]) / 2
                rep_dict[self.pred_feature.edge_features.name] = edge_rep
            if self.pred_feature.graph_features is not None:
                rep_dict[self.pred_feature.graph_features.name] = graph_rep
    
        return node_rep, edge_rep, graph_rep

    def finish_construction(self):
        if self.finished_construction:
            return

        gnn_channels = self.hparam.gnn_channels
        dropout = self.hparam.dropout

        node_dim = self.molecule_feature.node_features.get_dim()
        edge_dim = self.molecule_feature.edge_features.get_dim()

        if self.molecule_feature.graph_features is None:
            self.gine = GINE(node_dim, edge_dim, gnn_channels, dropout=dropout)
            self.use_graph_feat = False
        else:
            graph_dim = self.molecule_feature.graph_features.get_dim()

            if self.hparam.graph_proj_dim is None:
                self.gine = GINE(node_dim + graph_dim, edge_dim, gnn_channels, dropout=dropout)
                self.use_proj = False
            else:
                self.gine = GINE(node_dim + self.hparam.graph_proj_dim, edge_dim, gnn_channels, dropout=dropout)
                self.proj_lin = torch.nn.Linear(graph_dim, self.hparam.graph_proj_dim)
                self.use_proj = True
            self.use_graph_feat = True

        if self.hparam.use_pool:
            self.pool = dgl.nn.pytorch.glob.MaxPooling()

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction

class FLARE_GCN(torch.nn.Module):

    def __init__(self, molecule_feature, gnn_channels=[128, 256, 512], dropout=0.23234950970370824, graph_dim=None, pred_feature=None):
        super().__init__()

        if pred_feature is not None:
            pred_feature.dim = gnn_channels[-1]

        self.molecule_feature = molecule_feature
        self.pred_feature = pred_feature
        self.hparam = SimpleNamespace(gnn_channels=gnn_channels, dropout=dropout, graph_dim=graph_dim)

        self.finished_construction = False
        if molecule_feature.is_complete():
            self.finish_construction()


    def _forward(self, dgl_graph, node_feat, edge_feat=None, graph_feat=None):
        if graph_feat is not None:
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        return self.gcn(dgl_graph, node_feat)

    def forward(self, mol_batch, rep_dict=None):
        dgl_graph = mol_batch.dgl_batch

        
        node_rep = get_from_batch(mol_batch.node_features, self.molecule_feature.node_features, rep_dict)
        edge_rep = get_from_batch(mol_batch.edge_features, self.molecule_feature.edge_features, rep_dict)
        graph_rep = get_from_batch(mol_batch.graph_features, self.molecule_feature.graph_features, rep_dict)

        rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
        if self.pred_feature is not None:
            rep_dict[self.pred_feature.name] = rep

        return rep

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
        
    def finish_construction(self):
        if self.finished_construction:
            return

        gnn_channels = self.hparam.gnn_channels
        dropout_list = [self.hparam.dropout for _ in range(len(gnn_channels))]
        batchnorm_list = [True for _ in range(len(gnn_channels))]

        node_dim = self.molecule_feature.node_features.get_dim()
        self.gcn = GCN(node_dim, gnn_channels, batchnorm=batchnorm_list, dropout=dropout_list)

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction

class FLARE_GCN(torch.nn.Module):

    def __init__(self, molecule_feature, gnn_channels=[128, 256, 512], dropout=0.23234950970370824, graph_dim=None, pred_feature=None):
        super().__init__()

        if pred_feature is not None:
            pred_feature.dim = gnn_channels[-1]

        self.molecule_feature = molecule_feature
        self.pred_feature = pred_feature
        self.hparam = SimpleNamespace(gnn_channels=gnn_channels, dropout=dropout, graph_dim=graph_dim)

        self.finished_construction = False
        if molecule_feature.is_complete():
            self.finish_construction()


    def _forward(self, dgl_graph, node_feat, edge_feat=None, graph_feat=None):
        if graph_feat is not None:
            node_feat = torch.cat(
                [node_feat, graph_feat.repeat_interleave(dgl_graph.batch_num_nodes(), dim=0)],
                dim=-1
            )

        return self.gcn(dgl_graph, node_feat)

    def forward(self, mol_batch, rep_dict=None):
        dgl_graph = mol_batch.dgl_batch

        
        node_rep = get_from_batch(mol_batch.node_features, self.molecule_feature.node_features, rep_dict)
        edge_rep = get_from_batch(mol_batch.edge_features, self.molecule_feature.edge_features, rep_dict)
        graph_rep = get_from_batch(mol_batch.graph_features, self.molecule_feature.graph_features, rep_dict)

        rep = self._forward(dgl_graph, node_rep, edge_rep, graph_rep)
        if self.pred_feature is not None:
            rep_dict[self.pred_feature.name] = rep

        return rep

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
        
    def finish_construction(self):
        if self.finished_construction:
            return

        gnn_channels = self.hparam.gnn_channels
        dropout_list = [self.hparam.dropout for _ in range(len(gnn_channels))]
        batchnorm_list = [True for _ in range(len(gnn_channels))]

        node_dim = self.molecule_feature.node_features.get_dim()
        self.gcn = GCN(node_dim, gnn_channels, batchnorm=batchnorm_list, dropout=dropout_list)

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction
