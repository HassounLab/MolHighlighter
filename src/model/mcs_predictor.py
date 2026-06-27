import torch
from types import SimpleNamespace
from src.data.feature import FeatureGroup
from src.data.feature import RepresentationFeature
from src.data.feature import MoleculeFeature
from src.data.feature import get_from_batch


class NodeMLPPredictor(torch.nn.Module):
    def __init__(self, input_feature, hidden_dims, dropout):
        super(NodeMLPPredictor, self).__init__()

        if isinstance(input_feature, MoleculeFeature):
            assert input_feature.node_features is not None
            assert input_feature.edge_features is None

        self.input_feature = input_feature
        

        self.hparam = SimpleNamespace(hidden_dims=hidden_dims, dropout=dropout)

        self.finished_construction = False
        if input_feature.is_complete():
            self.finish_construction()

    def forward(self, batch, rep_dict=None):
        if isinstance(self.input_feature, MoleculeFeature):
            node_feats = get_from_batch(None, self.input_feature.node_features, rep_dict)
            graph_feats = get_from_batch(None, self.input_feature.graph_features, rep_dict)
            
            if graph_feats is None:
                x = node_feats
            else:
                dgl_batch = batch.ref_mol_batch.dgl_batch
                graph_feats = graph_feats.repeat_interleave(dgl_batch.batch_num_nodes(), dim=0)
                x = torch.cat([node_feats, graph_feats], dim=-1)
        else:
            x = get_from_batch(None, self.input_feature, rep_dict)

        return self.lin(x)

    def finish_construction(self):
        if self.finished_construction:
            return

        if isinstance(self.input_feature, MoleculeFeature):
            in_dim = 0
            for feat in [self.input_feature.node_features, self.input_feature.graph_features]:
                if feat is not None:
                    in_dim += feat.get_dim()
        else:
            in_dim = self.input_feature.get_dim()

        layer_sizes = [in_dim] + self.hparam.hidden_dims

        self.lin = torch.nn.Sequential()
        for curr_size, next_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.lin.append(torch.nn.Linear(curr_size, next_size))
            self.lin.append(torch.nn.ReLU())
            self.lin.append(torch.nn.Dropout(self.hparam.dropout))

        self.lin.append(torch.nn.Linear(layer_sizes[-1], 1))
        self.lin.append(torch.nn.Sigmoid())

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction

class NumAtomsMLP(torch.nn.Module):
    def __init__(self, input_feature, hidden_dims, dropout, num_atoms):
        super(NumAtomsMLP, self).__init__()

        if isinstance(input_feature, MoleculeFeature):
            assert input_feature.node_features is not None
            assert input_feature.edge_features is None

        self.input_feature = input_feature
        self.hparam = SimpleNamespace(hidden_dims=hidden_dims, dropout=dropout, num_atoms=num_atoms)

        self.finished_construction = False
        if input_feature.is_complete():
            self.finish_construction()

    def forward(self, batch, rep_dict=None):
        if isinstance(self.input_feature, MoleculeFeature):
            node_feats = get_from_batch(None, self.input_feature.node_features, rep_dict)
            graph_feats = get_from_batch(None, self.input_feature.graph_features, rep_dict)
            
            if graph_feats is None:
                x = node_feats
            else:
                dgl_batch = batch.ref_mol_batch.dgl_batch
                graph_feats = graph_feats.repeat_interleave(dgl_batch.batch_num_nodes(), dim=0)
                x = torch.cat([node_feats, graph_feats], dim=-1)
        else:
            x = get_from_batch(None, self.input_feature, rep_dict)

        return self.lin(x)

    def finish_construction(self):
        if self.finished_construction:
            return

        if isinstance(self.input_feature, MoleculeFeature):
            in_dim = 0
            for feat in [self.input_feature.node_features, self.input_feature.graph_features]:
                if feat is not None:
                    in_dim += feat.get_dim()
        else:
            in_dim = self.input_feature.get_dim()

        layer_sizes = [in_dim] + self.hparam.hidden_dims

        self.lin = torch.nn.Sequential()
        for curr_size, next_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.lin.append(torch.nn.Linear(curr_size, next_size))
            self.lin.append(torch.nn.ReLU())
            self.lin.append(torch.nn.Dropout(self.hparam.dropout))

        self.lin.append(torch.nn.Linear(layer_sizes[-1], self.hparam.num_atoms+1))
        self.lin.append(torch.nn.Softmax())

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction
