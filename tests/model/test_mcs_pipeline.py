import pytest

from src.model.mcs_pipeline import MCSModel
from src.model.mol_encoder import GCNModel
from src.model.spec_encoder import DreaMSEmbeddings
from src.model.mcs_predictor import NodeMLPPredictor

import dgllife.utils as chemutils
from rdkit import Chem
import dgl
import torch

class TestMCSModel:

    def test_forward(self):
        ref_spec_ids = ['MassSpecGymID0000001', 'MassSpecGymID0000002']
        query_spec_ids = ['MassSpecGymID0000003', 'MassSpecGymID0000004']

        spec_enc = DreaMSEmbeddings('../../results/pretrained_reps/dreams_emb.pkl', 'cpu')
        mol_enc = GCNModel(node_dim=3, gnn_channels=[5, 7, 2], dropout=0.15, graph_dim=1024)
        mlp_pred = NodeMLPPredictor(node_emb_dim=2, hidden_dims=[2], dropout=0.15)

        model = MCSModel(spec_enc, mol_enc, mlp_pred)

        g1 = chemutils.mol_to_bigraph(Chem.MolFromSmiles('CCC'), add_self_loop = True, num_virtual_nodes = 0)
        g2 = chemutils.mol_to_bigraph(Chem.MolFromSmiles('C=O'), add_self_loop = True, num_virtual_nodes = 0)

        g1.ndata['h'] = torch.tensor([
            [1.0, 5, 2],
            [3, 2, 1],
            [1, 1, 2]
        ])

        g2.ndata['h'] = torch.tensor([
            [2.0, 2, 2],
            [3, 1, 2]
        ])

        g = dgl.batch([g1, g2])

        batch = {'ref_mol':g, 'query_spec_ids': query_spec_ids, 'ref_spec_ids': ref_spec_ids}

        assert model(batch).shape == torch.Size([5, 1]) 
