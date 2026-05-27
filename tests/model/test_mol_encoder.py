import pytest

from src.model.mol_encoder import GCNModel
import dgllife.utils as chemutils
from rdkit import Chem
import dgl

import torch

class TestGCNModel:

    def test_node_conv(self):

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

        gcn = GCNModel(node_dim=3, gnn_channels=[5, 7, 2], dropout=0.15)
        gcn(g, g.ndata['h'])

    def test_node_graph_conv(self):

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

        graph_rep = torch.tensor([
            [2.0,1],
            [1,3]
        ])

        gcn = GCNModel(node_dim=3, gnn_channels=[5, 7, 2], dropout=0.15, graph_dim=2)
        gcn(g, g.ndata['h'], graph_rep)
        
        
        
