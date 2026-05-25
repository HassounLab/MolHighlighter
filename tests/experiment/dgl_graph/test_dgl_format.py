import pytest
import dgllife
import dgl

from rdkit import Chem

class TestDGLGraph:

    def test_dgl_edge_index_batch_format(self):
        mols = [
            Chem.MolFromSmiles('CC'),
            Chem.MolFromSmiles('NNN'),
        ]

        for mol in mols:
            ...

        # get dgl graph
        # check edges into mask

        
