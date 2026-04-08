from torch.utils.data import Dataset
from rdkit import Chem
import dgllife.utils as chemutils
import numpy as np
import torch

class MCSDataset(Dataset):

    def __init__(self, df, split_mcs, smile_pair_spec_list, pair_both_directions=False, element_list=('H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se')):
        
        super(MCSDataset, self).__init__()

        self.mol_cache = {} # smile to dgl

        self.element_list = list(element_list)

        self.spec_pair_ids = []
        self.smile_to_mol = {}
        self.smile_pair_mcs = {} 
        self.spec_to_smile = {}

        all_smiles = []

        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            if (smile1, smile2) not in smile_pair_spec_list:
                continue

            for spec1, spec2 in smile_pair_spec_list[(smile1, smile2)]:
                self.spec_to_smile[spec1] = smile1
                self.spec_to_smile[spec2] = smile2

            all_smiles.append(smile1)
            all_smiles.append(smile2)

        all_smiles = set(all_smiles)

        for smile in all_smiles:
            mol = Chem.MolFromSmiles(smile)
            inchi = Chem.MolToInchi(mol)
            mol = Chem.MolFromInchi(inchi)
            self.smile_to_mol[smile] = mol

        
        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            smarts = Chem.MolFromSmarts(split_mcs[(smile1, smile2)][0])
            
            if (smile1, smile2) not in smile_pair_spec_list:
                continue

            idx_list = [list(e) for e in self.smile_to_mol[smile1].GetSubstructMatches(smarts)]
            if len(idx_list) == 0:
                continue
            
            if pair_both_directions:
                idx_list_rev = [list(e) for e in self.smile_to_mol[smile2].GetSubstructMatches(smarts)]
                if len(idx_list_rev) == 0:
                    continue
                self.smile_pair_mcs[(smile1, smile2)] = idx_list
                self.smile_pair_mcs[(smile2, smile1)] = idx_list_rev
            else:
                self.smile_pair_mcs[(smile1, smile2)] = idx_list

            for spec1, spec2 in smile_pair_spec_list[(smile1, smile2)]:
                self.spec_pair_ids.append((spec1, spec2))

        self.pair_both_directions = pair_both_directions

    def __len__(self): # simple code
        if self.pair_both_directions:
            return len(self.spec_pair_ids)*2
        else:
            return len(self.spec_pair_ids)

    def get_dgl_features(self, mol): # copy-paste
        

        def atom_bond_type_one_hot(atom): # a one-hot specifying for each bond type if there is any bonds connecting to atom that belong to that type (can be multilabel)
            bs = atom.GetBonds()
            if len(bs) == 0:
                return [False for i in range(4)]
            else:
                bt = np.array([chemutils.bond_type_one_hot(b) for b in bs])
                return [any(bt[:, i]) for i in range(bt.shape[1])]

        def atom_type_one_hot(atom):
            return chemutils.atom_type_one_hot(
                atom, allowable_set = self.element_list, encode_unknown = True
            )

        atom_featurizer_funs = chemutils.ConcatFeaturizer([
                chemutils.atom_mass,
                atom_type_one_hot, 
                atom_bond_type_one_hot,
                chemutils.atom_degree_one_hot, 
                chemutils.atom_total_degree_one_hot,
                chemutils.atom_explicit_valence_one_hot,
                chemutils.atom_implicit_valence_one_hot,
                chemutils.atom_hybridization_one_hot,
                chemutils.atom_total_num_H_one_hot,
                chemutils.atom_formal_charge_one_hot,
                chemutils.atom_num_radical_electrons_one_hot,
                chemutils.atom_is_aromatic_one_hot,
                chemutils.atom_is_in_ring_one_hot,
                chemutils.atom_chiral_tag_one_hot
            ])

        atom_feats = chemutils.BaseAtomFeaturizer({ 
            "h": atom_featurizer_funs 
        })

        bond_feats = chemutils.BaseBondFeaturizer(
            featurizer_funcs = {
                'e': chemutils.ConcatFeaturizer([ chemutils.bond_type_one_hot ])
            }, 
            self_loop = True
        )

        g = chemutils.mol_to_bigraph(mol, node_featurizer=atom_feats, edge_featurizer=bond_feats, add_self_loop = True, num_virtual_nodes = 0)

        return g

    def __getitem__(self, idx): # retrieve entry spec entries, than get the smiles for each, then get the mcs for that pair (pick random entry).

        if self.pair_both_directions and idx >= len(self.spec_pair_ids):
            pair_i = idx - len(self.spec_pair_ids)
            flip_order = True
        else:
            pair_i = idx
            flip_order = False

        if flip_order:
            spec_ref_id = self.spec_pair_ids[pair_i][1]
            spec_query_id = self.spec_pair_ids[pair_i][0]

        else:
            spec_ref_id = self.spec_pair_ids[pair_i][0]
            spec_query_id = self.spec_pair_ids[pair_i][1]

        smile_ref = self.spec_to_smile[spec_ref_id]
        smile_query = self.spec_to_smile[spec_query_id]

        mcs_idx_list = self.smile_pair_mcs[(smile_ref, smile_query)]
        np.random.shuffle(mcs_idx_list)
        mcs_idx = torch.tensor(mcs_idx_list[0])

        if smile_ref not in self.mol_cache:
            dgl_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
            self.mol_cache[smile_ref] = dgl_mol
        else:
            dgl_mol = self.mol_cache[smile_ref]

        dgl_mol.ndata['label'] = torch.zeros(dgl_mol.num_nodes(), 1, dtype=torch.float)
        dgl_mol.ndata['label'][mcs_idx, :] = 1
              
        return {
            "ref_smile": smile_ref,
            "ref_mol": dgl_mol,
            "query_spec_id": spec_query_id,
            "ref_spec_id": spec_ref_id,
            "mcs_idx": mcs_idx
        }


# on structure pair per data point
# setting to enable multiple alignments
class AbstractMCSMoleculeWiseDataset(Dataset):
    """
    Parameters
    ----------
    split_df : DataFrame
        MassSpecGym like tsv dataframe of all spectra data 
    split_mcs : dict [tuple <str> [2], tuple <str, float> [2] ]
        dictionary of pairs of smiles that maps into a tuple of smarts of MCS and float for time it took to calculate. MCS which are None refer to pairs where MCS caclulation failred due to exceeding timeout. Contains only paris in this data split
    direction : int
        direction of MCS pairing, can be BOTH indicating either entry in pair can be used as reference, and SINGLE indicating only first element in pair cane be used as reference
    allow_multuple_alignment: bool
        when True, upon selection of a molecular pair will pick a random alignment as ground truth
    """

    def __init__(self, split_df, split_mcs):
        raise Exception('TODO')

    def get_ref_data(self, smile_ref):
        """
        Obtains all the data relevent to the reference smiles in a data pair. Could be just the molecular graph or also used to sample a refrence spectra and molecular graph, just spectra etc.

        Abstract function must be defined by inheriting classes
        """
        
        raise NotImplementedError("Subclasses must implement this method")

    def get_query_data(self, smile_query):
        """
        Obtains all the data relevent to the query smiles in a data pair. Could be just the molecular graph or also used to sample a query spectra and molecular graph, just spectra etc.

        Abstract function must be defined by inheriting classes
        """
        raise NotImplementedError("Subclasses must implement this method")

    def __getitem__(self, idx):
        """
        Obtains a pair of structures by sampling, gets 2 smiles and one random MCS atoms
        """
        raise Exception('TODO')

    def __len__(self):
        """
        Obtains the size of the dataset
        """
        raise Exception('TODO')

    def collate(self, batch):
        raise NotImplementedError("Subclasses must implement this method")

# TODO: class for one spectra pair per data point
class AbstractMCSSpectraWiseDataset(Dataset):
    def __init__(self):
        pass

# TODO: dataset for molecule-molecule

# TODO: dataset for molecule-molecule,molecule_fragments

# TODO: dataset for spectra-molecule



