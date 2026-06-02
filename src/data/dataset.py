from torch.utils.data import Dataset
from rdkit import Chem
import dgllife.utils as chemutils
import numpy as np
import torch
import os
import json

from src.utils.formula import formula_str_to_dict
from src.utils.formula import formula_dict_to_str

import tqdm
import re

class MolMCSDataset(Dataset):
    def __init__(self, split_mcs, pair_both_directions=False, element_list=('H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se')):

        super(MolMCSDataset, self).__init__()

        #self.mol_cache = {}
        self.element_list = list(element_list)

        self.smile_pairs = []
        self.smile_to_mol = {}
        self.smile_pair_mcs = {}

        all_smiles = []
        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            all_smiles.append(smile1)
            all_smiles.append(smile2)

        all_smiles = set(all_smiles)

        for smile in all_smiles:
            mol = Chem.MolFromSmiles(smile)
            Chem.Kekulize(mol, clearAromaticFlags=True)
            #inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
            self.smile_to_mol[smile] = mol

        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            smarts = Chem.MolFromSmarts(split_mcs[(smile1, smile2)][0])
            Chem.Kekulize(smarts, clearAromaticFlags=True)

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

            self.smile_pairs.append((smile1, smile2))

        self.pair_both_directions = pair_both_directions

    def __len__(self): # simple code
        if self.pair_both_directions:
            return len(self.smile_pairs)*2
        else:
            return len(self.smile_pairs)

    def get_dgl_features(self, mol): # copy-paste
        

        def atom_bond_type_one_hot(atom): # a one-hot specifying for each bond type if there is any bonds connecting to atom that belong to that type (can be multilabel)
            bs = atom.GetBonds()
            if len(bs) == 0:
                return [False for i in range(4)]
            else:
                bt = np.array([chemutils.bond_type_one_hot(b) for b in bs])
                return [any(bt[:, i]) for i in range(bt.shape[1])]

        def atom_type_one_hot(atom):
            ele_list_copy = [ele for ele in self.element_list]
            return chemutils.atom_type_one_hot(
                atom, allowable_set = ele_list_copy, encode_unknown = True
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
                'h': chemutils.ConcatFeaturizer([ chemutils.bond_type_one_hot ])
            }, 
            self_loop = True
        )

        g = chemutils.mol_to_bigraph(mol, node_featurizer=atom_feats, edge_featurizer=bond_feats, add_self_loop = True, num_virtual_nodes = 0, canonical_atom_order=False)

        return g

    def __getitem__(self, idx): # retrieve entry spec entries, than get the smiles for each, then get the mcs for that pair (pick random entry).

        if self.pair_both_directions and idx >= len(self.smile_pairs):
            pair_i = idx - len(self.smile_pairs)
            flip_order = True
        else:
            pair_i = idx
            flip_order = False

        if flip_order:
            smile_ref = self.smile_pairs[pair_i][1]
            smile_query = self.smile_pairs[pair_i][0]

        else:
            smile_ref = self.smile_pairs[pair_i][0]
            smile_query = self.smile_pairs[pair_i][1]

        mcs_idx_list = self.smile_pair_mcs[(smile_ref, smile_query)]
        np.random.shuffle(mcs_idx_list)
        mcs_idx = torch.tensor(mcs_idx_list[0])

        #if smile_ref not in self.mol_cache:
        #    ref_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
        #    self.mol_cache[smile_ref] = ref_mol.clone()
        #else:
        #    ref_mol = self.mol_cache[smile_ref].clone()
        ref_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 

        ref_mol.ndata['label'] = torch.zeros(ref_mol.num_nodes(), 1, dtype=torch.float)
        ref_mol.ndata['label'][mcs_idx, :] = 1

        #if smile_query not in self.mol_cache:
        #    query_mol = self.get_dgl_features(self.smile_to_mol[smile_query]) 
        #    self.mol_cache[smile_query] = query_mol.clone()
        #else:
        #    query_mol = self.mol_cache[smile_query].clone()
        query_mol = self.get_dgl_features(self.smile_to_mol[smile_query]) 
        

        returns = {
            "ref_smile": smile_ref,
            "ref_mol": ref_mol,
            "query_smile": smile_query,
            "query_mol": query_mol,
            "mcs_idx": mcs_idx
        }

        return returns

class InferenceMCSDataset(Dataset):

    def __init__(self, test_df, spec_pairs, subformula_path=None, add_precursor_peak=True, precursor_intensity=1.1, norm_stats=None, element_list=('H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se')):
        super(InferenceMCSDataset, self).__init__()
    
        self.add_precursor_peak = add_precursor_peak
        self.precursor_intensity = precursor_intensity
        self.element_list = list(element_list)

        self.spec_to_smile = {} # contains other spectra which our dataset will filter out for
        self.smile_to_mol = {}
        self.spec_data = {}

        self.norm_stats = norm_stats

        unique_spec = []

        #TODO: populate spec to smile and smile to mol, also get spectra data as subformulas
        for i, row in test_df.iterrows():
            #if np.isnan(row['smiles'].item()):
            #    continue

            spec_id = row['identifier']
            smile = row['smiles']
            unique_spec.append(spec_id)

            if row['smiles'] == float('nan'):
                continue

            try:
                mol = Chem.MolFromSmiles(smile)

                self.spec_to_smile[spec_id] = smile
                self.smile_to_mol[smile] = mol
            except:
                pass

        if subformula_path is None:
            self.use_subformula = False
        else:
            self.use_subformula = True

        self.spec_pair_ids = spec_pairs

        unique_spec = np.unique(unique_spec)

        curr_df = test_df[test_df.identifier.isin(unique_spec)]
        for i,row in tqdm.tqdm(curr_df.iterrows(), total=len(curr_df)):
            spec_id = row['identifier']
            prec_mz = row['precursor_mz']
            formula = row['formula']

            mzs = None
            formulas = None
            intensities = None

            try:
                with open(os.path.join(subformula_path, spec_id+'.json')) as f:
                    data = json.load(f)
                mzs = np.array(data['output_tbl']['mz'])
                formulas = np.array(data['output_tbl']['formula'])
                intensities = np.array(data['output_tbl']['ms2_inten'])

            except:
                mzs = None
                formulas = None
                intensities = None

            if mzs is None:
                mzs = np.array([prec_mz])
                intensities = np.array([precursor_intensity])
                formulas = np.array([formula])
            else:
            
                if formula not in formulas and add_precursor_peak:
                    mzs = np.concatenate([mzs, [prec_mz]])
                    formulas = np.concatenate([formulas, [formula]])
                    intensities = np.concatenate([intensities, [precursor_intensity]])
                elif formula in formulas:
                    idx = np.where(formulas == formula)[0][0]
                    intensities[idx] = precursor_intensity

            sort_idx = intensities.argsort()[::-1]
            sort_idx = sort_idx[:50]
            mzs = mzs[sort_idx]
            intensities = intensities[sort_idx]
            formulas = formulas[sort_idx]

            sort_idx = mzs.argsort()
            mzs = mzs[sort_idx]
            intensities = intensities[sort_idx]
            formulas = formulas[sort_idx]

            #peak_idx = np.where( (mzs <= self.norm_stats['max_mz']) & (mzs >= 10) )[0]
            peak_idx = np.where( (mzs <= self.norm_stats['max_mz'])  )[0]
            intensities = intensities[peak_idx]
            formulas = formulas[peak_idx]
            mzs = mzs[peak_idx]

            self.spec_data[spec_id] = {
                'formula_mz': mzs,
                'formulas': formulas,
                'formula_intensities': intensities
            }

    def __len__(self): 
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
            ele_list_copy = [ele for ele in self.element_list]
            return chemutils.atom_type_one_hot(
                atom, allowable_set = ele_list_copy, encode_unknown = True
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
                'h': chemutils.ConcatFeaturizer([ chemutils.bond_type_one_hot ])
            }, 
            self_loop = True
        )

        g = chemutils.mol_to_bigraph(mol, node_featurizer=atom_feats, edge_featurizer=bond_feats, add_self_loop = True, num_virtual_nodes = 0, canonical_atom_order=False)

        return g

    def get_spec_features(self, spec_id, get_flare_norm=False):
        curr_spec_entry = self.spec_data[spec_id]

        mzs = curr_spec_entry['formula_mz']
        formulas = curr_spec_entry['formulas']
        intensities = curr_spec_entry['formula_intensities']

        if len(formulas) == 1 and np.isnan(formulas[0]):
            formula_vector = np.zeros((len(formulas), len(self.element_list)))

        else:

            ele_to_idx = {ele:i for i,ele in enumerate(self.element_list)}
            if get_flare_norm:
                norm_vec = np.array([self.norm_stats['flare_formula'][ele] for ele in self.element_list])

            else:
                norm_vec = np.array([self.norm_stats['formula'][ele] for ele in self.element_list])

            formula_vector = np.zeros((len(formulas), len(self.element_list)))

            for i,formula in enumerate(formulas):
                for (e, ct) in re.findall('([A-Z][a-z]*)([0-9]*)', formula):
                    ct = 1 if ct == "" else int(ct)

                    if e not in ele_to_idx:
                        continue

                    formula_vector[i][ele_to_idx[e]] += ct

            formula_vector = formula_vector / norm_vec.reshape((1, -1))

        return mzs, intensities, formula_vector
        
        
    def __getitem__(self, idx): # retrieve entry spec entries, than get the smiles for each, then get the mcs for that pair (pick random entry).

        pair_i = idx

        spec_ref_id = self.spec_pair_ids[pair_i][0]
        spec_query_id = self.spec_pair_ids[pair_i][1]

        smile_ref = self.spec_to_smile[spec_ref_id]

        mcs_idx = np.arange(self.smile_to_mol[smile_ref].GetNumAtoms())
        mcs_idx = torch.tensor(mcs_idx)

        dgl_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
        #if smile_ref not in self.mol_cache:
        #    dgl_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
        #    self.mol_cache[smile_ref] = dgl_mol.clone()
        #else:
        #    dgl_mol = self.mol_cache[smile_ref].clone()

        dgl_mol.ndata['label'] = torch.zeros(dgl_mol.num_nodes(), 1, dtype=torch.float)
        dgl_mol.ndata['label'][mcs_idx, :] = 1

        returns = {
            "ref_smile": smile_ref,
            "ref_mol": dgl_mol,
            "query_spec_id": spec_query_id,
            "ref_spec_id": spec_ref_id,
            "mcs_idx": mcs_idx
        }

        if self.use_subformula:
            ref_mz, ref_intensities, ref_formula_vector = self.get_spec_features(spec_ref_id)
            returns['ref_spec_mz'] = ref_mz
            returns['ref_spec_intensities'] = ref_intensities
            returns['ref_spec_formulas'] = ref_formula_vector
            _, _, ref_formula_vector = self.get_spec_features(spec_ref_id, get_flare_norm=True)
            returns['ref_spec_formulas_flare'] = ref_formula_vector

            query_mz, query_intensities, query_formula_vector = self.get_spec_features(spec_query_id)
            returns['query_spec_mz'] = query_mz
            returns['query_spec_intensities'] = query_intensities
            returns['query_spec_formulas'] = query_formula_vector
            _, _, query_formula_vector = self.get_spec_features(spec_query_id, get_flare_norm=True)
            returns['query_spec_formulas_flare'] = query_formula_vector

        return returns

        
 
#TODO: support track total pairs, support track spec per smile, on get item extract based on index, the spec based on index, to determine which pair to get for both forward and reverse       

class MCSDataset(Dataset):

    def __init__(self, df, split_mcs, smile_pair_spec_list, subformula_path=None, add_precursor_peak=True, precursor_intensity=1.1,  pair_both_directions=False, norm_stats=None, element_list=('H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se')):

        # split_mcs = None: only use one direction and pair with 
        
        super(MCSDataset, self).__init__()

        print(element_list)


        self.add_precursor_peak = add_precursor_peak
        self.precursor_intensity = precursor_intensity

        #self.mol_cache = {} # smile to dgl

        self.element_list = list(element_list)

        self.spec_pair_ids = []
        self.smile_to_mol = {}
        self.smile_pair_mcs = {} 
        self.spec_to_smile = {} # contains other spectra which our dataset will filter out for

        self.spec_data = {}

        self.norm_stats = norm_stats

        all_smiles = []

        if subformula_path is None:
            self.use_subformula = False
        else:
            self.use_subformula = True

        missing_skipped = 0
        no_specs_skipped = 0
        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                missing_skipped += 1
                continue

            if (smile1, smile2) not in smile_pair_spec_list:
                no_specs_skipped += 1
                continue

            for spec1, spec2 in smile_pair_spec_list[(smile1, smile2)]:
                self.spec_to_smile[spec1] = smile1
                self.spec_to_smile[spec2] = smile2

            all_smiles.append(smile1)
            all_smiles.append(smile2)
        print('missing skipped', missing_skipped)
        print('no spec skipped', no_specs_skipped)
        print('total smile pairs:', len(split_mcs))
                
        all_smiles = set(all_smiles)

        for smile in all_smiles:
            mol = Chem.MolFromSmiles(smile)
            #Chem.Kekulize(mol, clearAromaticFlags=True)
            #inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
            self.smile_to_mol[smile] = mol

        
        unique_spec = []
        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            smarts = Chem.MolFromSmarts(split_mcs[(smile1, smile2)][0])
            #Chem.Kekulize(smarts, clearAromaticFlags=True)
            
            if (smile1, smile2) not in smile_pair_spec_list:
                continue

            #idx_list = [list(e) for e in self.smile_to_mol[smile1].GetSubstructMatches(smarts)]
            idx_list = self.get_mcs_idx(smile1, smarts)
            if len(idx_list) == 0:
                continue
            
            if pair_both_directions:
                #idx_list_rev = [list(e) for e in self.smile_to_mol[smile2].GetSubstructMatches(smarts)]
                idx_list_rev = self.get_mcs_idx(smile2, smarts)
                if len(idx_list_rev) == 0:
                    continue
                self.smile_pair_mcs[(smile1, smile2)] = idx_list
                self.smile_pair_mcs[(smile2, smile1)] = idx_list_rev
                
            else:
                self.smile_pair_mcs[(smile1, smile2)] = idx_list

            #print('ENTER:', len(smile_pair_spec_list[(smile1, smile2)]))

            for spec1, spec2 in smile_pair_spec_list[(smile1, smile2)]:
                self.spec_pair_ids.append((spec1, spec2))
                unique_spec.append(spec1)
                unique_spec.append(spec2)

        unique_spec = list(set(unique_spec))

        curr_df = df[df.identifier.isin(unique_spec)]
        for i,row in tqdm.tqdm(curr_df.iterrows(), total=len(curr_df)):
            spec_id = row['identifier']
            prec_mz = row['precursor_mz']
            formula = row['formula']

            mzs = None
            formulas = None
            intensities = None

            try:
                with open(os.path.join(subformula_path, spec_id+'.json')) as f:
                    data = json.load(f)
                mzs = np.array(data['output_tbl']['mz'])
                formulas = np.array(data['output_tbl']['formula'])
                intensities = np.array(data['output_tbl']['ms2_inten'])

            except:
                mzs = None
                formulas = None
                intensities = None

            if mzs is None:
                mzs = np.array([prec_mz])
                intensities = np.array([precursor_intensity])
                formulas = np.array([formula])
            else:
            
                if formula not in formulas and add_precursor_peak:
                    mzs = np.concatenate([mzs, [prec_mz]])
                    formulas = np.concatenate([formulas, [formula]])
                    intensities = np.concatenate([intensities, [precursor_intensity]])
                elif formula in formulas:
                    idx = np.where(formulas == formula)[0][0]
                    intensities[idx] = precursor_intensity

            sort_idx = intensities.argsort()[::-1]
            sort_idx = sort_idx[:50]
            mzs = mzs[sort_idx]
            intensities = intensities[sort_idx]
            formulas = formulas[sort_idx]

            sort_idx = mzs.argsort()
            mzs = mzs[sort_idx]
            intensities = intensities[sort_idx]
            formulas = formulas[sort_idx]

            #peak_idx = np.where( (mzs <= self.norm_stats['max_mz']) & (mzs >= 10) )[0]
            peak_idx = np.where( (mzs <= self.norm_stats['max_mz'])  )[0]
            intensities = intensities[peak_idx]
            formulas = formulas[peak_idx]
            mzs = mzs[peak_idx]

            self.spec_data[spec_id] = {
                'formula_mz': mzs,
                'formulas': formulas,
                'formula_intensities': intensities
            }


        self.pair_both_directions = pair_both_directions

    def get_mcs_idx(self, smile, smarts):
        mol = Chem.MolFromSmiles(smile)
        
        idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        if len(idx_list) > 0:
            return idx_list

        Chem.Kekulize(mol, clearAromaticFlags=True)
        Chem.Kekulize(smarts, clearAromaticFlags=True)
        idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        return idx_list

    def __len__(self): 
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
            ele_list_copy = [ele for ele in self.element_list]
            return chemutils.atom_type_one_hot(
                atom, allowable_set = ele_list_copy, encode_unknown = True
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
                'h': chemutils.ConcatFeaturizer([ chemutils.bond_type_one_hot ])
            }, 
            self_loop = True
        )

        g = chemutils.mol_to_bigraph(mol, node_featurizer=atom_feats, edge_featurizer=bond_feats, add_self_loop = True, num_virtual_nodes = 0, canonical_atom_order=False)

        return g

    def get_spec_features(self, spec_id, get_flare_norm=False):
        curr_spec_entry = self.spec_data[spec_id]

        mzs = curr_spec_entry['formula_mz']
        formulas = curr_spec_entry['formulas']
        intensities = curr_spec_entry['formula_intensities']

        ele_to_idx = {ele:i for i,ele in enumerate(self.element_list)}
        if get_flare_norm:
            norm_vec = np.array([self.norm_stats['flare_formula'][ele] for ele in self.element_list])

        else:
            norm_vec = np.array([self.norm_stats['formula'][ele] for ele in self.element_list])

        formula_vector = np.zeros((len(formulas), len(self.element_list)))

        for i,formula in enumerate(formulas):
            for (e, ct) in re.findall('([A-Z][a-z]*)([0-9]*)', formula):
                ct = 1 if ct == "" else int(ct)

                if e not in ele_to_idx:
                    continue

                formula_vector[i][ele_to_idx[e]] += ct

        formula_vector = formula_vector / norm_vec.reshape((1, -1))

        return mzs, intensities, formula_vector
        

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

        dgl_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
        #if smile_ref not in self.mol_cache:
        #    dgl_mol = self.get_dgl_features(self.smile_to_mol[smile_ref]) 
        #    self.mol_cache[smile_ref] = dgl_mol.clone()
        #else:
        #    dgl_mol = self.mol_cache[smile_ref].clone()

        dgl_mol.ndata['label'] = torch.zeros(dgl_mol.num_nodes(), 1, dtype=torch.float)
        dgl_mol.ndata['label'][mcs_idx, :] = 1

        returns = {
            "ref_smile": smile_ref,
            "ref_mol": dgl_mol,
            "query_spec_id": spec_query_id,
            "ref_spec_id": spec_ref_id,
            "mcs_idx": mcs_idx
        }

        if self.use_subformula:
            ref_mz, ref_intensities, ref_formula_vector = self.get_spec_features(spec_ref_id)
            returns['ref_spec_mz'] = ref_mz
            returns['ref_spec_intensities'] = ref_intensities
            returns['ref_spec_formulas'] = ref_formula_vector
            _, _, ref_formula_vector = self.get_spec_features(spec_ref_id, get_flare_norm=True)
            returns['ref_spec_formulas_flare'] = ref_formula_vector

            query_mz, query_intensities, query_formula_vector = self.get_spec_features(spec_query_id)
            returns['query_spec_mz'] = query_mz
            returns['query_spec_intensities'] = query_intensities
            returns['query_spec_formulas'] = query_formula_vector
            _, _, query_formula_vector = self.get_spec_features(spec_query_id, get_flare_norm=True)
            returns['query_spec_formulas_flare'] = query_formula_vector

        return returns
              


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



