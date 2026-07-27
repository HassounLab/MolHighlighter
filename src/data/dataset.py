from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from torch.utils.data import Dataset
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
import dgllife.utils as chemutils
import numpy as np
import pandas as pd
import torch
import os
import json

from src.utils.formula import formula_str_to_dict
from src.utils.formula import formula_dict_to_str

from src.data.feature import MoleculeFeature
from src.data.feature import SpectraFeature
from src.data.feature import MCSFeature
from src.data.feature import DataCollection

import tqdm
import re

class InferenceMCSDataset(Dataset):
    """PyTorch Dataset for MCS inference over pairs of mass spectra, enables a datsaet when ground truth is not known.

    Parameters
    ----------
    test_df : pandas.DataFrame
        DataFrame with at least ``identifier`` and ``smiles`` columns.
    spec_pairs : list of tuple
        List of ``(ref_spec_id, query_spec_id)`` pairs to iterate over.
    spectra_feature : SpectraFeature
        Feature extractor for mass spectra.
    molecule_feature : MoleculeFeature
        Feature extractor for molecules.
    subformula_path : str or None, optional
        Path to subformula data. If ``None``, subformula features are disabled.

    Attributes
    ----------
    spec_to_smile : dict
        Maps spectrum identifier to SMILES string.
    smile_to_mol : dict
        Maps SMILES string to RDKit ``Mol`` object.
    spec_data : dict
        Cached spectra features keyed by spectrum identifier.
    mol_data : dict
        Cached molecule features keyed by SMILES string.
    use_subformula : bool
        Whether subformula features are enabled.
    """

    def __init__(
        self,
        test_df: pd.DataFrame,
        spec_pairs: list[tuple[str, str]],
        spectra_feature: SpectraFeature,
        molecule_feature: MoleculeFeature,
        subformula_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super(InferenceMCSDataset, self).__init__()

        self.spectra_feature = spectra_feature
        self.molecule_feature = molecule_feature

        self.spec_to_smile = {}
        self.smile_to_mol = {}
        self.spec_data = {}
        self.mol_data = {}

        spec_id_to_row = {row['identifier']: i for i, row in test_df.iterrows()}

        self.data_collection = DataCollection()
        self.data_collection.register_data(DataCollection.DATA_TSV_KEY, test_df)
        self.data_collection.register_data(DataCollection.SPECID_TSV_ROW_KEY, spec_id_to_row)
        if subformula_path is None:
            self.use_subformula = False
        else:
            self.use_subformula = True
            self.data_collection.register_data(DataCollection.SUBFORMULA_KEY, subformula_path)

        unique_spec = []

        for i, row in test_df.iterrows():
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

        self.spec_pair_ids = spec_pairs

        unique_spec = np.unique(unique_spec)

        curr_df = test_df[test_df.identifier.isin(unique_spec)]
        for i, row in tqdm.tqdm(curr_df.iterrows(), total=len(curr_df)):
            spec_id = row['identifier']
            curr_data = {}
            for name, feat in spectra_feature.store_data(spec_id, self.data_collection):
                if feat is None:
                    continue
                curr_data[name] = feat
            self.spec_data[spec_id] = {spectra_feature.name: curr_data}

        for smile, mol in self.smile_to_mol.items():
            curr_data = {}
            for name, feat in molecule_feature.store_data(smile, mol, self.data_collection):
                if feat is None:
                    continue
                curr_data[name] = feat
            self.mol_data[smile] = {molecule_feature.name: curr_data}

    def __len__(self) -> int:
        """Return the number of spectrum pairs in the dataset."""
        return len(self.spec_pair_ids)

    def __getitem__(self, idx: int) -> dict:
        """Retrieve features for the reference/query spectrum pair at ``idx``.

        The reference molecule has node labels set to 1 for all atoms (full-
        molecule MCS labeling). The query spectrum has no molecule features.

        Parameters
        ----------
        idx : int
            Index into ``spec_pair_ids``.

        Returns
        -------
        dict
            Nested dict with keys ``MCSFeature.REFERENCE`` and
            ``MCSFeature.QUERY``. Each sub-dict contains the features produced
            by ``molecule_feature`` and ``spectra_feature``, plus
            ``MoleculeFeature.SMILE_KEY`` and ``SpectraFeature.SPEC_ID`` for
            the reference, and ``SpectraFeature.SPEC_ID`` for the query.
        """
        spec_ref_id = self.spec_pair_ids[idx][0]
        spec_query_id = self.spec_pair_ids[idx][1]

        smile_ref = self.spec_to_smile[spec_ref_id]

        mcs_idx = torch.tensor(np.arange(self.smile_to_mol[smile_ref].GetNumAtoms()))

        returns = {
            MCSFeature.REFERENCE: {},
            MCSFeature.QUERY: {}
        }

        for name, feat in self.molecule_feature.get_entry(smile_ref, self.smile_to_mol[smile_ref], self.mol_data[smile_ref][self.molecule_feature.name]):
            returns[MCSFeature.REFERENCE][name] = feat

        dgl_mol = returns[MCSFeature.REFERENCE][MoleculeFeature.MOL_KEY]
        dgl_mol.ndata['label'] = torch.zeros(dgl_mol.num_nodes(), 1, dtype=torch.float)
        dgl_mol.ndata['label'][mcs_idx, :] = 1
        returns[MCSFeature.REFERENCE][MoleculeFeature.SMILE_KEY] = smile_ref

        for name, feat in self.spectra_feature.get_entry(spec_ref_id, self.spec_data[spec_ref_id][self.spectra_feature.name]):
            returns[MCSFeature.REFERENCE][name] = feat
        returns[MCSFeature.REFERENCE][SpectraFeature.SPEC_ID] = spec_ref_id

        for name, feat in self.spectra_feature.get_entry(spec_query_id, self.spec_data[spec_query_id][self.spectra_feature.name]):
            returns[MCSFeature.QUERY][name] = feat
        returns[MCSFeature.QUERY][SpectraFeature.SPEC_ID] = spec_query_id

        return returns

        
class MCSDataset(Dataset):
    """
    Dataset for MCS training over (reference molecule, reference spectra, query spectra) with gt MCS.

    Parameters
    ----------
    df : pandas.DataFrame
        table of spectra metadata in same format as tsv from msgym
    split_mcs : dict
        Maps ``(smile1, smile2)`` tuples to ``(smarts_str, time_taken)``; pairs
        whose SMARTS is ``None`` or has no atoms in MCS are skipped.
    smile_pair_spec_list : dict
        Maps ``(smile1, smile2)`` tuples to a list of ``(spec_id1, spec_id2)``
        spectrum-pair tuples sharing that SMILES pair.
    spectra_feature : SpectraFeature
        Feature extractor for mass spectra.
    molecule_feature : MoleculeFeature
        Feature extractor for molecules.
    subformula_path : str or None, optional
        Path to folder of per-spectrum MIST subformula JSON files. ``None`` disables
        subformula features.
    pair_both_directions : bool, optional
        If ``True``, include both ``(ref, query)`` and ``(query, ref)``
        orderings for every spectrum pair.
    norm_stats : dict, optional
        Normalization statistics produced by
        ``MCSDatasetModule.calc_normalization_stats``, containing keys
        ``'formula'``, ``'flare_formula'``, and ``'max_mz'``.
    element_list : tuple of str, optional
        Ordered element symbols used for formula encoding
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split_mcs: dict[tuple[str, str], tuple],
        smile_pair_spec_list: dict[tuple[str, str], list[tuple[str, str]]],
        spectra_feature: SpectraFeature,
        molecule_feature: MoleculeFeature,
        subformula_path: Optional[Union[str, Path]] = None,
        pair_both_directions: bool = False,
        norm_stats: Optional[dict] = None,
        element_list: tuple[str, ...] = ('H', 'C', 'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se'),
        stratified_inchi_pair: bool = False
    ) -> None:
        super(MCSDataset, self).__init__()

        self.stratified_inchi_pair = stratified_inchi_pair

        self.element_list = list(element_list)
        self.spectra_feature = spectra_feature
        self.molecule_feature = molecule_feature

        self.inchi_pairs = set([])
        self.inchi_pair_to_spec = {}
        
        self.spec_pair_ids = []
        self.smile_to_mol = {}
        self.smile_pair_mcs = {} 
        self.spec_to_smile = {} # contains other spectra which our dataset will filter out for

        self.spec_data = {}
        self.mol_data = {}

        self.mol_cache = {}

        self.norm_stats = norm_stats

        all_smiles = []

        spec_id_to_row = {row['identifier']:i for i,row in df.iterrows()}

        self.data_collection = DataCollection()
        self.data_collection.register_data(DataCollection.DATA_TSV_KEY, df)
        self.data_collection.register_data(DataCollection.SPECID_TSV_ROW_KEY, spec_id_to_row)
        if subformula_path is None:
            self.use_subformula = False
        else:
            self.use_subformula = True
            self.data_collection.register_data(DataCollection.SUBFORMULA_KEY, subformula_path)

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

        smile_to_inchi = {}
        for smile in all_smiles:
            mol = Chem.MolFromSmiles(smile)
            self.smile_to_mol[smile] = mol
            smile_to_inchi[smile] = MolToInchiKey(mol).split('-')[0]

        unique_spec = []
        for smile1, smile2 in split_mcs:
            if split_mcs[(smile1, smile2)][0] is None:
                continue

            smarts = Chem.MolFromSmarts(split_mcs[(smile1, smile2)][0])
            
            if (smile1, smile2) not in smile_pair_spec_list:
                continue

            idx_list = self.get_mcs_idx(smile1, smarts)
            if len(idx_list) == 0:
                continue

            inchi1 = smile_to_inchi[smile1]
            inchi2 = smile_to_inchi[smile2]

            if (inchi1, inchi2) not in self.inchi_pairs and (inchi2, inchi1) not in self.inchi_pairs:
                self.inchi_pairs = self.inchi_pairs | set([(inchi1, inchi2)])
            
            if pair_both_directions:
                idx_list_rev = self.get_mcs_idx(smile2, smarts)
                if len(idx_list_rev) == 0:
                    continue
                self.smile_pair_mcs[(smile1, smile2)] = idx_list
                self.smile_pair_mcs[(smile2, smile1)] = idx_list_rev
                
            else:
                if stratified_inchi_pair:
                    raise Exception('Not Supported')
                self.smile_pair_mcs[(smile1, smile2)] = idx_list




            for spec1, spec2 in smile_pair_spec_list[(smile1, smile2)]:
                self.spec_pair_ids.append((spec1, spec2))
                unique_spec.append(spec1)
                unique_spec.append(spec2)

                # Track spectra pairs keyed by inchikey pair so a genuine
                # co-occurring pair can be sampled later. Store under whichever
                # orientation of the inchikey pair already exists, flipping the
                # spectra pair to stay aligned with that canonical key.
                if (inchi1, inchi2) in self.inchi_pair_to_spec:
                    self.inchi_pair_to_spec[(inchi1, inchi2)].append((spec1, spec2))
                elif (inchi2, inchi1) in self.inchi_pair_to_spec:
                    self.inchi_pair_to_spec[(inchi2, inchi1)].append((spec2, spec1))
                else:
                    self.inchi_pair_to_spec[(inchi1, inchi2)] = [(spec1, spec2)]

        self.inchi_pairs = list([inchi_pair for inchi_pair in self.inchi_pairs if len(self.inchi_pair_to_spec.get(inchi_pair, [])) > 0])

        unique_spec = list(set(unique_spec))


        curr_df = df[df.identifier.isin(unique_spec)]
        for i,row in tqdm.tqdm(curr_df.iterrows(), total=len(curr_df)):
            curr_data = {}
            for name, feat in spectra_feature.store_data(row['identifier'], self.data_collection):
                if feat is None:
                    continue
                curr_data[name] = feat
            self.spec_data[row['identifier']] = {spectra_feature.name: curr_data}

        for smile in all_smiles:
            curr_data = {}
            for name, feat in molecule_feature.store_data(smile, self.smile_to_mol[smile], self.data_collection):
                if feat is None:
                    continue
                curr_data[name] = feat
            self.mol_data[smile] = {molecule_feature.name: curr_data}


        self.pair_both_directions = pair_both_directions

    def get_mcs_idx(self, smile: str, smarts: Chem.Mol) -> list[list[int]]:
        """
        Return all substructure matches of ``smarts`` in ``smile``.

        Falls back to Kekulized matching when the aromatic match returns no
        hits, which can occur for molecules with non-standard aromaticity.

        Parameters
        ----------
        smile : str
            SMILES string of the target molecule.
        smarts : rdkit.Chem.Mol
            SMARTS pattern representing the MCS.

        Returns
        -------
        list of list of int
            Each inner list is one valid atom-index mapping of the MCS onto the
            molecule. Empty if no match is found.
        """

        mol = Chem.MolFromSmiles(smile)
        #idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        #if len(idx_list) > 0:
        #    return idx_list

        Chem.SanitizeMol(mol)
        #Chem.Kekulize(mol, clearAromaticFlags=True)
        #Chem.Kekulize(smarts, clearAromaticFlags=True)

        idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        return idx_list

    def __len__(self) -> int:
        """
        Return the total number of items in the dataset.

        Returns
        -------
        int
            number of spectra pairs in dataset, dataset contains flipped direction when specified
        """
        if self.stratified_inchi_pair:
            if self.pair_both_directions:
                return len(self.inchi_pairs)*2
            else:
                return len(self.inchi_pairs)
        else:
            if self.pair_both_directions:
                return len(self.spec_pair_ids)*2
            else:
                return len(self.spec_pair_ids)

    def __getitem__(self, idx: int) -> dict:
        """
        Retrieve features for the reference/query spectrum pair at ``idx``.


        Parameters
        ----------
        idx : int
            Dataset index in ``[0, len(self))``.

        Returns
        -------
        dict
            Nested dict with keys ``MCSFeature.REFERENCE`` and
            ``MCSFeature.QUERY``. The reference sub-dict contains molecule
            features subfeature names, spectrum features subfeature names, ``MoleculeFeature.SMILE_KEY``, and
            ``SpectraFeature.SPEC_ID``. The query sub-dict contains spectrum
            features and ``SpectraFeature.SPEC_ID``.
        """

        if self.stratified_inchi_pair:
            if self.pair_both_directions and idx >= len(self.inchi_pairs):
                pair_i = idx - len(self.inchi_pairs)
                flip_order = True
            else:
                pair_i = idx
                flip_order = False

            inchi_pair = self.inchi_pairs[pair_i]
            spec_pairs = self.inchi_pair_to_spec[inchi_pair]
            spec_a, spec_b = spec_pairs[np.random.randint(len(spec_pairs))]

            if flip_order:
                spec_ref_id = spec_b
                spec_query_id = spec_a
            else:
                spec_ref_id = spec_a
                spec_query_id = spec_b

        else:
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

        returns = {
            MCSFeature.REFERENCE: {},
            MCSFeature.QUERY: {}
        }

        for name, feat in self.molecule_feature.get_entry(smile_ref, self.smile_to_mol[smile_ref], self.mol_data[smile_ref][self.molecule_feature.name]):
            returns[MCSFeature.REFERENCE][name] = feat

        """
        if smile_ref not in self.mol_cache:
            self.mol_cache[smile_ref] = {}

            for name, feat in self.molecule_feature.get_entry(smile_ref, self.smile_to_mol[smile_ref], self.mol_data[smile_ref][self.molecule_feature.name]):
                self.mol_cache[smile_ref][name] = feat 
                returns[MCSFeature.REFERENCE][name] = feat
        else:
            for name in self.mol_cache[smile_ref]:
                returns[MCSFeature.REFERENCE][name] = self.mol_cache[smile_ref][name]
        """

        dgl_mol = returns[MCSFeature.REFERENCE][MoleculeFeature.MOL_KEY]
        dgl_mol.ndata['label'] = torch.zeros(dgl_mol.num_nodes(), 1, dtype=torch.float)
        dgl_mol.ndata['label'][mcs_idx, :] = 1
        returns[MCSFeature.REFERENCE][MoleculeFeature.SMILE_KEY] = smile_ref
        
        for name, feat in self.spectra_feature.get_entry(spec_ref_id, self.spec_data[spec_ref_id][self.spectra_feature.name]):
            returns[MCSFeature.REFERENCE][name] = feat
        returns[MCSFeature.REFERENCE][SpectraFeature.SPEC_ID] = spec_ref_id

        for name, feat in self.spectra_feature.get_entry(spec_query_id, self.spec_data[spec_query_id][self.spectra_feature.name]):
            returns[MCSFeature.QUERY][name] = feat
        returns[MCSFeature.QUERY][SpectraFeature.SPEC_ID] = spec_query_id

        return returns

