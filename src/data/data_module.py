from __future__ import annotations

import pandas as pd
import pickle
import numpy as np
import re
from pathlib import Path
from typing import IO, Optional, Union

from rdkit import Chem

import tqdm

from torch.utils.data import DataLoader
from torch.utils.data import RandomSampler

from src.data.dataset import MCSDataset
from src.data.dataset import InferenceMCSDataset
from src.data.collate import CollateMCS
from src.data.feature import MoleculeFeature, SpectraFeature

from src.utils.aux import log

class MCSDatasetModule:
    """
    Data module that manages MCS datasets, normalization, and DataLoaders.

    Parameters
    ----------
    log_f : file-like
        File handle used to store logging print strings into a file in disk
    batch_size : int
        Number of samples per batch.
    num_workers : int
        Number of worker processes for DataLoader.
    mcs_pairs_path : str or Path
        Path to a pickled dict mapping ``(smiles1, smiles2)`` tuples to MCS
        scores.
    spec_pairs_path : str or Path
        Path to a pickled dictionary mapping ``(smile1, smile2)`` to a list of ``(spec_id1, spec_id2)``, of all spectra pairs associated to the smile pair
    split_path : str or Path
        Path to a pickled dict with ``'train'``, ``'valid'``, and ``'test'``
        keys, each containing a list of SMILES strings for that split.
    spec_df_path : str or Path
        Path to a TSV file containing spectrum metadata, formatted into msgym tsv format
    subformula_path : str or Path, optional
        Path to subformula folder which contains a MIST subformula json file for each spectra, files are named by spectra id; if ``None``, formula normalization is skipped.
    norm_config : dict, optional
        Normalization configuration with at minimum an ``'elements'`` key (ordered list of elements to use by model in that order) and a
        ``'flare_counts'`` key (ordered list of maximum number of elements of corresponding element in ``'elements'``, for normalizing elements in FLARE models).
    test_df_path : str or Path, optional
        Path to a TSV file for an external test set which if provided will be used intead of entries from `split_path` file. Only reference spectra in `test_pairs_path` requires smiles to be given
    test_pairs_path : str or Path, optional
        Path to a pickled list of spectrum-pair tuples for the auxiliary test
        set (first spectra in tuple is always used as reference spectra). Required when ``test_df_path`` is given.
    """

    def __init__(
        self,
        log_f: IO[str],
        batch_size: int,
        num_workers: int,
        mcs_pairs_path: Union[str, Path],
        spec_pairs_path: Union[str, Path],
        split_path: Union[str, Path],
        spec_df_path: Union[str, Path],
        subformula_path: Optional[Union[str, Path]] = None,
        norm_config: Optional[dict] = None,
        test_df_path: Optional[Union[str, Path]] = None,
        test_pairs_path: Optional[Union[str, Path]] = None,
    ) -> None:

        self.norm_config = norm_config

        self.element_list = [ele for ele in norm_config['elements']]

        self.df = pd.read_csv(spec_df_path, sep='\t')
        with open(mcs_pairs_path, 'rb') as f:
            self.mcs_pairs = pickle.load(f)

        with open(spec_pairs_path, 'rb') as f:
            self.smile_pair_spec_list = pickle.load(f)

        with open(split_path, 'rb') as f:
            self.splits = pickle.load(f)

        self.subformula_path = subformula_path

        self.datasets = {}

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.log_f = log_f

        if test_df_path is not None:
            self.auxilary_test = True
            self.test_df = pd.read_csv(test_df_path, sep='\t')
            with open(test_pairs_path, 'rb') as f:
                self.test_pairs = pickle.load(f)

            valid_spec = set(np.unique(self.test_df.identifier).tolist())
            self.test_pairs = [(s1,s2) for s1,s2 in self.test_pairs if s1 in valid_spec and s2 in valid_spec]
        else:
            self.auxilary_test = False

    def calc_normalization_stats(self) -> None:
        """
        Computes normalization constants to normalize each feature in the dataset
        """
        train_smiles = set(self.splits['train'])

        max_mcs_size = 0
        
        for smile1, smile2 in tqdm.tqdm(self.mcs_pairs):
            if smile1 not in train_smiles or smile2 not in train_smiles:
                continue

            smarts = self.mcs_pairs[(smile1, smile2)][0]
            if smarts is None:
                continue

            smarts = Chem.MolFromSmarts(smarts)
            curr_size = smarts.GetNumAtoms()

            if curr_size > max_mcs_size:
                max_mcs_size = curr_size

        if self.subformula_path is None:
            self.norm_stats = {'max_mz': 1000, 'max_mcs_size': max_mcs_size}
        else:
            formula_norms = {ele:1 for ele in self.element_list}

            train_formulas = np.unique(self.df[self.df.smiles.isin(train_smiles)].formula)

            for formula in train_formulas:
                for (e, ct) in re.findall('([A-Z][a-z]*)([0-9]*)', formula):
                    ct = 1 if ct == "" else int(ct)

                    if e not in formula_norms:
                        continue

                    formula_norms[e] = max(formula_norms[e], ct)

            formula_flare_norms = {}

            for ele, count in zip(self.norm_config['elements'], self.norm_config['flare_counts']):
                formula_flare_norms[ele] = count
 
            self.norm_stats = {'flare_formula': formula_flare_norms, 'formula': formula_norms, 'max_mz': 1000, 'max_mcs_size': max_mcs_size}
    
    def create_datasets(
        self,
        spec_features: SpectraFeature,
        mol_features: MoleculeFeature,
        build_train: bool = False,
        build_valid: bool = False,
        build_test: bool = False,
    ) -> None:
        """
        Instantiate datasets for the requested splits and store them in ``self.datasets``.
        Must be called after ``calc_normalization_stats``. 

        Parameters
        ----------
        spec_features : SpectraFeature
            Feature handler used to featurize spectra.
        mol_features : MoleculeFeature
            Feature handler used to featurize molecules.
        build_train : bool, optional
            Whether to build the training dataset.
        build_valid : bool, optional
            Whether to build the validation dataset.
        build_test : bool, optional
            Whether to build the test dataset. Uses the auxiliary test set when
            ``test_df_path`` was provided at construction.
        """
        self.spec_features = spec_features
        self.mol_features = mol_features
        
        for curr_split, use_curr_split in [('train', build_train), ('valid', build_valid), ('test', build_test)]:
            if not use_curr_split:
                continue

            if self.auxilary_test and curr_split == 'test':
                curr_data = InferenceMCSDataset(self.test_df, self.test_pairs, spec_features, mol_features, subformula_path=self.subformula_path)
                self.datasets[curr_split] = curr_data
                continue
            
            split_entries = set(self.splits[curr_split])
            split_entries =  set([s for s in split_entries if ('.' not in s)])
            
            curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if (smile1 in split_entries) and (smile2 in split_entries) }

            if curr_split == 'test':
                curr_data = MCSDataset(self.df, curr_split_mcs, self.smile_pair_spec_list, spec_features, mol_features, self.subformula_path, pair_both_directions=True, norm_stats=self.norm_stats, element_list=tuple(self.element_list), stratified_inchi_pair=False )
            else:
                curr_data = MCSDataset(self.df, curr_split_mcs, self.smile_pair_spec_list, spec_features, mol_features, self.subformula_path, pair_both_directions=True, norm_stats=self.norm_stats, element_list=tuple(self.element_list), stratified_inchi_pair=True)

            self.datasets[curr_split] = curr_data

        for curr_split in self.datasets:
            log(self.log_f, f'{curr_split} data size: {len(self.datasets[curr_split])}')

    def get_train_loader(self, num_samples: Optional[int]) -> DataLoader:
        """
        Build a DataLoader for the training split.

        Parameters
        ----------
        num_samples : int or None
            If given, draw this many samples via ``RandomSampler`` without
            replacement; if ``None``, iterate the full dataset with shuffling.

        Returns
        -------
        torch.utils.data.DataLoader
        """
        collate_fn = CollateMCS(self.spec_features, self.mol_features)
        train_data = self.datasets['train']

        if num_samples is None:
            sampler = None
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn)
        else:
            sampler = RandomSampler(train_data, replacement=False, num_samples=num_samples)
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)
        

        return train_loader
        

    def get_valid_loader(self, num_samples: Optional[int]) -> DataLoader:
        """
        Build a DataLoader for the validation split.

        Parameters
        ----------
        num_samples : int or None
            If given, draw this many samples via ``RandomSampler`` without
            replacement; if ``None``, iterate the full dataset.

        Returns
        -------
        torch.utils.data.DataLoader
        """
        collate_fn = CollateMCS(self.spec_features, self.mol_features)
        valid_data = self.datasets['valid']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(valid_data, replacement=False, num_samples=num_samples)

        valid_loader = DataLoader(valid_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return valid_loader

    def get_test_loader(self, num_samples: Optional[int]) -> DataLoader:
        """
        Build a DataLoader for the test split.

        Parameters
        ----------
        num_samples : int or None
            If given, draw this many samples via ``RandomSampler`` without
            replacement; if ``None``, iterate the full dataset.

        Returns
        -------
        torch.utils.data.DataLoader
        """
        collate_fn = CollateMCS(self.spec_features, self.mol_features)
        test_data = self.datasets['test']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(test_data, replacement=False, num_samples=num_samples)

        test_loader = DataLoader(test_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return test_loader
