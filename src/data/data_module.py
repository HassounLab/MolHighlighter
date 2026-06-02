import pandas as pd
import pickle
import numpy as np
import re

import tqdm

from torch.utils.data import DataLoader
from torch.utils.data import RandomSampler

from src.data.dataset import MCSDataset
from src.data.dataset import MolMCSDataset
from src.data.dataset import InferenceMCSDataset
from src.data.collate import CollateMCS
from src.data.collate import CollateMolMCS

from src.utils.aux import log

class MCSMolDatasetModule:
    def __init__(self, log_f, batch_size, num_workers, mcs_pairs_path, split_path, split_type, spec_df_path, norm_config=None): # dataset_name='msgym' ):
            
        """
        if dataset_name == 'msgym':
            self.element_list = ['H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se']
        elif dataset_name == 'ms2deepscore':
            self.element_list = ['C', 'H', 'Br', 'N', 'O', 'Cl', 'S', 'F', 'P', 'I', 'B', 'Si', 'Na', 'Se', 'As', 'Fe', 'Sn', 'Mg', 'Al', 'Cr', 'Co']
        else:
            raise Exception(f'Invalid dataset_name: {dataset_name}')

        self.dataset_name = dataset_name
        """

        self.norm_config = norm_config

        self.element_list = [ele for ele in norm_config['elements']]

        self.df = pd.read_csv(spec_df_path, sep='\t')
        with open(mcs_pairs_path, 'rb') as f:
            self.mcs_pairs = pickle.load(f)

        with open(split_path, 'rb') as f:
            self.splits = pickle.load(f)

        self.datasets = {}

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.log_f = log_f
        if split_type not in ['train_eval', 'split_split', 'rand_pairs']:
            raise Exception(f'invalid split_type: {split_type}')
        self.split_type = split_type

    def calc_normalization_stats(self, save_path=None, load_path=None):
        self.norm_stats = {'max_mz': 1000}

    def create_datasets(self, build_train=False, build_valid=False, build_test=False):
        
        for curr_split, use_curr_split in [('train', build_train), ('valid', build_valid), ('test', build_test)]:
            if not use_curr_split:
                continue
            
            split_entries = set(self.splits[curr_split])

            if self.split_type == 'train_eval':
                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if smile2 in split_entries }
            elif self.split_type == 'split_split':
                count_dict = {}

                tr_split = set(self.splits['train'])
                va_split = set(self.splits['valid'])
                te_split = set(self.splits['test'])

                assert len(tr_split & va_split) == 0
                assert len(tr_split & te_split) == 0
                assert len(te_split & va_split) == 0

                for smile1, smile2 in tqdm.tqdm(self.mcs_pairs):
                    if smile1 in tr_split:
                        split1 = 'train'
                    elif smile1 in va_split:
                        split1 = 'valid'
                    elif smile1 in te_split: 
                        split1 = 'test'
                    else:
                        split1 = 'none'

                    if smile2 in tr_split:
                        split2 = 'train'
                    elif smile2 in va_split:
                        split2 = 'valid'
                    elif smile2 in te_split: 
                        split2 = 'test'
                    else:
                        split2 = 'none'

                    split_pair = (split1, split2)
                    if split_pair not in count_dict:
                        count_dict[split_pair] = 0
                    count_dict[split_pair] += 1

                print(count_dict)


                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if (smile1 in split_entries) and (smile2 in split_entries) }
            elif self.split_type == 'rand_pairs':
                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if (smile1, smile2) in split_entries }


            if curr_split != 'train' and self.split_type == 'train_eval':
                curr_data = MolMCSDataset(curr_split_mcs, pair_both_directions=False, element_list=tuple(self.element_list))
            else:
                curr_data = MolMCSDataset(curr_split_mcs, pair_both_directions=True, element_list=tuple(self.element_list))

            self.datasets[curr_split] = curr_data

        for curr_split in self.datasets:
            log(self.log_f, f'{curr_split} data size: {len(self.datasets[curr_split])}')

    def get_train_loader(self, num_samples):
        collate_fn = CollateMolMCS()
        train_data = self.datasets['train']

        if num_samples is None:
            sampler = None
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn)
        else:
            sampler = RandomSampler(train_data, replacement=False, num_samples=num_samples)
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)
        

        return train_loader
        

    def get_valid_loader(self, num_samples):
        collate_fn = CollateMolMCS()
        valid_data = self.datasets['valid']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(valid_data, replacement=False, num_samples=num_samples)

        valid_loader = DataLoader(valid_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return valid_loader

    def get_test_loader(self, num_samples):
        collate_fn = CollateMolMCS()
        test_data = self.datasets['test']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(test_data, replacement=False, num_samples=num_samples)

        test_loader = DataLoader(test_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return test_loader

class MCSDatasetModule:

    def __init__(self, log_f, batch_size, num_workers, mcs_pairs_path, spec_pairs_path, split_path, split_type, spec_df_path, subformula_path=None, norm_config=None, test_df_path=None, test_pairs_path=None): # dataset_name='msgym' ):

        """
        if dataset_name == 'msgym':
            self.element_list = ['H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se']
        elif dataset_name == 'ms2deepscore':
            self.element_list = ['C', 'H', 'Br', 'N', 'O', 'Cl', 'S', 'F', 'P', 'I', 'B', 'Si', 'Na', 'Se', 'As', 'Sn', 'Mg', 'Al', 'Cr', 'Fe', 'Co']
        else:
            raise Exception(f'Invalid dataset_name: {dataset_name}')

        self.dataset_name = dataset_name
        """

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
        if split_type not in ['train_eval', 'split_split', 'rand_pairs']:
            raise Exception(f'invalid split_type: {split_type}')
        self.split_type = split_type

        if test_df_path is not None:
            self.auxilary_test = True
            self.test_df = pd.read_csv(test_df_path, sep='\t')
            with open(test_pairs_path, 'rb') as f:
                self.test_pairs = pickle.load(f)

            valid_spec = set(np.unique(self.test_df.identifier).tolist())
            self.test_pairs = [(s1,s2) for s1,s2 in self.test_pairs if s1 in valid_spec and s2 in valid_spec]
        else:
            self.auxilary_test = False

    def calc_normalization_stats(self, save_path=None, load_path=None):
        if self.subformula_path is None:
            self.norm_stats = {'max_mz': 1000}
        else:
            formula_norms = {ele:1 for ele in self.element_list}

            train_smiles = self.splits['train']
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

            """
            # base msgym
            #for ele, count in zip(['H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se'],[102.0, 59.0, 25.0, 13.0, 3.0, 6.0, 6.0, 17.0, 4.0, 4.0, 1.0, 1.0, 5.0, 2.0]): 
            #    formula_flare_norms[ele] = count
        
            # shuffle no inchi self loop
            if self.dataset_name == 'msgym':
                for ele, count in zip(['H', 'C',  'O', 'N', 'P', 'S', 'Cl', 'F', 'Br', 'I', 'B', 'As', 'Si', 'Se'], [102.0, 60.0, 30.0, 13.0, 6.0, 4.0, 6.0, 34.0, 4.0, 4.0, 1.0, 1.0, 5.0, 2.0]): 
                    formula_flare_norms[ele] = count
            elif self.dataset_name == 'ms2deepscore':

                for ele, count in zip( ['C', 'H', 'Br', 'N', 'O', 'Cl', 'S', 'F', 'P', 'I', 'B', 'Si', 'Na', 'Se', 'As', 'Sn', 'Mg', 'Al', 'Cr', 'Fe', 'Co'], [60, 102, 4, 13, 27, 6, 6, 34, 6, 4, 1, 6, 1, 2, 1, 1, 1, 1, 1, 1, 1] ): 
                    formula_flare_norms[ele] = count

            else:
                raise Exception("Invalid dataset_name: {self.dataset_name}")
            """
 
            self.norm_stats = {'flare_formula': formula_flare_norms, 'formula': formula_norms, 'max_mz': 1000}

    
    def create_datasets(self, build_train=False, build_valid=False, build_test=False):
        
        for curr_split, use_curr_split in [('train', build_train), ('valid', build_valid), ('test', build_test)]:
            if not use_curr_split:
                continue

            if self.auxilary_test and curr_split == 'test':
                curr_data = InferenceMCSDataset(self.test_df, self.test_pairs, self.subformula_path, norm_stats=self.norm_stats, element_list=tuple(self.element_list) )
                self.datasets[curr_split] = curr_data
                continue
            
            split_entries = set(self.splits[curr_split])
            if self.split_type == 'rand_pairs':
                split_entries = set([ (s1, s2) for s1, s2 in split_entries if ( ('.' not in s1) and ('.' not in s2) )])
            else:
                split_entries =  set([s for s in split_entries if ('.' not in s)])

            if self.split_type == 'train_eval':
                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if smile2 in split_entries }
            elif self.split_type == 'split_split':
                count_dict = {}

                tr_split = set(self.splits['train'])
                va_split = set(self.splits['valid'])
                te_split = set(self.splits['test'])

                for smile1, smile2 in tqdm.tqdm(self.mcs_pairs):
                    if smile1 in tr_split:
                        split1 = 'train'
                    elif smile1 in va_split:
                        split1 = 'valid'
                    else: 
                        split1 = 'test'

                    if smile2 in tr_split:
                        split2 = 'train'
                    elif smile2 in va_split:
                        split2 = 'valid'
                    else: 
                        split2 = 'test'

                    split_pair = (split1, split2)
                    if split_pair not in count_dict:
                        count_dict[split_pair] = 0
                    count_dict[split_pair] += 1

                print(count_dict)


                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if (smile1 in split_entries) and (smile2 in split_entries) }
            elif self.split_type == 'rand_pairs':
                curr_split_mcs = {(smile1, smile2):self.mcs_pairs[(smile1, smile2)]  for smile1, smile2 in self.mcs_pairs if (smile1, smile2) in split_entries }


            if curr_split != 'train' and self.split_type == 'train_eval':
                curr_data = MCSDataset(self.df, curr_split_mcs, self.smile_pair_spec_list, self.subformula_path, pair_both_directions=False, norm_stats=self.norm_stats, element_list=tuple(self.element_list))
            else:
                curr_data = MCSDataset(self.df, curr_split_mcs, self.smile_pair_spec_list, self.subformula_path, pair_both_directions=True, norm_stats=self.norm_stats, element_list=tuple(self.element_list))

            self.datasets[curr_split] = curr_data

        for curr_split in self.datasets:
            log(self.log_f, f'{curr_split} data size: {len(self.datasets[curr_split])}')

    def get_train_loader(self, num_samples):
        collate_fn = CollateMCS()
        train_data = self.datasets['train']

        if num_samples is None:
            sampler = None
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn)
        else:
            sampler = RandomSampler(train_data, replacement=False, num_samples=num_samples)
            train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)
        

        return train_loader
        

    def get_valid_loader(self, num_samples):
        collate_fn = CollateMCS()
        valid_data = self.datasets['valid']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(valid_data, replacement=False, num_samples=num_samples)

        valid_loader = DataLoader(valid_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return valid_loader

    def get_test_loader(self, num_samples):
        collate_fn = CollateMCS()
        test_data = self.datasets['test']

        if num_samples is None:
            sampler = None
        else:
            sampler = RandomSampler(test_data, replacement=False, num_samples=num_samples)

        test_loader = DataLoader(test_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=False, collate_fn=collate_fn, sampler=sampler)

        return test_loader
