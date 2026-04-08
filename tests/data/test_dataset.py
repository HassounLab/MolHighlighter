import pytest
import pandas as pd
import pickle
import tqdm

from src.data.dataset import MCSDataset

from torch.utils.data import DataLoader

from src.data.collate import CollateMCS


class TestMCSDataset:

    def test_cycle_data(self):
        split_df = pd.read_csv('../../data/msgym/MassSpecGym.tsv', sep='\t')
        with open('../../data/msgym/splits/spec_tanimoto_high/mcs_pairs.pkl', 'rb') as f:
            mcs_pairs = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/mol_pair_spec_list.pkl', 'rb') as f:
            smile_pair_spec_list = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/splits.pkl', 'rb') as f:
            splits = pickle.load(f)

        train_smiles = set(splits['train'])
        split_mcs = {(smile1, smile2):mcs_pairs[(smile1, smile2)]  for smile1, smile2 in mcs_pairs if smile2 in train_smiles }

        data = MCSDataset(split_df, split_mcs, smile_pair_spec_list, pair_both_directions=False)

        for i in tqdm.tqdm(range(len(data))):
            entry = data[i]

    def test_cycle_data_bidirection(self):
        split_df = pd.read_csv('../../data/msgym/MassSpecGym.tsv', sep='\t')
        with open('../../data/msgym/splits/spec_tanimoto_high/mcs_pairs.pkl', 'rb') as f:
            mcs_pairs = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/mol_pair_spec_list.pkl', 'rb') as f:
            smile_pair_spec_list = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/splits.pkl', 'rb') as f:
            splits = pickle.load(f)

        train_smiles = set(splits['train'])
        split_mcs = {(smile1, smile2):mcs_pairs[(smile1, smile2)]  for smile1, smile2 in mcs_pairs if smile2 in train_smiles }

        data = MCSDataset(split_df, split_mcs, smile_pair_spec_list, pair_both_directions=True)

        for i in tqdm.tqdm(range(len(data))):
            entry = data[i]

    def test_batch(self):
        split_df = pd.read_csv('../../data/msgym/MassSpecGym.tsv', sep='\t')
        with open('../../data/msgym/splits/spec_tanimoto_high/mcs_pairs.pkl', 'rb') as f:
            mcs_pairs = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/mol_pair_spec_list.pkl', 'rb') as f:
            smile_pair_spec_list = pickle.load(f)

        with open('../../data/msgym/splits/spec_tanimoto_high/splits.pkl', 'rb') as f:
            splits = pickle.load(f)

        train_smiles = set(splits['train'])
        split_mcs = {(smile1, smile2):mcs_pairs[(smile1, smile2)]  for smile1, smile2 in mcs_pairs if smile2 in train_smiles }

        data = MCSDataset(split_df, split_mcs, smile_pair_spec_list, pair_both_directions=True)

        loader = DataLoader(data, batch_size=64, shuffle=True, num_workers=5, drop_last=False, collate_fn=CollateMCS('cuda:0'))

        for batch in tqdm.tqdm(loader):
            pass
