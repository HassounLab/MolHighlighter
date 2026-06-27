import os
import subprocess
import pandas as pd
import numpy as np
import pickle
from itertools import product
import json
import yaml
import argparse
import tqdm

from dreams.api import dreams_embeddings
from matchms import Spectrum
from matchms.exporting import save_as_mgf

from src.preproc.data_construction import merge_mgf
from src.preproc.data_construction import assign_title
from src.preproc.data_construction import find_formula_elements
from src.preproc.data_construction import calc_subformulas
from src.preproc.data_construction import parse_mgf
from src.preproc.data_construction import fill_dict_inchikey
from src.utils.formula import formula_str_to_dict

from src.preproc.MCS_calc import MCSBatchRun

def download_ms2deepscore():
    os.makedirs('data/ms2deepscore', exist_ok=True)

    subprocess.run(['wget', '-O', 'data/ms2deepscore/negative_testing_spectra.mgf', 'https://zenodo.org/records/13934470/files/negative_testing_spectra.mgf?download=1'])
    subprocess.run(['wget', '-O', 'data/ms2deepscore/negative_training_spectra.mgf', 'https://zenodo.org/records/13934470/files/negative_training_spectra.mgf?download=1'])
    subprocess.run(['wget', '-O', 'data/ms2deepscore/negative_validation_spectra.mgf', 'https://zenodo.org/records/13934470/files/negative_training_spectra.mgf?download=://zenodo.org/records/13934470/files/negative_validation_spectra.mgf?download=1'])

    subprocess.run(['wget', '-O', 'data/ms2deepscore/positive_testing_spectra.mgf', 'https://zenodo.org/records/13934470/files/positive_testing_spectra.mgf?download=1'])
    subprocess.run(['wget', '-O', 'data/ms2deepscore/positive_training_spectra.mgf', 'https://zenodo.org/records/13934470/files/positive_training_spectra.mgf?download=1'])
    subprocess.run(['wget', '-O', 'data/ms2deepscore/positive_validation_spectra.mgf', 'https://zenodo.org/records/13934470/files/positive_validation_spectra.mgf?download=1'])
 
def merge_ms2deepscore():
    merge_mgf('data/ms2deepscore/train_combined_base.mgf', 'data/ms2deepscore/positive_training_spectra.mgf', 'data/ms2deepscore/negative_training_spectra.mgf', canonize_smiles=False)
    merge_mgf('data/ms2deepscore/valid_combined_base.mgf', 'data/ms2deepscore/positive_validation_spectra.mgf', 'data/ms2deepscore/negative_validation_spectra.mgf', canonize_smiles=False)
    merge_mgf('data/ms2deepscore/test_combined_base.mgf', 'data/ms2deepscore/positive_testing_spectra.mgf', 'data/ms2deepscore/negative_testing_spectra.mgf', canonize_smiles=False)

def process_mgf():
    assign_title('data/ms2deepscore/train_combined_base.mgf', 'data/ms2deepscore/valid_combined_base.mgf', 'data/ms2deepscore/test_combined_base.mgf')
    find_formula_elements('data/ms2deepscore/train_combined_base.mgf', 'data/ms2deepscore/valid_combined_base.mgf', 'data/ms2deepscore/test_combined_base.mgf', "data/ms2deepscore/element_data.json")

def run_subforms():
    os.makedirs('data/ms2deepscore/subformulae_default', exist_ok=True)
    calc_subformulas('data/ms2deepscore/train_combined_base.mgf', 'data/ms2deepscore/valid_combined_base.mgf', 'data/ms2deepscore/test_combined_base.mgf', 'data/ms2deepscore/element_data.json', 'data/ms2deepscore/subformulae_default')

# change to require use to provide us with all possible pairs to sample from
def build_mcs():
    os.makedirs('data/ms2deepscore/splits/ms2deepscore_sampling', exist_ok=True)

    train_df = pd.read_csv('data/ms2deepscore/processed/train/molecule_pairs.tsv', sep='\t')
    valid_df = pd.read_csv('data/ms2deepscore/processed/val/molecule_pairs.tsv', sep='\t')
    test_df = pd.read_csv('data/ms2deepscore/processed/test/molecule_pairs.tsv', sep='\t')

    target_total_pairs = 100_000

    train_pairs = len(train_df)
    valid_pairs = len(valid_df)
    test_pairs = len(test_df)
    total_pairs = train_pairs + valid_pairs + test_pairs

    num_train_sample = int(target_total_pairs * (train_pairs/total_pairs))
    num_valid_sample = int(target_total_pairs * (valid_pairs/total_pairs))
    num_test_sample = target_total_pairs - num_train_sample - num_valid_sample

    total_sample = num_train_sample + num_valid_sample + num_test_sample

    print('Number of train pairs to sample:', num_train_sample)
    print('Number of valid pairs to sample:', num_valid_sample)
    print('Number of test pairs to sample:', num_test_sample)
    print('Number of total pairs to sample:', total_sample)

    np.random.seed(0)

    train_idx = np.random.choice(len(train_df), size=num_train_sample, replace=False)
    valid_idx = np.random.choice(len(valid_df), size=num_valid_sample, replace=False)
    test_idx = np.random.choice(len(test_df), size=num_test_sample, replace=False)

    smiles_pairs = []

    for curr_idx,curr_df in [(train_idx, train_df), (valid_idx, valid_df), (test_idx, test_df)]:
        for i in curr_idx:
            row = curr_df.iloc[i]
            smile1 = row['smiles_1']
            smile2 = row['smiles_2']
            if smile2 < smile1:
                smile1, smile2 = smile2, smile1

            smiles_pairs.append((smile1, smile2))

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/smiles_pairs.pkl', 'wb') as f:
        pickle.dump(smiles_pairs, f)

def run_mcs():
    with open('data/ms2deepscore/splits/ms2deepscore_sampling/smiles_pairs.pkl', 'rb') as f:
        all_pairs = pickle.load(f)

    mcs_batch_run = MCSBatchRun('data/ms2deepscore/splits/ms2deepscore_sampling/mcs_pairs.pkl')
    mcs_batch_run.run(all_pairs, timeout=1, num_workers=30)
    mcs_batch_run.run(timeout=10, num_workers=30)
    mcs_batch_run.run(timeout=60, num_workers=30)
    mcs_batch_run.run(timeout=600, num_workers=10)

def construct_splits():
    with open('data/ms2deepscore/splits/ms2deepscore_sampling/smiles_pairs.pkl', 'rb') as f:
        smiles_pairs = pickle.load(f)

    unique_smiles = set([smile for smile_pair in smiles_pairs for smile in smile_pair])
    df = {'identifier': [], 'mzs': [], 'intensities': [], 'smiles': [], 'inchikey': [], 'formula': [], 'precursor_formula': [], 
      'parent_mass': [], 'precursor_mz': [], 'adduct': [], 'instrument_type': [], 'collision_energy': [], 'fold': [], 'simulation_challenge': [] }

    all_train_smiles = parse_mgf('data/ms2deepscore/train_combined_base.mgf', df, unique_smiles, allowed_adduct='[M+H]+', fold='train')
    all_valid_smiles = parse_mgf('data/ms2deepscore/valid_combined_base.mgf', df, unique_smiles,  allowed_adduct='[M+H]+', fold='val')
    all_test_smiles = parse_mgf('data/ms2deepscore/test_combined_base.mgf', df, unique_smiles, allowed_adduct='[M+H]+', fold='test')

    df = fill_dict_inchikey(df)
    df = pd.DataFrame(df)
    df.to_csv('data/ms2deepscore/splits/ms2deepscore_sampling/data.tsv', sep='\t', index=False)
    
    train_smiles = list(unique_smiles & all_train_smiles) 
    valid_smiles = list(unique_smiles & all_valid_smiles) 
    test_smiles = list(unique_smiles & all_test_smiles) 

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/splits.pkl', 'wb') as f:
        pickle.dump({
            'train': train_smiles,
            'valid': valid_smiles,
            'test': test_smiles
        },f)

    smile_to_spec = df.groupby('smiles')['identifier'].apply(list).to_dict()

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/smiles_pairs.pkl', 'rb') as f:
        smile_pairs = pickle.load(f)

    mol_pair_spec_list = {}

    counts = 0
    for s1, s2 in smile_pairs:
        if s1 not in smile_to_spec or s2 not in smile_to_spec:
            continue
        
        spec_list1 = smile_to_spec[s1]
        spec_list2 = smile_to_spec[s2]

        spec_pairs = list(product(spec_list1, spec_list2))

        mol_pair_spec_list[(s1,s2)] = spec_pairs

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/mol_pair_spec_list.pkl', 'wb') as f:
        pickle.dump(mol_pair_spec_list, f)
    
    df = {'identifier': [], 'mzs': [], 'intensities': [], 'smiles': [], 'inchikey': [], 'formula': [], 'precursor_formula': [], 
      'parent_mass': [], 'precursor_mz': [], 'adduct': [], 'instrument_type': [], 'collision_energy': [], 'fold': [], 'simulation_challenge': [] }

    all_train_smiles = parse_mgf('data/ms2deepscore/train_combined_base.mgf', df, None, allowed_adduct='[M+H]+', fold='train')
    all_valid_smiles = parse_mgf('data/ms2deepscore/valid_combined_base.mgf', df, None, allowed_adduct='[M+H]+', fold='val')
    all_test_smiles = parse_mgf('data/ms2deepscore/test_combined_base.mgf', df, None, allowed_adduct='[M+H]+', fold='test')

    df = fill_dict_inchikey(df)
    df = pd.DataFrame(df)
    df.to_csv('data/ms2deepscore/data.tsv', sep='\t', index=False)

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/all_splits.pkl', 'wb') as f:
        pickle.dump({
            'train': list(all_train_smiles),
            'valid': list(all_valid_smiles),
            'test': list(all_test_smiles)
        },f)

def get_flare_norm():
    
    df = pd.read_csv('data/ms2deepscore/data.tsv', sep='\t')
    df = df[df.fold == 'train']

    smiles = np.unique(df.smiles)
    smiles = [smile for smile in smiles if '.' not in smile]
    df = df[df.smiles.isin(smiles)]

    formulas = np.unique(df.formula)

    max_form_dict = {}
    for curr_form in formulas:
        form_dict = formula_str_to_dict(curr_form)
        for ele in form_dict:
            if ele not in max_form_dict:
                max_form_dict[ele] = 0
            if form_dict[ele] > max_form_dict[ele]:
                max_form_dict[ele] = form_dict[ele]

    ele_str = []
    count_str = []

    for ele in max_form_dict:
        ele_str.append(f"'{ele}'")
        count_str.append(str(max_form_dict[ele]))

    ele_str = "[" + ', '.join(ele_str) + "]"
    count_str = "[" + ', '.join(count_str) + "]"

    print(ele_str)
    print(count_str)

    yaml_data = {
        'elements': [ele for ele in max_form_dict],
        'flare_counts': [max_form_dict[ele] for ele in max_form_dict]
    }
    
    with open('data/ms2deepscore/norm_config.yaml', 'w') as f:
        yaml.dump(yaml_data, f)

def construct_flare_pred_data():
    with open('data/ms2deepscore/splits/ms2deepscore_sampling/mol_pair_spec_list.pkl', 'rb') as f:
        mol_pair_spec_list = pickle.load(f)

    cand_dict = {}

    for smile1, smile2 in mol_pair_spec_list:
        if ('.' in smile1) or ('.' in smile2):
            continue

        for s1, s2 in [ (smile1, smile2), (smile2, smile1) ]:
            if s1 not in cand_dict:
                cand_dict[s1] = [s1]

            cand_dict[s1].append(s2)

    for smile in cand_dict:
        cand_dict[smile] = np.unique(cand_dict[smile]).tolist()

    with open('data/ms2deepscore/splits/ms2deepscore_sampling/cands_sampling.json', 'w') as f:
        json.dump(cand_dict, f)


def _get_rep(spec_datas):

    with open('temp.mgf', 'w') as f: # overwrite file with an empty file
        pass

    for spec_data in tqdm.tqdm(spec_datas):
        spec = Spectrum(
            mz = spec_data['mz'],
            intensities=spec_data['intens'],
            metadata={
                "smiles": spec_data['smile'],
                "precursor_mz": spec_data['prec_mz'],
            }
        )

        #spec = ms_filters.select_by_mz(spec, mz_from=10, mz_to=1000)
        #if n_max_peaks is not None:
        #    spec = ms_filters.reduce_to_number_of_peaks(spec, n_max=n_max_peaks)
        #spec = ms_filters.normalize_intensities(spec)
        
        save_as_mgf(spec, "temp.mgf") # each time we append into the existing file
    
    with open('temp.mgf', 'r') as f:
        lines = f.readlines()
    
    lines = [ line.replace('PRECURSOR_MZ', "PEPMASS") for line in lines]
    
    with open('temp.mgf', 'w') as f:
        for line in tqdm.tqdm(lines):
            f.write(line)
    
    emb = dreams_embeddings('temp.mgf')
    os.remove('temp.mgf')

    return emb

def run_dreams():
    
    df = pd.read_csv('data/ms2deepscore/data.tsv', sep='\t')

    spec_id_list = []
    spec_datas = []

    for i,row in tqdm.tqdm(df.iterrows()):
        spec_id = row['identifier']
        curr_mz = np.array(row['mzs'].split(',')).astype(float)
        curr_intens = np.array(row['intensities'].split(',')).astype(float)
        curr_smile = row['smiles']
        curr_prec_mz = row['precursor_mz']

        spec_id_list.append(spec_id)
        spec_datas.append({
            "mz": curr_mz,
            "intens": curr_intens,
            "smile": curr_smile,
            "prec_mz": curr_prec_mz
        })

    rep = _get_rep(spec_datas)

    assert np.any(np.isnan(rep)) == False

    spec_to_rep = {}

    for curr_spec_id, curr_rep in zip(spec_id_list, rep):
        spec_to_rep[curr_spec_id] = curr_rep

    with open('ms2deepscore_dreams_emb.pkl', 'wb') as f:
        pickle.dump(spec_to_rep, f)


# 3 flags, for each meaningful stage

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
group = parser.add_mutually_exclusive_group(required=True)

group.add_argument("-t", "--init_ms2deepscore_data", action="store_true", help="Downloads and setups the raw mgf data from ms2deepscore")
group.add_argument("-i", "--init_data", action="store_true", help="Checks and processes any mgf split files for any dataset")
group.add_argument("-f", "--run_subform", action="store_true", help="Parallel batch run of peak subformulas, may want to put in screen")
group.add_argument("-m", "--build_mcs", action="store_true", help="Selects MCS pairs and saves smile pairs to construct MCS from")
group.add_argument("-r", "--run_mcs", action="store_true", help="Parallel batch run MCS calculation, may want to put in screen")
group.add_argument("-b", "--setup_build_files", action="store_true", help='Construct data files used by ML models')
group.add_argument("-d", "--build_dreams_pred", action="store_true", help='Construct frozen dreams representations')
group.add_argument("-n", "--get_flare_norm", action="store_true", help="Calculates the normalization constants for FLARE")
group.add_argument("-l", "--get_flare_data", action="store_true", help="Generates remaining data needed to run FLARE part of the pipeline")

    
args = parser.parse_args()

if args.init_ms2deepscore_data:
    download_ms2deepscore()
    merge_ms2deepscore()
    process_mgf()
elif args.init_data:
    ...
elif args.run_subform:
    run_subforms()
elif args.build_mcs:
    build_mcs()
elif args.run_mcs:
    run_mcs()
elif args.setup_build_files:
    construct_splits()
elif args.build_dreams_pred:
    run_dreams()
elif args.get_flare_norm:
    get_flare_norm()
elif args.get_flare_data:
    construct_flare_pred_data()
else:
    raise Exception('Should not be reaching')
