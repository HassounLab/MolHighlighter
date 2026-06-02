import pandas as pd
import tqdm
import numpy as np
from dreams.api import dreams_embeddings
from matchms import Spectrum
from matchms.exporting import save_as_mgf
import pickle
from src.preproc.MCS_calc import MCSBatchRun

import os

"""
with open('ori_data/gnps_study/smiles_pairs.pkl', 'rb') as f:
    all_pairs = pickle.load(f)

mcs_batch_run = MCSBatchRun('ori_data/gnps_study/mcs_pairs.pkl')
mcs_batch_run.run(all_pairs, timeout=1, num_workers=30)
mcs_batch_run.run(timeout=10, num_workers=30)
mcs_batch_run.run(timeout=60, num_workers=30)
mcs_batch_run.run(timeout=600, num_workers=5)
"""


"""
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

# Run GNPS study to get DreaMS embedding data

df = pd.read_csv('ori_data/gnps_study/test_df.tsv', sep='\t')

spec_id_list = []
spec_datas = []

for i,row in tqdm.tqdm(df.iterrows()):
    spec_id = row['identifier']
    print(type(row['mzs']))
    if pd.isna(row['mzs']):
        curr_mz = np.array([]).astype(float)
        curr_intens = np.array([]).astype(float)
    else:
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

with open('ori_data/gnps_study/ms2deepscore_dreams_emb.pkl', 'wb') as f:
    pickle.dump(spec_to_rep, f)
"""
