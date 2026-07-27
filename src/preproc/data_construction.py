from rdkit import Chem
import tqdm
import re

from src.preproc.mist_form import extract_adduct_info
from src.preproc.mist_form import formula_to_dict
from src.preproc.mist_form import MistSubformulaPredictor

from src.utils.formula import formula_str_to_dict
from src.utils.formula import formula_dict_to_str

from matchms.importing import load_spectra
import numpy as np
import json
import os

import multiprocessing as mp

def merge_mgf(target_mgf_path: str, *source_mgf_path: str, canonize_smiles=False, smile_key='SMILES') -> None:
    """
    Merges contents of each mgf file path given and saves the combined mgf into the target_mgf_path

    Parameters
    ----------
    target_mgf_path : str
        path of mgf to save contents of merged mgf into
    *source_mgf_path : str
        parameter list of path to mgf files to merge
    canonize_smiles : bool 
        keyword only argument when set True will change mgf smiles field to canonical smiles

    Raises
    ------
    ValueError
        No `*source_mgf_path` are provided
    """

    if len(source_mgf_path) == 0:
        raise ValueError('Must include atleast one source_mgf_path')

    with open(target_mgf_path, 'w') as f:
        for curr_path in source_mgf_path:
            with open(curr_path, 'r') as f_read:
                with tqdm.tqdm() as pbar:
                    for line in f_read:
                        if line[:len(f'{smile_key}=')] == f'{smile_key}=' and canonize_smiles:
                            curr_smile = line[len(f'{smile_key}='):].strip()
                            if canonize_smiles:
                                canon_smiles = Chem.CanonSmiles(curr_smile, useChiral=False)
                                canon_smiles = Chem.CanonSmiles(canon_smiles, useChiral=False)
                                f.write(f'{smile_key}={canon_smiles}\n')
                            else:
                                f.write(f'{smile_key}={curr_smile}\n')

                        else:
                            f.write(line)

                        if line.strip() == 'END IONS':
                            pbar.update(1)

                    f.write('\n')

def get_all_fields(train_mgf_path, valid_mgf_path, test_mgf_path):

    # find all unique field names across all provided mgfs. provides 2 returns, first a list of fields that are shared by all entires of all mgfs, second fields which appear atleast once

    all_fields = set()
    universal_fields = None

    for mgf_path in [train_mgf_path, valid_mgf_path, test_mgf_path]:
        for spectrum in load_spectra(mgf_path):
            curr_fields = set(spectrum.metadata.keys())
            all_fields |= curr_fields
            if universal_fields is None:
                universal_fields = curr_fields.copy()
            else:
                universal_fields = universal_fields & curr_fields

    return list(universal_fields or set()), list(all_fields)


def assign_title(train_mgf_path, valid_mgf_path, test_mgf_path):
    """Assigns each spectra in mgf a TITLE field to uniquely identify each spectra."""
    index = 0
    add_title = False

    lines = []
    with open(train_mgf_path, 'r') as f:
        for line in f:
            if line.strip() == 'BEGIN IONS':
                add_title = True
            elif add_title:
                lines.append('TITLE=MS2DEEPSCOREID%010d\n'%index)
                add_title = False
            lines.append(line)
            if line.strip() == 'END IONS':
                index += 1
    with open(train_mgf_path, 'w') as f:
        for line in lines:
            f.write(line)
    
    lines = []
    with open(valid_mgf_path, 'r') as f:
        for line in f:
            if line.strip() == 'BEGIN IONS':
                add_title = True
            elif add_title:
                lines.append('TITLE=MS2DEEPSCOREID%010d\n'%index)
                add_title = False
            lines.append(line)
            if line.strip() == 'END IONS':
                index += 1
    with open(valid_mgf_path, 'w') as f:
        for line in lines:
            f.write(line)

    lines = []
    with open(test_mgf_path, 'r') as f:
        for line in f:
            if line.strip() == 'BEGIN IONS':
                add_title = True
            elif add_title:
                lines.append('TITLE=MS2DEEPSCOREID%010d\n'%index)
                add_title = False
            lines.append(line)
            if line.strip() == 'END IONS':
                index += 1
    with open(test_mgf_path, 'w') as f:
        for line in lines:
            f.write(line)

def find_formula_elements(train_mgf_path, valid_mgf_path, test_mgf_path, element_stats_path):
    """Parses elements counts in formula for training and all elements used across formula and adducts (used for subformula predictor)"""

    periodic_table = Chem.GetPeriodicTable()
    adduct_elements = {}
    formula_element_counts = {}

    all_elements = []

    for spectrum in tqdm.tqdm(load_spectra(train_mgf_path)):
        adduct = spectrum.get('adduct')
        if adduct not in adduct_elements:
            try:
                multiplicity, charge, adduct_form = extract_adduct_info(adduct)
            except:
                continue
            adduct_ele_list = [ele for ele in adduct_form]
            adduct_elements[adduct] = adduct_ele_list
            for ele in adduct_form:
                if ele not in all_elements:
                    all_elements.append(ele)
            

        formula = spectrum.get('formula')
        formula_dict = formula_to_dict(formula)
        for ele in formula_dict:
            if ele not in all_elements:
                all_elements.append(ele)

        for ele in formula_dict:
            if ele not in formula_element_counts:
                formula_element_counts[ele] = []

            formula_element_counts[ele].append(formula_dict[ele])
        
    for spectrum in tqdm.tqdm(load_spectra(valid_mgf_path)):
        adduct = spectrum.get('adduct')
        if adduct not in adduct_elements:
            try:
                multiplicity, charge, adduct_form = extract_adduct_info(adduct)
            except:
                continue
            adduct_ele_list = [ele for ele in adduct_form]
            adduct_elements[adduct] = adduct_ele_list
            for ele in adduct_form:
                if ele not in all_elements:
                    all_elements.append(ele)

        formula = spectrum.get('formula')
        formula_dict = formula_to_dict(formula)
        for ele in formula_dict:
            if ele not in all_elements:
                all_elements.append(ele)
    
    for spectrum in tqdm.tqdm(load_spectra(test_mgf_path)):
        adduct = spectrum.get('adduct')
        if adduct not in adduct_elements:
            try:
                multiplicity, charge, adduct_form = extract_adduct_info(adduct)
            except:
                continue
            adduct_ele_list = [ele for ele in adduct_form]
            adduct_elements[adduct] = adduct_ele_list
            for ele in adduct_form:
                if ele not in all_elements:
                    all_elements.append(ele)

        formula = spectrum.get('formula')
        formula_dict = formula_to_dict(formula)
        for ele in formula_dict:
            if ele not in all_elements:
                all_elements.append(ele)


    adduct_elements_used = []
    for ele in all_elements:
        if ele not in adduct_elements_used:
            try:
                periodic_table.GetMostCommonIsotopeMass(ele)
            except:
                continue
            adduct_elements_used.append(ele)

    train_elements = [] # ele for ele in formula_element_counts]
    for ele in formula_element_counts:
        try:
            periodic_table.GetMostCommonIsotopeMass(ele)
        except:
            continue

        train_elements.append(ele)
        
    train_max_element = [int(np.max(formula_element_counts[ele])) for ele in train_elements] 
    train_mean_element = [float(np.mean(formula_element_counts[ele])) for ele in train_elements]
    train_std_element = [float(np.std(formula_element_counts[ele])) for ele in train_elements]

    print('adduct elements', type(adduct_elements_used), type(adduct_elements_used[0]))
    print('train elements', type(train_elements), type(train_elements[0]))
    print('train max elements', type(train_max_element), type(train_max_element[0]))
    print('train mean elements', type(train_mean_element), type(train_mean_element[0]))
    print('train std elements', type(train_std_element), type(train_std_element[0]))
        
    #with open("data/ms2deepscore/element_data.json", "w") as f:
    with open(element_stats_path, "w") as f:
        json.dump({
            "adduct_elements_used": adduct_elements_used,
            "train_elements": train_elements,
            "train_max_element": train_max_element,
            "train_mean_element": train_mean_element,
            "train_std_element": train_std_element
        }, f, indent=4) 


def run_subform(curr_entry, subform_predictor, save_path_dir):
    try:
        mzs = curr_entry['mzs']
        intensities = curr_entry['intensities']

        spec = np.hstack([mzs.reshape((-1, 1)), intensities.reshape((-1, 1))])
        formula = curr_entry['formula']
        adduct = curr_entry['adduct']

        output_dict = subform_predictor.assign_subforms(formula, spec, adduct)
    except:
        return

    spec_id = curr_entry['identifier']

    with open(f'{save_path_dir}/%s.json'%spec_id, 'w') as f:
        json.dump(output_dict, f, indent=4)

def worker(data_queue, result_queue, subform_predictor, save_path_dir, timeout):
    while True:
        try:
            curr_entry = data_queue.get(timeout=1)
        except queue.Empty:
            continue

        if curr_entry is None:
            break

        p = mp.Process(target=run_subform, args=(curr_entry, subform_predictor, save_path_dir))
        p.start() 
        p.join(timeout)

        if p.is_alive():
            p.terminate()
            p.join()
            result_queue.put(f'timeout on {curr_entry["identifier"]}')
        else:
            result_queue.put(f'success on {curr_entry["identifier"]}')

def calc_subformulas(train_mgf_path, valid_mgf_path, test_mgf_path, element_stats_path, save_path_dir):
    all_data = []

    periodic_table = Chem.GetPeriodicTable()
    for file_path in [train_mgf_path, valid_mgf_path, test_mgf_path]:
        for spectrum in tqdm.tqdm(load_spectra(file_path)):
            spec_id = spectrum.get('title')
            if os.path.isfile(f'{save_path_dir}/%s.json'%spec_id):
                continue
            if spectrum.get('precursor_mz') > 1000:
                continue

            adduct = spectrum.get('adduct')
            formula = spectrum.get('formula')
            try:
                multiplicity, charge, adduct_form = extract_adduct_info(adduct)
                form_dict = formula_to_dict(formula)

                for ele in adduct_form:
                    periodic_table.GetMostCommonIsotopeMass(ele)
                for ele in form_dict:
                    periodic_table.GetMostCommonIsotopeMass(ele)
            except:
                continue

            curr_entry = {}
            curr_entry['mzs'] = spectrum.peaks.mz
            curr_entry['intensities'] = spectrum.peaks.intensities
            curr_entry['intensities'] = curr_entry['intensities']/np.max(curr_entry['intensities'])
            curr_entry['formula'] = formula
            curr_entry['adduct'] = adduct
            curr_entry['identifier'] = spec_id

            all_data.append(curr_entry)

    timeout = 600
    num_proc = 10

    data_queue = mp.Queue()
    result_queue = mp.Queue()

    with open(element_stats_path, "r") as f:
        element_data = json.load(f)

    subform_predictor = MistSubformulaPredictor(element_data["adduct_elements_used"])
    workers = [mp.Process(target=worker, args=(data_queue, result_queue, subform_predictor, save_path_dir, timeout)) for i in range(num_proc)]

    for w in workers:
        w.start()

    for curr_entry in all_data:
        data_queue.put(curr_entry)

    with tqdm.tqdm(total=len(all_data)) as pbar:
        for i in range(len(all_data)):
            result_queue.get()
            pbar.update(1)

    for i in range(len(workers)):
        data_queue.put(None)
    for w in workers:
        w.join()


def parse_mgf(mgf_path, df, valid_smiles, allowed_adduct='[M+H]+', fold='train', title_field='TITLE'):

    assert (allowed_adduct == '[M+H]+') or (allowed_adduct is None)
    
    all_unique_smiles = []
    
    with open(mgf_path, 'r', encoding="utf-8") as f:

        curr_data = {}
        is_valid = True
        mz_list = []
        intens_list = []

        all_lines = f.readlines()
        for line in tqdm.tqdm(all_lines, total=len(all_lines)):
            line = line.strip()
            if 'END IONS' == line:

                if 'smiles' in curr_data:
                    if 'inchikey' not in curr_data:
                        curr_data['inchikey'] = ""
                    if 'formula' not in curr_data:
                        curr_data['formula'] = ""
                    if 'precursor_formula' not in curr_data:
                        curr_data['precursor_formula'] = ""
                    if 'parent_mass' not in curr_data:
                        curr_data['parent_mass'] = 0.0
                if 'adduct' not in curr_data:
                    curr_data['adduct'] = '[M+?]?'

                

                if 'collision_energy' in curr_data and 'instrument_type' in curr_data:
                    curr_data['simulation_challenge'] = True
                else:
                    curr_data['simulation_challenge'] = False
                    if 'collision_energy' not in curr_data:
                        curr_data['collision_energy'] = ''
                    if 'instrument_type' not in curr_data:
                        curr_data['instrument_type'] = ''

                mz_list = np.array(mz_list)
                intens_list = np.array(intens_list)
                sort_idx = np.argsort(mz_list)

                mz_list = mz_list[sort_idx]
                intens_list = intens_list[sort_idx]

                mz_list = [str(mz) for mz in mz_list]
                intens_list = [str(intens) for intens in intens_list]

                curr_data['fold'] = fold
                
                
                curr_data['mzs'] = ','.join(mz_list)
                curr_data['intensities'] = ','.join(intens_list)


                if is_valid:
                    if len(curr_data) != len(df):
                        print([k for k in df if k not in curr_data])
                        print(curr_data)
                        break
                    for key in curr_data:
                        df[key].append(curr_data[key])
                    all_unique_smiles.append(curr_data['smiles'])
                    
                curr_data = {}
                is_valid = True
                mz_list = []
                intens_list = []

            elif re.search(f'^{title_field}=.*$', line) is not None:
                curr_spec_id = re.split(f'^{title_field}=(.*)$', line)[1]
                curr_data['identifier'] = curr_spec_id
            elif re.search('^SMILES=.*$', line) is not None:
                curr_smiles = re.split('^SMILES=(.*)$', line)[1]
                curr_data['smiles'] = curr_smiles
                if valid_smiles is not None and curr_smiles not in valid_smiles:
                    is_valid = False
            elif re.search('^INCHI_AUX=.*$', line) is not None:
                curr_inchi =  re.split('^INCHI_AUX=(.*)$', line)[1]
                curr_inchi = curr_inchi.split('-')[0]
                curr_data['inchikey'] = curr_inchi
            elif re.search('^FORMULA=.*$', line) is not None:
                curr_formula = re.split('^FORMULA=(.*)$', line)[1]
                curr_data['formula'] = curr_formula
                curr_formula_dict = formula_str_to_dict(curr_formula)
                if 'H' not in curr_formula_dict:
                    curr_formula_dict['H'] = 0
                curr_formula_dict['H'] += 1
                curr_formula = formula_dict_to_str(curr_formula_dict)
                curr_data['precursor_formula'] = curr_formula
            elif re.search('^PARENT_MASS=.*$', line) is not None:
                parent_mass = re.split('^PARENT_MASS=(.*)$', line)[1]
                parent_mass = float(parent_mass)
                curr_data['parent_mass'] = parent_mass
            elif re.search('^PRECURSOR_MZ=.*$', line) is not None:
                prec_mz = re.split('^PRECURSOR_MZ=(.*)$', line)[1]
                prec_mz = float(prec_mz)
                if prec_mz > 1000:
                    is_valid = False
                curr_data['precursor_mz'] = prec_mz
            elif re.search('^ADDUCT=.*$', line) is not None:
                adduct = re.split('^ADDUCT=(.*)$', line)[1]
                if allowed_adduct is not None and adduct != allowed_adduct:
                    is_valid = False
                curr_data['adduct'] = adduct
            elif re.search('^INSTRUMENT_TYPE=.*$', line) is not None:
                curr_inst = re.split('^INSTRUMENT_TYPE=(.*)$', line)[1]
                curr_data['instrument_type'] = curr_inst
            elif re.search('^COLLISION_ENERGY=.*$', line) is not None:
                curr_energy = re.split('^COLLISION_ENERGY=(.*)$', line)[1]
                curr_data['collision_energy'] = curr_energy
                
            elif re.search('^[0-9]+(\.[0-9]+)? [0-9]+(\.[0-9]+)?$', line) is not None:
                mz, intens = line.split(' ')
                mz = float(mz)
                intens = float(intens)
                mz_list.append(mz)
                intens_list.append(intens)

            else:
                pass

    all_unique_smiles = set(all_unique_smiles)
    return all_unique_smiles

def fill_dict_inchikey(df_dict):
    
    smile_to_inchi = {}

    for i in range(len(df_dict['identifier'])):
        smile = df_dict['smiles'][i]
        inchi = df_dict['inchikey'][i]

        if inchi != '':
            continue
        if smile in smile_to_inchi:
            inchi = smile_to_inchi[smile]
        else:
            mol = Chem.MolFromSmiles(smile)
            inchi = Chem.inchi.MolToInchiKey(mol).split('-')[0]
            smile_to_inchi[smile] = inchi

        df_dict['inchikey'][i] = inchi

    return df_dict
