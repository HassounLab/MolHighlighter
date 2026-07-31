"""Spectraverse dataset ingestion.

Downloads the official Princeton Spectraverse release (Zenodo record 19927403)
and converts it into the msgym-style ``data.tsv`` schema used across this
project, preserving the official integer 10-fold assignment.

The Spectraverse ``.mgf`` is self-contained: every ``BEGIN IONS`` block carries
``TITLE``, ``SMILES``, ``INCHIKEY``, ``ADDUCT``, ``FORMULA``, ``PRECURSOR_MZ``,
``PARENT_MASS``, ``INSTRUMENT_TYPE``, ``COLLISION_ENERGY_1``, integer ``FOLD``
and the peak list. We parse it directly (the ``.csv.gz`` is the same metadata in
tabular form and is downloaded as the canonical reference).

Output ``data.tsv`` columns match ``data_construction.parse_mgf``:
``identifier, mzs, intensities, smiles, inchikey, formula, precursor_formula,
parent_mass, precursor_mz, adduct, instrument_type, collision_energy, fold,
simulation_challenge`` -- except ``fold`` holds the integer Spectraverse fold
(0-9) instead of a train/val/test tag.
"""

import os
import re
import subprocess

import numpy as np
import pandas as pd
import tqdm

from src.utils.formula import formula_str_to_dict
from src.utils.formula import formula_dict_to_str
from src.preproc.data_construction import fill_dict_inchikey


SPECTRAVERSE_DIR = 'data/spectraverse'
CSV_URL = 'https://zenodo.org/records/19927403/files/spectraverse-1.0.2.csv.gz?download=1'
MGF_URL = 'https://zenodo.org/records/19927403/files/spectraverse-1.0.2.mgf?download=1'
CSV_PATH = os.path.join(SPECTRAVERSE_DIR, 'spectraverse-1.0.2.csv.gz')
MGF_PATH = os.path.join(SPECTRAVERSE_DIR, 'spectraverse-1.0.2.mgf')
DATA_TSV_PATH = os.path.join(SPECTRAVERSE_DIR, 'data.tsv')

# Columns of the emitted data.tsv (order matters for parse consistency).
_DF_COLUMNS = ['identifier', 'mzs', 'intensities', 'smiles', 'inchikey', 'formula',
               'precursor_formula', 'parent_mass', 'precursor_mz', 'adduct',
               'instrument_type', 'collision_energy', 'fold', 'simulation_challenge']


def download_spectraverse():
    """Download the Spectraverse csv.gz + mgf from Zenodo into ``data/spectraverse``."""
    os.makedirs(SPECTRAVERSE_DIR, exist_ok=True)
    subprocess.run(['wget', '-O', CSV_PATH, CSV_URL], check=True)
    subprocess.run(['wget', '-O', MGF_PATH, MGF_URL], check=True)


def _empty_df_dict():
    return {col: [] for col in _DF_COLUMNS}


def parse_spectraverse_mgf(mgf_path, allowed_adduct='[M+H]+'):
    """Parse the Spectraverse mgf into the msgym data.tsv column dict.

    Parameters
    ----------
    mgf_path : str
        Path to the Spectraverse ``.mgf``.
    allowed_adduct : str or None
        If given, keep only spectra with this adduct (default ``'[M+H]+'`` to
        match the rest of the pipeline, whose ``precursor_formula``/subformula
        logic assumes protonation). ``None`` keeps all adducts.

    Returns
    -------
    df_dict : dict of {str: list}
        Column dict with the 14 ``data.tsv`` fields; ``fold`` holds the integer
        Spectraverse fold as a string.
    """
    df = _empty_df_dict()

    with open(mgf_path, 'r', encoding='utf-8') as f:
        curr = {}
        is_valid = True
        mz_list = []
        intens_list = []

        for raw in tqdm.tqdm(f, desc='Parsing Spectraverse mgf'):
            line = raw.strip()
            if line == 'BEGIN IONS':
                curr = {}
                is_valid = True
                mz_list = []
                intens_list = []
            elif line == 'END IONS':
                if is_valid and 'smiles' in curr and 'fold' in curr:
                    # Fill defaults for optional fields.
                    curr.setdefault('inchikey', '')
                    curr.setdefault('formula', '')
                    curr.setdefault('precursor_formula', '')
                    curr.setdefault('parent_mass', 0.0)
                    curr.setdefault('adduct', '[M+?]?')
                    curr.setdefault('precursor_mz', 0.0)
                    curr.setdefault('instrument_type', '')
                    curr.setdefault('collision_energy', '')
                    curr['simulation_challenge'] = bool(curr.get('instrument_type')) and bool(curr.get('collision_energy'))

                    mz_arr = np.array(mz_list)
                    intens_arr = np.array(intens_list)
                    sort_idx = np.argsort(mz_arr)
                    curr['mzs'] = ','.join(str(mz) for mz in mz_arr[sort_idx])
                    curr['intensities'] = ','.join(str(it) for it in intens_arr[sort_idx])

                    if all(k in curr for k in _DF_COLUMNS):
                        for key in _DF_COLUMNS:
                            df[key].append(curr[key])
            elif line.startswith('TITLE='):
                curr['identifier'] = line[len('TITLE='):]
            elif line.startswith('SMILES='):
                curr['smiles'] = line[len('SMILES='):]
            elif line.startswith('INCHIKEY='):
                curr['inchikey'] = line[len('INCHIKEY='):].split('-')[0]
            elif line.startswith('FORMULA='):
                formula = line[len('FORMULA='):]
                curr['formula'] = formula
                form_dict = formula_str_to_dict(formula)
                form_dict['H'] = form_dict.get('H', 0) + 1
                curr['precursor_formula'] = formula_dict_to_str(form_dict)
            elif line.startswith('PARENT_MASS='):
                try:
                    curr['parent_mass'] = float(line[len('PARENT_MASS='):])
                except ValueError:
                    curr['parent_mass'] = 0.0
            elif line.startswith('PRECURSOR_MZ='):
                try:
                    prec_mz = float(line[len('PRECURSOR_MZ='):])
                except ValueError:
                    prec_mz = 0.0
                if prec_mz > 1000:
                    is_valid = False
                curr['precursor_mz'] = prec_mz
            elif line.startswith('ADDUCT='):
                adduct = line[len('ADDUCT='):]
                if allowed_adduct is not None and adduct != allowed_adduct:
                    is_valid = False
                curr['adduct'] = adduct
            elif line.startswith('INSTRUMENT_TYPE='):
                curr['instrument_type'] = line[len('INSTRUMENT_TYPE='):]
            elif line.startswith('COLLISION_ENERGY_1='):
                ce = line[len('COLLISION_ENERGY_1='):]
                curr['collision_energy'] = '' if ce.lower() == 'nan' else ce
            elif line.startswith('FOLD='):
                curr['fold'] = line[len('FOLD='):]
            elif re.match(r'^[0-9]+(\.[0-9]+)?[ \t]+[0-9]+(\.[0-9]+([eE][-+]?[0-9]+)?)?$', line):
                mz, intens = line.split()
                mz_list.append(float(mz))
                intens_list.append(float(intens))

    return df


def build_spectraverse_tsv(mgf_path=MGF_PATH, out_tsv=DATA_TSV_PATH, allowed_adduct='[M+H]+'):
    """Parse the Spectraverse mgf and write ``data/spectraverse/data.tsv``.

    Returns
    -------
    smile_to_fold : dict
        Maps each retained SMILES to its integer Spectraverse fold. When a
        SMILES appears in more than one fold (should not happen for the official
        molecule split) the first-seen fold wins.
    """
    df_dict = parse_spectraverse_mgf(mgf_path, allowed_adduct=allowed_adduct)
    df_dict = fill_dict_inchikey(df_dict)
    df = pd.DataFrame(df_dict)
    os.makedirs(os.path.dirname(out_tsv), exist_ok=True)
    df.to_csv(out_tsv, sep='\t', index=False)

    smile_to_fold = {}
    for smile, fold in zip(df_dict['smiles'], df_dict['fold']):
        if smile not in smile_to_fold:
            smile_to_fold[smile] = int(fold)

    print(f'Wrote {len(df)} spectra ({len(smile_to_fold)} unique molecules) to {out_tsv}')
    return smile_to_fold
