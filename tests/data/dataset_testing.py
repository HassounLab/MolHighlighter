# 5) make sure that mgf data matches with data frame by spectra id
# 6) make sure that mgf data matches with paired spectra by split
# 7) make sure that the subformulae are correctly id matched
# 8) make sure that data frame matches splits
# 9) checks dataset object matches data split



def is_mgf_split_match_df_spec_id(df, train_mgf_path, valid_mgf_path, test_mgf_path):
    pass

def _get_mcs_idx(smile, smarts):
    mol = Chem.MolFromSmiles(smile)
    smarts = Chem.MolFromSmarts(smarts)

    idx = mol.GetSubstructMatches(smarts)
    if len(idx) == 0:
        Chem.Kekulize(mol, clearAromaticFlags=True)
        Chem.Kekulize(smarts, clearAromaticFlags=True)
        idx = mol.GetSubstructMatches(smarts)

    return idx


def is_mcs_smarts_substructure_smiles(mol_pair_spec_list, mcs_pairs):
    for smile1, smile2 in mol_pair_spec_list:
        if (smile1, smile2) in mol_pair_spec_list:
            smarts = mol_pair_spec_list[(smile1, smile2)][0]
        elif (smile2, smile1) in mol_pair_spec_list:
            smarts = mol_pair_spec_list[(smile2, smile1)][0]
        else:
            assert False == "Missing smiles pairs in mcs_pairs"

        if smarts is None or smarts == '':
            continue

        idx1 = _get_mcs_idx(smile1, smarts)
        idx2 = _get_mcs_idx(smile2, smarts)

        assert len(idx1) > 0
        assert len(idx2) > 0

        assert len(idx1[0]) == len(idx2[0])

def is_pair_spectra_match_mcs(mol_pair_spec_list, mcs_pairs):
    for smile1, smile2 in mol_pair_spec_list:
        assert (smile1, smile2) in mcs_pairs

def is_pair_spectra_match_smiles(mol_pair_spec_list, df):
    spec_to_smile = {row['identifier']:row['smiles'] for i,row in df.iterrows()}
    for smile1, smile2 in mol_pair_spec_list:
        for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
            assert spec_to_smile[spec1] == smile1
            assert spec_to_smile[spec2] == smile2



def is_pairs_match_smiles_divide(mol_pair_spec_list, splits):
    train_smiles = set(splits['train'])
    valid_smiles = set(splits['valid'])
    test_smiles = set(splits['test'])

    def get_split_name(smile):
        if smile in train_smiles:
            return 'train'
        elif smile in valid_smiles:
            return 'valid'
        elif smile in test_smiles:
            return 'test'
        else:
            return 'none'

    is_valid_split_name = lambda split_name: split_name != 'none'

    get_split_name = lambda smile: 'train' if smile in train_smiles 

    for smile1, smile2 in mol_pair_spec_list:
        split1 = get_split_name(smile1)
        split2 = get_split_name(smile2)

        assert is_valid_split_name(split1)
        assert is_valid_split_name(split2)

        assert split1 == split2


