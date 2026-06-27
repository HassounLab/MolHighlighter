from typing import Optional

from rdkit import Chem


def get_edge_substruct_match(
    mcs_pattern: Chem.Mol,
    mol: Chem.Mol,
    idx_atom: Optional[tuple[int, ...]] = None,
    check_bond_type: bool = True,
) -> tuple[int, ...]:
    """

    Parameters:
    -----------
    mcs_patttern : rdkit.Chem.Mol
        rdkit molecule of the smarts pattern to get edge substructures on
    mol : rdkit.Chem.Mol
        rdkit molecule to get edge substructure match on
    idx_atom : tuple <int> [N_atoms_substructure] or None
        specifies index of atoms in mol which are part of substructure order of atoms matches order in mcs_pattern object. Default : None will automatically calculate the atom_idx, but will only use the first atom alignment
    check_bond_type : bool
        checks the bond type of matching bonds to smarts exactly match the molecule bond type, removing mismatching bonds from match


    Returns:
    --------
    edge_idx : tuple <int> [M_edges_substructure]
        specifies index of edges in mol which are part of substrcutre order of edgea matches order in mcs_pattern object
    """

    if idx_atom is None:
        idx_atom = mol.GetSubstructMatch(mcs_pattern)

    bond_to_idx = {(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()): i for i,bond in enumerate(mol.GetBonds())}

    idx_bond = []
    for bond in mcs_pattern.GetBonds():
        atom_i, atom_j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        tar_atom_i, tar_atom_j = idx_atom[atom_i], idx_atom[atom_j]

        tar_bond = mol.GetBondBetweenAtoms(tar_atom_i, tar_atom_j)
        if tar_bond.GetBondType() != bond.GetBondType() and check_bond_type:
            continue

        if (tar_atom_i, tar_atom_j) in bond_to_idx:
            bond_i = bond_to_idx[(tar_atom_i, tar_atom_j) ]
        else:
            bond_i = bond_to_idx[(tar_atom_j, tar_atom_i) ]

        idx_bond.append(bond_i)

    return tuple(idx_bond)
