import re
import numpy as np

from rdkit import Chem
from functools import reduce

def extract_adduct_info(adduct_str: str) -> (int, int, dict):
    """
    From a string specifying the adduct, will automatically extract the charge, precursor mass multiplicity, and formula for the net element change from the adduct (excluding multiplicity)

    Each adduct formula is in from of:
        B) <mol_num><Element1><Num1>...<ElementN><NumN>, <mol_num> specifies copies of the cumulative formula of successive entires (i.e. 2H2O = 2 water molecules)

    Parameters
    ----------
    adduct_str : str
        Specifies the adduct type of the precursor, appears in following format: [<multiplicity>M{+|-}<adduct_formula_1>{+|-}...]<charge_num>{+|-}

    Returns
    -------
    multiplicity : int
        The number of copies of the precursor mass appears in the adduct, i.e 2M or 3M 
    charge : int
        signed integer of the charge of the adduct
    adduct_formula : dict[str, int]
        dictionary of element counts of net modification in element counts the adduct has compared to the precursor with multiplicity. Counts can be negative, does not include elements that do not change counts

    Raises
    ------
    ValueError
        `adduct_str` provided is not in the correct format

    Examples
    -------
    >>> extract_adduct_info('[2M+Na3-HNa]3-')
    (2, -3, {'Na':2, 'H': -1})
    """

    if re.search('^\[[0-9]*M((\+|\-).*)*\]([0-9])*(\+|\-)$', adduct_str) is None:
        raise ValueError(f'adduct_str: {adduct_str} is invalid')

    charge = adduct_str.split(']')[-1]
    sign = charge[-1]
    if len(charge) == 1:
        charge = 1
    else:
        charge = int(charge[:-1])
    if sign == '-':
        charge = -charge

    _, adduct_data, _ = re.split('\[|\]', adduct_str)
    adduct_splits = re.split('[+-]', adduct_data)
    
    if adduct_splits[0] == 'M':
        multiplicity = 1
    else:
        multiplicity = int(adduct_splits[0][:-1])

    adduct_form_dict = {}

    index = len(adduct_splits[0])
    for adduct_form in adduct_splits[1:]:
        is_add = adduct_data[index] == '+'

        formula_multiplicity = 1
        for (curr_formula_multiplicity, chem_symbol, num) in re.findall("(^[0-9]*)|(?:([A-Z][a-z]*)([0-9]*))", adduct_form):
            if curr_formula_multiplicity != "":
                formula_multiplicity = int(curr_formula_multiplicity)
            if chem_symbol == '':
                continue

            num = 1 if num == "" else int(num)
            if chem_symbol not in adduct_form_dict:
                adduct_form_dict[chem_symbol] = 0

            if is_add:
                adduct_form_dict[chem_symbol] += formula_multiplicity * num
            else:
                adduct_form_dict[chem_symbol] -= formula_multiplicity * num
        
        index += 1 + len(adduct_form)

    return multiplicity, charge, adduct_form_dict



def formula_to_dict(chem_formula: str) -> dict[str, int]:
    """
    Given a chemical formula string convert into dictionary of element atom counts
    
    Parameters
    ----------
    chem_formula : str
        chemcial formula string
    
    Returns
    -------
    formula_dict : dict[str, int]
        dictionary of each element in `chem_formula` with atom count for that formula
    """
    formula_dict = {}

    for (chem_symbol, num) in re.findall("([A-Z][a-z]*)([0-9]*)", chem_formula):
        num = 1 if num == "" else int(num)
        formula_dict[chem_symbol] = num

    return formula_dict

# TODO: create class object which can then create necessary components

# get elements
# automatically calculate RDBE vector based on given elements
# get monotomic masses
# store adduct shifts dict
# upon new adduct update value

class MistSubformulaPredictor:

    """
    Predicts peak subformulas given the parent formula, adduct, and spectra

    Parameters
    ----------
    element_list : list <str> [E_num_elements]
        list of elements of atomic symbol used by subformula. Adducts and subfromulas of all predicted subformula must contain only elements in this list

    Constants
    ---------
    ELECTRON_MASS : float
        mass of an electron

    Attributes
    ----------
    element_list : list <str> [E_num_elements]
        list of elements of atomic symbol used by subformula. Adducts and subfromulas of all predicted subformula must contain only elements in this list
    element_vectors : np.ndarray <int> [E_num_elements, E_num_elements]
        ith row of matrix specifies one-hot vector corresponding to ith element in `element_list`. One-hot vector of ith element has only ith dimension on.
    element_to_position : dict [str, np.ndarray [E_num_elements] ]
        maps elemental symbol into one-hot vector corresponding of element
    element_to_ind : dict [str, int]
        maps elemental symbol into index in `element_list`
    monatomic_mass : np.ndarray <float> [E_num_elements]
        monatomic mass of the most common iostope mass of each element
    element_to_mass : dict [str, float]
        maps atomic symbol of element ot monatomic mass
    rdbe_mult : np.ndarray <float> [E_num_elements]
        RDBE linear contribution for each element in `element_list`

    """

    ELECTRON_MASS = 0.00054858

    def __init__(self, element_list: list):
        self.element_list = element_list
        self.element_vectors =  np.eye(len(self.element_list))
        self.element_to_position = dict(zip(self.element_list, self.element_vectors))
        self.element_to_ind = dict(zip(self.element_list, np.arange(len(self.element_list))))

        periodic_table = Chem.GetPeriodicTable()
        self.monatomic_mass = np.array([periodic_table.GetMostCommonIsotopeMass(ele) for ele in self.element_list])
        self.element_to_mass = dict(zip(self.element_list, self.monatomic_mass))

        rdbe_els = ["C", "N", "P", "H", "Cl", "Br", "I", "F"] #RBDE relvent elements
        rdbe_weights = [2, 1, 1, -1, -1, -1, -1, -1] # Carbon has weight 2, Hydrgoen/halogen has weight -1, nitrogen family has weight 1, seems to double the weight normally used for RDBE

        self.rdbe_mult = np.zeros_like(self.element_vectors[0])
        for k, v in zip(rdbe_els, rdbe_weights):
            if k in self.element_to_ind:
                self.rdbe_mult[self.element_to_ind[k]] = v

    def formula_to_dense(self, chem_formula: str) -> np.ndarray:
        """ 
        Given a chemical formula string convert into atom counts, stored in order of elements based on defintions.py

        Parameters
        ----------
        chem_formula : str
            chemical formula string

        Returns
        -------
        formula_vec : np.ndarray <int> [D_num_elements]
            array of counts of each element in the formula
        """

        total_onehot = []
        for (chem_symbol, num) in re.findall("([A-Z][a-z]*)([0-9]*)", chem_formula):
            # Convert num to int
            num = 1 if num == "" else int(num)
            one_hot = self.element_to_position[chem_symbol].reshape(1, -1)
            one_hot_repeats = np.repeat(one_hot, repeats=num, axis=0)
            total_onehot.append(one_hot_repeats)

        # Check if null
        if len(total_onehot) == 0:
            dense_vec = np.zeros(len(self.element_to_position))
        else:
            dense_vec = np.vstack(total_onehot).sum(0)

        return dense_vec

    def cross_sum(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """ 
        Calculates the sum between each pair of rows in the 2 given parameters. Results are flattened into a list of row pair sums

        Order stored comparing each row of y compared to each row of x, followed by next y, etc.

        Parameters
        ----------
        x : np.ndarray <float> [N_num_rows, D_cols]
            first array to pairwise sum each row aginst
        y : np.ndarray <float> [M_num_rows, D_cols]
            second array to pairwise sum each row aginst

        Returns
        -------
        cross_sum_list : np.ndarray <float> [N_num_rows * M_num_rows, D_cols]
            sum of each pairwise of row vectors all concanated togethor
        """
        return (np.expand_dims(x, 0) + np.expand_dims(y, 1)).reshape(-1, y.shape[-1])

    def rdbe_filter(self, form_vec_list: np.ndarray) -> np.ndarray:
        """ 
        Applied RDBE filter to find formulas which have a a ring double bond equvilant (RDBE) atleast 0. This finds formulas that are likely valid

        RDBE is calculated as: 1 + num_carbon + 0.5 * num_nitrogen_family_atoms - 0.5 * num_halogen_family_atoms - 0.5 * num_hydrogen

        Parameters
        ----------
        form_vec_list : np.ndarray <int> [N_num_formulas, D_num_elements]
            an array where each row is a formula specifying the number of elements in the formula at each index of the row

        Returns
        -------
        filter_inds :  np.ndarray <int> [F_filtered_formulas]
            specifies indicies of which formulas in `form_vec_list` pass the rdbe filter
        """

        rdbe_total = 1 + 0.5 * form_vec_list.dot(self.rdbe_mult)
        filter_inds = np.argwhere(rdbe_total >= 0).flatten()
        return filter_inds

    def get_all_subsets_dense(self, dense_formula: str) -> (np.ndarray, np.ndarray):
        """ 
        Obtains all possible subformula of given parent formula that passes RDBE filter

        Parameters
        ----------
        dense_formula : str
            parent chemical formula which all subformulas are built from

        Returns
        -------
        cross_prod : np.ndarray <int> [N_num_formula, D_num_elements]
            array where each row provides a valid possible subformula, storing atom counts in each row
        all_masses : np.ndarray <float> [N_num_formula]
            array specifying the mass in daltons of each formula
        """

        non_zero = np.argwhere(dense_formula > 0).flatten()

        vectorized_formula = []
        for nonzero_ind in non_zero:
            temp = self.element_vectors[nonzero_ind] * np.arange(
                0, dense_formula[nonzero_ind] + 1
            ).reshape(-1, 1)
            vectorized_formula.append(temp)

        zero_vec = np.zeros((1, self.element_vectors.shape[-1]))
        cross_prod = reduce(self.cross_sum, vectorized_formula, zero_vec)

        cross_prod_inds = self.rdbe_filter(cross_prod)
        cross_prod = cross_prod[cross_prod_inds]
        all_masses = cross_prod.dot(self.monatomic_mass)
        return cross_prod, all_masses

    def get_all_subsets(self, chem_formula: str) -> (np.ndarray, np.ndarray):
        """ 
        Obtains all possible subformula of given parent formula that passes RDBE filter (differs from get_all_subsets_dense, by getting solution using chemcial formula string)

        Parameters
        ----------
        chem_formula : str
            parent chemical formula which all subformulas are built from

        Returns
        -------
        cross_prod : np.ndarray <int> [N_num_formula, D_num_elements]
            array where each row provides a valid possible subformula, storing atom counts in each row
        all_masses : np.ndarray <float> [N_num_formula]
            array specifying the mass in daltons of each formula
        """
        dense_formula = self.formula_to_dense(chem_formula)
        return self.get_all_subsets_dense(dense_formula)

    def clipped_ppm(self, mass_diff: np.ndarray, parentmass: np.ndarray) -> np.ndarray:
        """ 
        Calculates ppm of mass difference of theoretical formula to peak, but clips peak masses less than 200, assigning them to 200

        Parameters
        ----------
        mass_diff : np.ndarray <float> [T_total_peaks]
            absolute difference in mass between peak mass and mass of best assigned subformula for all peaks across all spectra flattened togethor
        parentmasss : np.ndarray <float> [T_total_peaks]
            mass of each peak in `mass_diff`, to calculate ppm relative to, clips to 200 Da when below 200
            
        Returns
        -------
        ppm : np.ndarray <float> [T_total_peaks]
            ppm of each `mass_diff`
        """

        parentmass_copy = parentmass * 1
        parentmass_copy[parentmass < 200] = 200
        ppm = mass_diff / parentmass_copy * 1e6
        return ppm

    def vec_to_formula(self, form_vec: np.ndarray) -> str:
        """
        Converts vector of formula counts ordered by `element_vectors` into a formula string

        
        Parameters
        ----------
        form_vec : np.ndarray <int> [D_num_elements]
            atoms counts of each element in the formula, vector index ordered by `CEHM_ELEMS_SMALL` global

        Returns
        -------
        chem_formula : str
            chemical formula string of `form_vec`
        """

        build_str = ""
        for i in np.argwhere(form_vec > 0).flatten():
            el = self.element_list[i]
            ct = int(form_vec[i])
            new_item = f"{el}{ct}" if ct > 1 else f"{el}"
            build_str = build_str + new_item
        return build_str

    def assign_subforms(self, form: str, spec: np.ndarray, ion_type: str, mass_diff_thresh: float = 15) -> dict:
        """
        Assigns each peak to a subformula given the parent formula and adduct of the spectra, peaks unable to be assigned are dropped

        
        Parameters
        ----------
        form : str
            parent formula given as a string
        spec : np.ndarray <float> [N_num_peaks, 2]
            (mz, intensity) pair of each peak. First column is m/z values in Da, second column is intensity (intensity is not used to pick subformula assignment)
        ion_type : str
            adduct type provided as a string. Provided in format [<multiplicity>M{+|-}<adduct_formula_1>{+|-}...]<charge_num>{+|-}
        mass_diff_thresh: float, default=15
            mass difference ppm cutoff, peaks which could not be assigned any peak within this level of similarity are skipped
        
        Returns
        -------
        result_dict : dict
            result of spectra stored into a dict, see (???) for formatting of the dict
        """

        cross_prod, masses = self.get_all_subsets(form)
        spec_masses, spec_intens = spec[:, 0], spec[:, 1]

        adduct_multiplicity, adduct_charge, adduct_form = extract_adduct_info(ion_type)
        form_dict = formula_to_dict(form)

        ion_masses = masses
        ion_masses = ion_masses * (adduct_multiplicity-1)
        ion_masses += np.sum([self.element_to_mass[ele]*adduct_form[ele] for ele in adduct_form])
        ion_masses -= adduct_charge * MistSubformulaPredictor.ELECTRON_MASS

        masses_with_ion = masses + ion_masses
        ion_types = np.array([ion_type] * len(masses_with_ion))

        mass_diffs = np.abs(spec_masses[:, None]*np.abs(adduct_charge) - masses_with_ion[None, :])

        formula_inds = mass_diffs.argmin(-1)
        min_mass_diff = mass_diffs[np.arange(len(mass_diffs)), formula_inds]
        rel_mass_diff = self.clipped_ppm(min_mass_diff, spec_masses*np.abs(adduct_charge))

        # Filter by mass diff threshold (ppm)
        valid_mask = rel_mass_diff < mass_diff_thresh
        spec_masses = spec_masses[valid_mask]
        spec_intens = spec_intens[valid_mask]
        min_mass_diff = min_mass_diff[valid_mask]
        rel_mass_diff = rel_mass_diff[valid_mask]
        formula_inds = formula_inds[valid_mask]


        formulas = np.array([self.vec_to_formula(j) for j in cross_prod[formula_inds]])
        formula_masses = masses_with_ion[formula_inds]
        ion_types = ion_types[formula_inds]

        # Build mask for uniqueness on formula and ionization
        # note that ionization are all the same for one subformula assignment
        # hence we only need to consider the uniqueness of the formula
        formula_idx_dict = {}
        uniq_mask = []
        for idx, formula in enumerate(formulas):
            uniq_mask.append(formula not in formula_idx_dict)
            gather_ind = formula_idx_dict.get(formula, None)
            if gather_ind is None:
                continue
            spec_intens[gather_ind] += spec_intens[idx]
            formula_idx_dict[formula] = idx

        spec_masses = spec_masses[uniq_mask]
        spec_intens = spec_intens[uniq_mask]
        min_mass_diff = min_mass_diff[uniq_mask]
        rel_mass_diff = rel_mass_diff[uniq_mask]
        formula_masses = formula_masses[uniq_mask]
        formulas = formulas[uniq_mask]
        ion_types = ion_types[uniq_mask]

        # To calculate explained intensity, preserve the original normalized
        # intensity
        if spec_intens.size == 0:
            output_tbl = None
        else:
            output_tbl = {
                "mz": list(spec_masses),
                "ms2_inten": list(spec_intens),
                "mono_mass": list(formula_masses),
                "abs_mass_diff": list(min_mass_diff),
                "mass_diff": list(rel_mass_diff),
                "formula": list(formulas),
                "ions": list(ion_types),
            }
        output_dict = {
            "cand_form": form,
            "cand_ion": ion_type,
            "output_tbl": output_tbl,
        }
        return output_dict

