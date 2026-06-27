import re

def formula_str_to_dict(formula_str: str) -> dict[str, int]:
    """Parse a molecular formula string into an element-count mapping.

    Parameters
    ----------
    formula_str : str
        Molecular formula string, e.g. ``'C6H12O6'``.

    Returns
    -------
    formula_dict : dict of {str, int}
        Mapping from element symbol to atom count.
    """
    formula_dict = {}

    for (ele, num) in re.findall("([A-Z][a-z]*)([0-9]*)", formula_str):
        # Convert num to int
        num = 1 if num == "" else int(num)
        formula_dict[ele] = num

    return formula_dict

def formula_dict_to_str(formula_dict: dict[str, int]) -> str:
    """Serialize an element-count mapping to a Hill-ordered formula string.

    Hill ordering places carbon first, hydrogen second, then all remaining
    elements in alphabetical order. Elements with a count of zero are omitted,
    and elements with a count of one are written without a numeric suffix.

    Parameters
    ----------
    formula_dict : dict of {str, int}
        Mapping from element symbol to atom count.

    Returns
    -------
    formula_str : str
        Hill-ordered molecular formula string, e.g. ``'C6H12O6'``.
    """
    ele_order = []
    if 'C' in formula_dict:
        ele_order.append('C')
    if 'H' in formula_dict:
        ele_order.append('H')

    ele_order += sorted([ele for ele in formula_dict if ele not in ['C', 'H']])

    formula_str = ""
    for ele in ele_order:
        count = formula_dict[ele]
        if count == 0:
            continue
        elif count == 1:
            count = ""
        else:
            count = str(count)

        formula_str += f'{ele}{count}'

    return formula_str


