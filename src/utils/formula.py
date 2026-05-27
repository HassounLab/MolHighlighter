import re

def formula_str_to_dict(formula_str):
    formula_dict = {}

    for (ele, num) in re.findall("([A-Z][a-z]*)([0-9]*)", formula_str):
        # Convert num to int
        num = 1 if num == "" else int(num)
        formula_dict[ele] = num

    return formula_dict

def formula_dict_to_str(formula_dict):

    # maintian Hill Ordering of elements in formula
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

        
