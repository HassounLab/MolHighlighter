import pandas as pd
import numpy as np
from src.utils.formula import formula_str_to_dict

df = pd.read_csv('/data2/fzhang06/FLARE/data/ms2deepscore/train_ms2deepscore.tsv', sep='\t')
df = df[df.fold == 'train']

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
