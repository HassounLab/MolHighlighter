import pandas as pd
import glob
import os

"""
lowest_loss = 99999
lowest_epoch = None
best_path = None
num_finished = 0

for file_path in glob.glob('results/shuffle_pairs_gcn_dreams_formula_*'):
    log_path = os.path.join(file_path, 'logs.csv')
    if not os.path.isfile(log_path):
        continue
    df = pd.read_csv(log_path)
    loss = df.valid_loss.min()

    if loss < lowest_loss:
        lowest_loss = loss
        best_path = file_path
        lowest_epoch = df.valid_loss.argmin()

    num_finished += 1

print('epoch:', lowest_epoch)
print('loss:', lowest_loss)
print('path', best_path)
print('total hparams finished:', num_finished)

"""

"""
invalid_path = []

total = 0
for file_path in glob.glob('results/shuffle_pairs_formula_transformer_*'):
#for file_path in glob.glob('results/shuffle_pairs_gcn_dreams_formula_*'):
    if '_test' == file_path[-len('_test'):]:
        continue
    curr_file = os.path.join(file_path, 'logs.csv')
    if os.path.isfile(curr_file):
        df = pd.read_csv(curr_file)

        best_i = df.valid_loss.argmin()
        last_i = len(df)

        if last_i - best_i <= 10:
            invalid_path.append(file_path)
            #print(last_i)
    else:
        invalid_path.append(file_path)
    total += 1

print(len(invalid_path), total)

for file_path in invalid_path:
    print(file_path)
    os.system(f'rm -R {file_path}')
"""

lowest_loss = 99999
lowest_epoch = None
best_path = None
num_finished = 0

#for file_path in glob.glob('results/dreams_gcn_hparams/gcn_*'):
#for file_path in glob.glob('results/fixed_*'):
#for file_path in glob.glob('results/hparam_transformer_shuffle_no_inchi_self_loop/shuffle_pairs_formula_transformer_*'):
#for file_path in glob.glob('results/hparam_transformer_shuffle_unique_inchi/shuffle_pairs_formula_transformer_*'):
#for file_path in glob.glob('results/shuffle_pairs_formula_transformer_*'):
#for file_path in glob.glob('results/ms2deepscore_formula_transformer_*'):
#for file_path in glob.glob('results/ms2deepscore_formula_transformer_hparams/*'):
#for file_path in glob.glob('results/ms2deepscore_dreams_hparams/ms2deepscore_dreams_dropout=*'):
#for file_path in glob.glob('results/random_shuffle_formula_transformer_*'):
#for file_path in glob.glob('results/ms2deepscore_dreams_dropout=*'):
#for file_path in glob.glob('results/ms2deepscore_transformer_freeze_dropout=*'):
for file_path in glob.glob('ori_results/ms2deepscore_transformer_finetune_dropout=*'):
    if '_test' in file_path:
        continue
    log_path = os.path.join(file_path, 'logs.csv')
    if not os.path.isfile(log_path):
        continue
    df = pd.read_csv(log_path)
    loss = df.valid_loss.min()

    if loss < lowest_loss:
        lowest_loss = loss
        best_path = file_path
        lowest_epoch = df.valid_loss.argmin()

    print(file_path, loss)
    num_finished += 1

print('epoch:', lowest_epoch)
print('loss:', lowest_loss)
print('path', best_path)
print('total hparams finished:', num_finished)
