import pandas as pd
import glob
import os

lowest_loss = 99999
lowest_epoch = None
best_path = None
num_finished = 0

for file_path in glob.glob('results/dreams_gcn_hparams/gcn_*'):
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
