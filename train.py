import yaml
import torch
import sys
import os
import numpy as np
import tqdm
import torch
import random
import shutil

import pandas as pd
import pickle

import argparse

from torch.utils.data import DataLoader

from src.data.dataset import MCSDataset
from src.data.collate import CollateMCS

from src.model.mcs_pipeline import MCSModel
from src.model.mol_encoder import GCNModel
from src.model.spec_encoder import DreaMSEmbeddings
from src.model.mcs_predictor import NodeMLPPredictor

from src.trainer import Trainer

from src.utils.aux import log
from src.utils.aux import error_logger

if __name__ == "__main__":


    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    parser.add_argument('--yaml_path', default='config.yaml')
    parser.add_argument("-o", "--overwrite", action="store_true", help="Overwrite existing result folder if already present")
        
    args = parser.parse_args()

    params = None
    if args.yaml_path != 'none':
        params = yaml.safe_load(open(args.yaml_path, 'r'))

    result_path = str(os.path.join('results', params['run_name']))

    if args.overwrite:
        if os.path.isdir(result_path):
            shutil.rmtree(result_path)

    os.mkdir(result_path)
    with open(os.path.join(result_path, 'params.yaml'), 'w') as f:
        yaml.dump(params,f)

    f_err = open(os.path.join(result_path, "err.txt"), 'w')
    old_stderr = sys.stderr
    sys.stderr = error_logger(f_err, old_stderr)
    f_log = open(os.path.join(result_path, "console.txt"), 'w')

    log(f_log, 'logging files created')   

    random.seed(params['seed'])
    np.random.seed(params['seed'])
    torch.manual_seed(params['seed'])
    torch.cuda.manual_seed_all(params['seed'])

    
    df = pd.read_csv(params['spec_tsv_path'], sep='\t')
    with open(params['mcs_pairs_path'], 'rb') as f:
        mcs_pairs = pickle.load(f)

    with open(params['spec_pairs_path'], 'rb') as f:
        smile_pair_spec_list = pickle.load(f)

    with open(params['split_path'], 'rb') as f:
        splits = pickle.load(f)

    
    train_smiles = set(splits['train'])
    valid_smiles = set(splits['valid'])

    train_split_mcs = {(smile1, smile2):mcs_pairs[(smile1, smile2)]  for smile1, smile2 in mcs_pairs if smile2 in train_smiles }
    valid_split_mcs = {(smile1, smile2):mcs_pairs[(smile1, smile2)]  for smile1, smile2 in mcs_pairs if smile2 in valid_smiles }

    train_data = MCSDataset(df, train_split_mcs, smile_pair_spec_list, pair_both_directions=True)
    valid_data = MCSDataset(df, valid_split_mcs, smile_pair_spec_list, pair_both_directions=False)

    collate_fn = CollateMCS(params['device'])

    train_loader = DataLoader(train_data, batch_size=params['batch_size'], shuffle=True, num_workers=params['num_workers'], drop_last=False, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_data, batch_size=params['batch_size'], shuffle=False, num_workers=params['num_workers'], drop_last=False, collate_fn=collate_fn)


    log(f_log, 'Finished dataset construction')
    log(f_log, f'train data size: {len(train_data)}')
    log(f_log, f'valid data size: {len(valid_data)}')


    spec_enc = DreaMSEmbeddings(params['dreams_emb_path'], params['device'])
    mol_enc = GCNModel(node_dim=78, gnn_channels=params['gnn_channels'], dropout=params['dropout'], graph_dim=1024, graph_proj_dim=params['graph_proj_dim'])
    mlp_pred = NodeMLPPredictor(node_emb_dim=params['gnn_channels'][-1], hidden_dims=params['mlp_dims'], dropout=params['dropout'])

    model = MCSModel(spec_enc, mol_enc, mlp_pred)

    log(f_log, 'finished model construction')


    trainer = Trainer(model, lr=params['lr'], l2=params['l2'], max_epochs=params['max_epochs'], patience=params['patience'], result_path=result_path, log_f=f_log, stderr=old_stderr, device=params['device'])
    trainer.setup_data(train_loader=train_loader, valid_loader=valid_loader)
    
    log(f_log, 'begining training')
    trainer.fit()

    f_err.close()
    f_log.close()
