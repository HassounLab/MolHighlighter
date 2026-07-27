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

from src.data.feature import SpectraFeature, PeakFormulaMZFeature, PeakFormulaIntensityFeature, PeakFormulaFeature
from src.data.feature import MoleculeFeature, DGLNodeFeature, DGLEdgeFeature
from src.data.feature import FeatureGroup, RepresentationFeature

from src.data.dataset import MCSDataset
from src.data.data_module import MCSDatasetModule
from src.data.collate import CollateMCS

from src.utils.model_loader import ModelLoader

from src.utils.loss import NodeLevelBCELoss
from src.utils.loss import RCSMSELoss
from src.utils.loss import MultiClassK
from src.utils.loss import IOUArgmaxK
from src.utils.loss import ExpectedIOUAtK
from src.utils.loss import AccuracyArgmaxK
from src.utils.loss import PerfectRank
from src.utils.loss import EarthMoverK
from src.utils.loss import NodeAP

from src.trainer import Trainer

from src.utils.aux import log
from src.utils.aux import error_logger

def main(params, args=None):
    result_path = str(os.path.join('results', params['run_name']))

    if args is not None and args.overwrite:
        if os.path.isdir(result_path):
            shutil.rmtree(result_path)

    os.mkdir(result_path)
    with open(os.path.join(result_path, 'params.yaml'), 'w') as f:
        yaml.dump(params,f)

    f_err = open(os.path.join(result_path, "err.txt"), 'w')
    old_stderr = sys.stderr
    #sys.stderr = error_logger(f_err, old_stderr)
    f_log = open(os.path.join(result_path, "console.txt"), 'w')

    log(f_log, f'running: {params["run_name"]}')

    log(f_log, 'logging files created')   

    random.seed(params['seed'])
    np.random.seed(params['seed'])
    torch.manual_seed(params['seed'])
    torch.cuda.manual_seed(params['seed'])
    torch.cuda.manual_seed_all(params['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    norm_config = yaml.safe_load(open(params['flare_norm_config_path'], 'r'))

    

    mcs_data_module = MCSDatasetModule(f_log, batch_size=params['batch_size'], num_workers=params['num_workers'],
                                       mcs_pairs_path=params['mcs_pairs_path'], spec_pairs_path=params['spec_pairs_path'], split_path=params['split_path'], spec_df_path=params['spec_tsv_path'], subformula_path=params['subformula_path'], norm_config=norm_config) # dataset_name=params['dataset_name'])


    mcs_data_module.calc_normalization_stats()

    if params['spec_model_type'] == 'freeze_dreams':
        spec_features = SpectraFeature(name='spectra', mz_features=None, intensity_features=None, formula_features=None, use_subformula_peaks=False, norm_stats=mcs_data_module.norm_stats)
        node_features = DGLNodeFeature(name='dgl_nodes', element_list=tuple(norm_config['elements']))
        edge_features = DGLEdgeFeature(name='dgl_edges')
        mol_features = MoleculeFeature('mol_feats', node_features, edge_features, graph_features=None)
        all_spec_features = spec_features
        flare_spec_features = spec_features 

    else:
        intens_features = PeakFormulaIntensityFeature(name='intensity')
        formula_features = PeakFormulaFeature(name='peak_formulas', element_list=tuple(norm_config['elements']), element_norm_dict=mcs_data_module.norm_stats['formula'])
        spec_features = SpectraFeature(name='spectra', mz_features=None, intensity_features=intens_features, formula_features=formula_features, use_subformula_peaks=True, norm_stats=mcs_data_module.norm_stats)

        node_features = DGLNodeFeature(name='dgl_nodes', element_list=tuple(norm_config['elements']))
        edge_features = DGLEdgeFeature(name='dgl_edges')
        mol_features = MoleculeFeature('mol_feats', node_features, edge_features, graph_features=None)

        flare_formula_features = PeakFormulaFeature(name='peak_flare_formulas', element_list=tuple(norm_config['elements']), element_norm_dict=mcs_data_module.norm_stats['flare_formula'])
        all_spec_features = SpectraFeature(name='spectra', mz_features=None, intensity_features=intens_features, formula_features=FeatureGroup('both_formulas', [formula_features, flare_formula_features]), use_subformula_peaks=True, norm_stats=mcs_data_module.norm_stats)

        flare_spec_features = SpectraFeature(name='spectra', mz_features=None, intensity_features=intens_features, formula_features=flare_formula_features, use_subformula_peaks=True, norm_stats=mcs_data_module.norm_stats)

    mcs_data_module.create_datasets(all_spec_features, mol_features, build_train=True, build_valid=True)
      
    train_loader = mcs_data_module.get_train_loader(params['num_samples_train'])
    valid_loader = mcs_data_module.get_valid_loader(params['num_samples_valid'])


    log(f_log, 'Finished dataset construction')

    model_loader = ModelLoader(params, spec_features, mol_features, norm_stats=mcs_data_module.norm_stats, flare_spectra_feature = flare_spec_features, flare_molecule_feature=mol_features)
    model = model_loader.get_model(params['model_type'], params['spec_model_type'], params['mol_model_type'])

    log(f_log, 'finished model construction')

    loss_dict = {
        #'bce_loss': NodeLevelBCELoss(loss_weight=params['weight_bce']),
        #'rcs_loss': RCSMSELoss(loss_weight=1.0, device=params['device']),
        #'perfect_rank': PerfectRank(),
        #'node_ap': NodeAP()
    }

    if params['pred_k_atoms']:
        loss_dict['ce_loss'] = MultiClassK(loss_weight=params['weight_ce_k'])
        #loss_dict['earth_mover_loss'] = EarthMoverK(loss_weight=params['weight_ce_k'])
        #loss_dict['IOU_argmax_k'] = IOUArgmaxK()
        #loss_dict['expected_IOU_K'] = ExpectedIOUAtK()
        loss_dict['acc_argmax_k'] = AccuracyArgmaxK()

    trainer = Trainer(model, model_loader.model_dict, loss_dict, lr=params['lr'], lr_flare=params['lr_flare'], l2=params['l2'], max_epochs=params['max_epochs'], patience=params['patience'], result_path=result_path, log_f=f_log, stderr=old_stderr, device=params['device']) #, best_metric='IOU_argmax_k')
    trainer.setup_data(train_loader=train_loader, valid_loader=valid_loader)
    trainer.load_model(params['checkpoint_path'])
    
    log(f_log, 'begining training')
    trainer.fit()

    f_err.close()
    f_log.close()
    

if __name__ == "__main__":


    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    parser.add_argument('--yaml_path', default='config.yaml')
    parser.add_argument("-o", "--overwrite", action="store_true", help="Overwrite existing result folder if already present")
        
    args = parser.parse_args()

    params = None
    if args.yaml_path != 'none':
        params = yaml.safe_load(open(args.yaml_path, 'r'))

    main(params, args)

