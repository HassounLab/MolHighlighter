import yaml
import copy
import numpy as np

import re

import glob

with open('ms2deepscore_config.yaml') as f:
    ori_params = yaml.load(f, Loader=yaml.FullLoader)

config_array = {
    'dropout': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    'gnn_channels': [[dim]*n_layer for n_layer in [1,2,3,4,5] for dim in [32, 64, 128, 256, 512, 1024]],
    #'graph_proj_dim': [16, 32, 64, 128, 256, 512, 1024],
    'graph_proj_node_dim': [16, 32, 64, 128, 256, 512, 1024],
    'lr': [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6],
    'lr_flare': [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6],
    'mlp_dims': [[dim]*n_layer for n_layer in [1,2,3,4,5] for dim in [32, 64, 128, 256, 512, 1024]],
    'l2': [1.0e-3, 1.0e-4, 1.0e-5, 0.0],
    'spec_form_dims': [[dim]*n_layer for n_layer in [1,2,3,4,5] for dim in [32, 64, 128, 256, 512, 1024]],
    'spec_transformer_nlayers': [1,2,3],
    'spec_dmodel': [32, 64, 128, 256, 512, 1024],
    'spec_nhead': [1, 2, 4, 8],
    'spec_transformer_ff': [64, 128, 256, 512, 1024, 2048]
}

num_tests = 24


# next we will simulate a grid search, but randomly sample a subset of the grid search to actually attempt

keys = [key for key in config_array]
total_possible = np.prod([len(config_array[key]) for key in keys])

print('max available:', total_possible)

np.random.seed(0)
#sample_idx = np.random.choice(total_possible, num_tests, replace=False)
sample_idx = np.random.choice(total_possible, num_tests, replace=True)
sample_idx = np.unique(sample_idx)
print(len(sample_idx))
all_configs = []


for curr_idx in sample_idx:
    curr_config = {}
    j = curr_idx
    for key in keys:
        i = j%len(config_array[key])
        j = j//len(config_array[key])
        curr_config[key] = config_array[key][i]

    print(curr_config)

    all_configs.append(curr_config)

config_folders = ['config0', 'config1', 'config2', 'config3']
gpus = ['cuda:1', 'cuda:2', 'cuda:3', 'cuda:4']
prefix = "ms2deepscore_transformer_finetune"

assert len(config_folders) == len(gpus)

num_folders = len(config_folders)
splits = np.array_split(all_configs, num_folders)

for i in range(num_folders):
    curr_folder_name = config_folders[i]
    curr_gpu = gpus[i]

    for j, curr_config in enumerate(splits[i]):
        param_name = prefix
        for key in curr_config:
            if key == 'checkpoint_pth':
                continue
            value = curr_config[key]
            if type(value) == list:
                value = "_".join([str(e) for e in value])
                param_name += "_%s=%s"%(key, value)
                
            else:
                param_name += "_%s=%s"%(key, str(value))

        #param_name = '"%s"'%param_name

        if len(param_name) > 200:
            param_name = param_name[:200]+"..."

        curr_param = copy.deepcopy(ori_params)
        curr_param['run_name'] = param_name
        curr_param['device'] = curr_gpu
        
        for key in curr_config:
            curr_param[key] = curr_config[key]
    
        with open('%s/%d_%s.yaml'%(curr_folder_name, j, param_name), 'w') as f:
            yaml.dump(curr_param, f)
