import yaml
import copy
import numpy as np

import re

import glob

with open('config.yaml') as f:
    ori_params = yaml.load(f, Loader=yaml.FullLoader)

config_array = {
    
    'dropout': [0.05, 0.15, 0.3],
    'gnn_channels': [
        [64, 64],
        [64, 64, 64],
        [128, 128],
        [128, 128, 128],
        [256, 256],
        [256, 256, 256],
    ],
    'mlp_dims': [ 
        [32, 32],
        [32, 32, 32],
        [64, 64],
        [64, 64, 64],
        [128, 128],
        [128, 128, 128],
        [256, 256],
        [256, 256, 256],
    ],
    'lr': [1.0e-3, 1.0e-4, 1.0e-5]
}

num_tests = 24


# next we will simulate a grid search, but randomly sample a subset of the grid search to actually attempt

keys = [key for key in config_array]
total_possible = np.prod([len(config_array[key]) for key in keys])

print('max available:', total_possible)


sample_idx = np.random.choice(total_possible, num_tests, replace=False)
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
gpus = ['cuda:0', 'cuda:0', 'cuda:1', 'cuda:1']
prefix = "gcn_dreams"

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

        curr_param = copy.deepcopy(ori_params)
        curr_param['run_name'] = param_name
        curr_param['device'] = curr_gpu
        
        for key in curr_config:
            curr_param[key] = curr_config[key]
    
        with open('%s/%d_%s.yaml'%(curr_folder_name, j, param_name), 'w') as f:
            yaml.dump(curr_param, f)
