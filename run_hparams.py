import os
import sys
import glob
import yaml

from train import main

for file_path in glob.glob(f'{sys.argv[1]}/*'):
    #os.system(f'python train.py --yaml_path {file_path}')
    params = yaml.safe_load(open(file_path, 'r'))
    try:
        main(params)
    except Exception as e:
        print(e)
