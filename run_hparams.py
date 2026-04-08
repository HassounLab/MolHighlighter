import os
import sys
import glob

for file_path in glob.glob(f'{sys.argv[1]}/*'):
    os.system(f'python train.py --yaml_path {file_path}')
