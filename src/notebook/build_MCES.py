import pandas as pd
import numpy as np
import json

from myopic_mces.myopic_mces import MCES
import pulp
import multiprocessing as mp

import tqdm
import time

from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey

import pickle


def worker(input_queue, output_queue):
    solvers = pulp.listSolvers(onlyAvailable=True)
    if 'PULP_CBC_CMD' not in solvers:
        raise Exception('NOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOo')

    solver = solvers[solvers.index('PULP_CBC_CMD')]

    while True:
        item = input_queue.get()
        if item is None:
            break
        
        smile1, smile2  = item

        start_time = time.time()

        try:
            _, dist, time_taken, approx_type = MCES(s1=smile1, s2=smile2, ind=0, threshold=10, always_stronger_bound=True, solver=solver, solver_options={})
        except:
            dist, time_taken, approx_type = -1, time.time()-start_time, 402

        if approx_type == 1:
            approx_type = 'exact_dist'
        elif approx_type == 2:
            approx_type = 'lower_bound_dynamic'
        elif approx_type == 4:
            approx_type = 'lower_bound_second'
        elif approx_type == 402:
            approx_type = 'exception error'
        else:
            approx_type = 'unknown'

        
        output_queue.put((smile1, smile2, dist, approx_type, time_taken))
    

def run_mces_batch(mces_pairs, path_mces_dict, num_workers=10):

    input_queue = mp.Queue()
    output_queue = mp.Queue()
    
    for smile1, smile2 in tqdm.tqdm(mces_pairs):
        input_queue.put((smile1, smile2))

    for i in range(num_workers):
        input_queue.put(None)

    result_dict = {}

    workers = []
    for i in range(num_workers):
        p = mp.Process(target=worker, args=(input_queue, output_queue))
        p.start()
        workers.append(p)

    with tqdm.tqdm(total=len(mces_pairs)) as pbar:
        prog = 0
        while prog < len(mces_pairs):
            smile1, smile2, dist, approx_type, time_taken = output_queue.get()

            result_dict[(smile1, smile2)] = [dist, approx_type, time_taken]

            prog += 1
            pbar.update(1)

    for p in workers:
        p.join()

    with open(path_mces_dict, 'wb') as f:
        pickle.dump(result_dict, f)
        


    
