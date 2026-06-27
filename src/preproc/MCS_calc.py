import multiprocessing as mp
import os
import time
from rdkit import Chem
from rdkit.Chem import rdFMCS
import tqdm
import queue
import pickle
import numpy as np

class MCSBatchRun:
    """
    Parameters
    ----------

    path_save_results : str
        path to a pickle file that saves MCS results into
    disk_write_period : int
        periodic length of time to update the file on disk with all contents currently run, will always update upon completion of all runs, regardless of period
    """

    def __init__(self, path_save_results, disk_write_period=30):
        self.path_save_results = path_save_results
        self.disk_write_period = disk_write_period

        self.manager = mp.Manager()

    def run_MCS_pair(self, smile1, smile2, timeout):
        """ 
        Calculates the MCS of 2 given molecular smiles, returns None when timeout hit

        Parameters
        ----------
        smile1 : str
            smile string of first molecule to calculate MCS on
        smile2 : str
            smile string of second molecule to calculate MCS on

        Returns
        -------
        mcs_smarts : str or None
            smarts string of the MCS, when timeout hit returns None
        time_took : float
            length of time it took to run the MCS
        """
        m1 = Chem.MolFromSmiles(smile1)
        m2 = Chem.MolFromSmiles(smile2)

        Chem.SanitizeMol(m1)
        Chem.SanitizeMol(m2)

        start_time = time.time()
        mcs_result = rdFMCS.FindMCS([m1, m2],
                               atomCompare=rdFMCS.AtomCompare.CompareElements,
                               bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                               matchValences=True,
                               ringMatchesRingOnly=True,
                               completeRingsOnly=True,
                               timeout=timeout)
        end_time = time.time()
        time_took = end_time-start_time
        if mcs_result.canceled:
            return None, time_took
        else:
            mcs_smarts = mcs_result.smartsString
            return mcs_smarts, time_took

    def mcs_worker(self, timeout):
        """Runs the MCS command in the worker transmitting results back through manager"""
        while True:
            try:
                smile1, smile2 = self.task_queue.get(timeout=0.01)
            except queue.Empty:
                break

            mcs_smarts, time_took = self.run_MCS_pair(smile1, smile2, timeout)
            self.result_queue.put((smile1, smile2, mcs_smarts, time_took))

    def run(self, mcs_pairs=None, timeout=1, num_workers=5):
        """
        Runs the MCS on each pair writing them into the file. The file stores results as a dictionary key'd by a tuple of smiles pairs to a value of (MCS smarts string, time_taken), where MCS smarts string is None if timeout is hit before finishing processing that pair. Upon completion of pair of a single thread will immediately run next thread, without waiting for other threads. Periodically writes all current data into disk

        Parameters
        ----------
        mcs_pairs : list <tuple <str> [2] > [N_num_pairs] or None
            When given as a list of tuple pairs of smiles strings, it calculates the MCS of each pair writing them into the file. Default: None, will instead read smiles pairs in `path_save_results` and process any smiles pairs that did not complete successfully and update them.
        timeout : int
            time in seconds to attempt an MCS run before it fails. When failed it writes into the file a value of None
        num_workeres : int
            number of parallel workers to use, each worker will use only 1 thread


        Exceptions
        ----------
        path_save_not_already_created : Execption
            when mcs_pairs is not specified, it uses pairs already in path_save_results, but if path_save_results is a path to a file that does not yet exist and no mcs_pairs are given it throws an exception since no their are no pairs provided
        """
        self.task_queue = self.manager.Queue()
        self.result_queue = self.manager.Queue()

        if mcs_pairs is None and not os.path.isfile(self.path_save_results):
            raise Exception()
        elif mcs_pairs is None:
            with open(self.path_save_results, 'rb') as f:
                curr_run_dict = pickle.load(f)
        else:
            curr_run_dict = { (smile1, smile2): (None, 0) for smile1, smile2 in mcs_pairs }
            print(len(mcs_pairs))
            print(len(curr_run_dict))


        num_tasks = 0
        for smile1, smile2 in curr_run_dict:
            old_time = curr_run_dict[(smile1, smile2)][1]
            old_time_matches_timeout = np.isclose(old_time, timeout) or old_time > timeout
            if curr_run_dict[(smile1, smile2)][0] is None and not old_time_matches_timeout:
                self.task_queue.put((smile1, smile2))
                num_tasks += 1

        workers = []
        for worker_i in range(num_workers):
            p = mp.Process(target=self.mcs_worker, args=(timeout,) )
            p.start()
            workers.append(p)

        last_write_time = time.time()
        tasks_done = 0
        with tqdm.tqdm(total=num_tasks) as pbar:
            while tasks_done < num_tasks:
                try:
                    smile1, smile2, smarts_mcs, time_took = self.result_queue.get(timeout=0.01)
                    old_time_took = curr_run_dict[(smile1, smile2)][1]
                    if old_time_took > time_took and smarts_mcs is None:
                        curr_run_dict[(smile1, smile2)] = (smarts_mcs, old_time_took)                    
                    else:
                        curr_run_dict[(smile1, smile2)] = (smarts_mcs, time_took)                    
                    tasks_done += 1
                    pbar.update(1)

                    if time.time() - last_write_time >= self.disk_write_period:
                        with open(self.path_save_results, 'wb') as f:
                            pickle.dump(curr_run_dict, f)

                        last_write_time = time.time()

                except queue.Empty:
                    continue

        for p in workers:
            p.join()

        with open(self.path_save_results, 'wb') as f:
            pickle.dump(curr_run_dict, f)
