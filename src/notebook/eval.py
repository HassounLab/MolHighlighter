import pickle
from sklearn.metrics import average_precision_score as APS
import numpy as np
import tqdm

from sklearn.metrics import log_loss

from rdkit import Chem

import multiprocessing as mp

class Evaluation:

    def __init__(self, path_mcs_pairs, path_mol_pair_spec_list):
        self.path_mcs_pairs = path_mcs_pairs
        self.path_mol_pair_spec_list = path_mol_pair_spec_list

    def get_mcs_idx(self, smile, smarts):
        mol = Chem.MolFromSmiles(smile)
        smarts = Chem.MolFromSmarts(smarts)
        
        idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        if len(idx_list) > 0:
            return idx_list

        Chem.Kekulize(mol, clearAromaticFlags=True)
        Chem.Kekulize(smarts, clearAromaticFlags=True)
        idx_list = [list(e) for e in mol.GetSubstructMatches(smarts)]
        return idx_list

    def run_eval_multiprocess(self, num_workers, eval_fn, path_pred=None, pred_dict=None, pred_pos=True, init_fn=None, pair_init_fn=None, skip_all_true=True, **kwargs):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)

        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2


        extra_param = kwargs

        if init_fn is not None:
            extra_param = extra_param |  init_fn(mcs_pairs, mol_pair_spec_list, pred_dict, **kwargs)
        else:
            extra_param = {}

        input_queue = mp.Queue()
        output_queue = mp.Queue()
        
        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            smile2 = spec_to_smile[spec2]
            curr_pred = pred_dict[(smile1, spec1, spec2)]
            
            input_queue.put((smile1, smile2, spec1, spec2, curr_pred))

        for i in range(num_workers):
            input_queue.put(None)

        result_dict = {}

        workers = []
        for i in range(num_workers):
            p = mp.Process(target=self.worker_eval, args=(input_queue, output_queue, mcs_pairs, eval_fn, pred_pos, pair_init_fn, skip_all_true, extra_param))
            p.start()
            workers.append(p)

        with tqdm.tqdm(total=len(pred_dict)) as pbar:
            prog = 0
            while prog < len(pred_dict):
                smile1, spec1, spec2, curr_score_list = output_queue.get()
                if curr_score_list is not None and len(curr_score_list) > 0:
                    result_dict[(smile1, spec1, spec2)] = curr_score_list

                prog += 1
                pbar.update(1)

        for p in workers:
            p.join()

        # fix order

        new_result_dict = {}
        for smile1, spec1, spec2 in pred_dict:
            if (smile1, spec1, spec2) in result_dict:
                new_result_dict[(smile1, spec1, spec2)] = result_dict[(smile1, spec1, spec2)]

        return new_result_dict
        

    def worker_eval(self, input_queue, output_queue, mcs_pairs, eval_fn, pred_pos=True, pair_init_fn=None, skip_all_true=True, extra_param=None):
        """
        pair_init_fn: function to run prior to looping through alignments, results will be paseed to eval_fn
        """
        while True:
            item = input_queue.get()
            if item is None:
                break

            smile1, smile2, spec1, spec2, curr_pred = item

            mol = Chem.MolFromSmiles(smile1)
            #smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                output_queue.put((smile1, spec1, spec2, None))
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)

            if extra_param is None:
                extra_param = {}

            if pair_init_fn is not None:
                extra_param = extra_param | pair_init_fn(smile1, smile2, spec1, spec2, idx_list, curr_pred, **extra_param)

            curr_score_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if skip_all_true and np.all(gt_vec):
                    continue

                if pred_pos:
                    curr_score = eval_fn(gt_vec, curr_pred, mol, **extra_param)
                    #curr_bce = log_loss(gt_vec, curr_pred)
                else:
                    curr_score = eval_fn(~gt_vec, 1-curr_pred, mol, **extra_param)
                    #curr_bce = log_loss(~gt_vec, 1-curr_pred)

                curr_score_list.append(curr_score)

            output_queue.put((smile1, spec1, spec2, curr_score_list))

    def _bce_eval(self, gt, pred, ref_mol): 
        return log_loss(gt, pred)

    def get_bce2(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True):
        result_dict = self.run_eval_multiprocess(num_workers, self._bce_eval, path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos)
        id_list = []
        bce_list = []

        for smile1, spec1, spec2 in result_dict:
            id_list.append((smile1, spec1, spec2))
            curr_result = result_dict[(smile1, spec1, spec2)]
            bce_list.append(np.min(curr_result))

        return bce_list, id_list

    def get_bce(self, path_pred=None, pred_dict=None, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)

        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        bce_list = []
        ids = []

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_bce_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if pred_pos:
                    curr_bce = log_loss(gt_vec, curr_pred)
                else:
                    curr_bce = log_loss(~gt_vec, 1-curr_pred)
                curr_bce_list.append(curr_bce)

            if len(curr_bce_list) == 0:
                continue

            bce_list.append(np.mean(curr_bce_list))
            ids.append((smile1, spec1, spec2))

        return bce_list, ids

    def _ap_atomic_eval(self, gt, pred, ref_mol): 
        return APS(gt, pred)

    def get_ap_atomic2(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True):
        result_dict = self.run_eval_multiprocess(num_workers, self._ap_atomic_eval, path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos)
        id_list = []
        bce_list = []

        for smile1, spec1, spec2 in result_dict:
            id_list.append((smile1, spec1, spec2))
            curr_result = result_dict[(smile1, spec1, spec2)]
            bce_list.append(np.max(curr_result))

        return bce_list, id_list

    def get_ap_atomic(self, path_pred=None, pred_dict=None, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)

        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        ap_list = []
        ids = []

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
        
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_ap_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if pred_pos:
                    curr_ap = APS(gt_vec, curr_pred)
                else:
                    curr_ap = APS(~gt_vec, 1-curr_pred)
                curr_ap_list.append(curr_ap)

            if len(curr_ap_list) == 0:
                    continue

            ap_list.append(np.mean(curr_ap_list))
            ids.append((smile1, spec1, spec2))

        return ap_list, ids

    def _precision_atomic_eval(self, gt, pred, ref_mol): 
        num_gt_atom = np.sum(gt)

        top_pred_idx = np.argsort(pred)[::-1][:num_gt_atom]
        gt_idx = list(np.where(gt)[0])
        
            
        curr_prec = len(set(gt_idx) & set(top_pred_idx))/len(gt_idx)
        return curr_prec

    def get_precision_atomic2(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True):
        result_dict = self.run_eval_multiprocess(num_workers, self._precision_atomic_eval, path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos)
        id_list = []
        bce_list = []

        for smile1, spec1, spec2 in result_dict:
            id_list.append((smile1, spec1, spec2))
            curr_result = result_dict[(smile1, spec1, spec2)]
            bce_list.append(np.max(curr_result))

        return bce_list, id_list
        

    def get_precision_atomic(self, path_pred=None, pred_dict=None, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        prec_list = []
        ids = []

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_prec_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if pred_pos:
                    top_pred_idx = np.argsort(curr_pred)[::-1][:len(curr_idx)]
                else:
                    curr_idx = [i for i in range(len(gt_vec)) if i not in curr_idx]
                    top_pred_idx = np.argsort(curr_pred)[:len(curr_idx)]
            
                curr_prec = len(set(curr_idx) & set(top_pred_idx))/len(curr_idx)
                curr_prec_list.append(curr_prec)


            if len(curr_prec_list) == 0:
                    continue

            prec_list.append(np.mean(curr_prec_list))
            ids.append((smile1, spec1, spec2))

        return prec_list, ids

    def _percent_perfect_eval(self, gt, pred, ref_mol): 
        return float( np.all(np.min(pred[gt]) > np.max(pred[~gt]) ) )

    def percent_perfect_rank2(self, num_workers, path_pred=None, pred_dict=None):
        result_dict = self.run_eval_multiprocess(num_workers, self._percent_perfect_eval, path_pred=path_pred, pred_dict=pred_dict, pred_pos=True)
        id_list = []
        bce_list = []

        for smile1, spec1, spec2 in result_dict:
            id_list.append((smile1, spec1, spec2))
            curr_result = result_dict[(smile1, spec1, spec2)]
            bce_list.append(np.max(curr_result))

        return bce_list, id_list

    def percent_perfect_rank(self, path_pred=None, pred_dict=None, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)

        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        acc = []

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)

            smile2 = spec_to_smile[spec2]

            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
            
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)

            curr_pred = pred_dict[(smile1, spec1, spec2)]

            if not pred_pos:
                curr_pred = 1-curr_pred

            curr_acc_align = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue
                
                if not pred_pos:
                    gt_vec = ~gt_vec

                curr_acc = float( np.all(np.min(curr_pred[gt_vec]) > np.max(curr_pred[~gt_vec]) ) ) 
                curr_acc_align.append(curr_acc)

            if len(curr_acc_align) == 0:
                continue

            acc.append(np.mean(curr_acc_align))

        return np.mean(acc)

    """
    def _atomic_iou_by_thr_eval(self, gt, pred): 
        pred_bin = curr_pred.reshape((-1, 1)) >= thr.reshape((1, -1))
        
        intersection = np.sum(pred_bin & (gt_vec.reshape((-1, 1))), axis=0)
        union = np.sum(pred_bin | (gt_vec.reshape((-1, 1))), axis=0)

        return (intersection/union).reshape((1, -1))

    def atomic_iou_by_thr2(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True):
        result_dict = self.run_eval_multiprocess(num_workers, self._atomic_iou_by_thr_eval, path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos)
        id_list = []
        iou_list = []

        for smile1, spec1, spec2 in result_dict:
            id_list.append((smile1, spec1, spec2))
            curr_result = result_dict[(smile1, spec1, spec2)]

            curr_iou_list = np.vstack(curr_result)
            iou_list.append( np.mean(curr_iou_list, axis=0).reshape((1, -1)))

        iou_list = np.vstack(iou_list)

        return iou_list, id_list

    def atomic_iou_by_thr(self, path_pred=None, pred_dict=None, thr_increment=0.01, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        iou_list = []
        thr = np.arange(0, 1+thr_increment, thr_increment)

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_iou_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                pred_bin = curr_pred.reshape((-1, 1)) >= thr.reshape((1, -1))
                
                intersection = np.sum(pred_bin & (gt_vec.reshape((-1, 1))), axis=0)
                union = np.sum(pred_bin | (gt_vec.reshape((-1, 1))), axis=0)

                

                curr_iou_list.append((intersection/union).reshape((1, -1)))

            if len(curr_iou_list) == 0:
                continue
            curr_iou_list = np.vstack(curr_iou_list)
            iou_list.append( np.mean(curr_iou_list, axis=0).reshape((1, -1)) )

        iou_list = np.vstack(iou_list)

        return thr, np.mean(iou_list, axis=0)

    def num_conn_components(self, path_pred=None, pred_dict=None, thr_increment=0.01, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        conn_list = []
        thr = np.arange(0, 1+thr_increment, thr_increment)

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_conn_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                pred_bin = curr_pred.reshape((-1, 1)) >= thr.reshape((1, -1))
                
                num_connected = []
                for curr_pred_bin in pred_bin.T:
                    frag_list = self.fragments_after_atom_removal(mol, np.where(~curr_pred_bin)[0])
                    num_connected.append(len([ curr_frag for curr_frag in frag_list if len(curr_frag) > 1]))
                    

                curr_conn_list.append(np.array(num_connected).reshape((1, -1)))

            if len(curr_conn_list) == 0:
                continue
            curr_conn_list = np.vstack(curr_conn_list)
            conn_list.append( np.mean(curr_conn_list, axis=0).reshape((1, -1)) )

        conn_list = np.vstack(conn_list)

        return thr, np.mean(conn_list, axis=0)

    def iou_largest_conn_component(self, path_pred=None, pred_dict=None, thr_increment=0.01, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        iou_list = []
        thr = np.arange(0, 1+thr_increment, thr_increment)

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1) 
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]
        
            curr_iou_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                pred_bin = curr_pred.reshape((-1, 1)) >= thr.reshape((1, -1))
                
                iou_align = []
                for curr_pred_bin in pred_bin.T:
                    frag_list = self.fragments_after_atom_removal(mol, np.where(~curr_pred_bin)[0])
                    frag_list = sorted(frag_list, key=len, reverse=True)

                    if len(frag_list) == 0:
                        idx_largest = tuple()
                    else:
                        idx_largest = frag_list[0]

                    pred_largest = np.zeros(mol.GetNumAtoms()).astype(bool)
                    pred_largest[list(idx_largest)] = True

                    intersect = np.sum(pred_largest & gt_vec)
                    union = np.sum(pred_largest | gt_vec)

                    iou_align.append(intersect/union)
                    

                curr_iou_list.append(np.array(iou_align).reshape((1, -1)))

            if len(curr_iou_list) == 0:
                continue
            curr_iou_list = np.vstack(curr_iou_list)
            iou_list.append( np.mean(curr_iou_list, axis=0).reshape((1, -1)) )

        iou_list = np.vstack(iou_list)

        return thr, np.mean(iou_list, axis=0)
    """

    #################################################################################################

    """
    def run_eval_multiprocess_by_k(self, num_workers, eval_fn, path_pred=None, pred_dict=None, pred_pos=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)

        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        input_queue = mp.Queue()
        output_queue = mp.Queue()
        
        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            smile2 = spec_to_smile[spec2]
            curr_pred = pred_dict[(smile1, spec1, spec2)]
            
            input_queue.put((smile1, smile2, spec1, spec2, curr_pred))

        for i in range(num_workers):
            input_queue.put(None)

        result_dict = {}

        workers = []
        for i in range(num_workers):
            p = mp.Process(target=self.worker_eval, args=(input_queue, output_queue, mcs_pairs, eval_fn, pred_pos))
            p.start()
            workers.append(p)

        with tqdm.tqdm(total=len(pred_dict)) as pbar:
            prog = 0
            while prog < len(pred_dict):
                smile1, spec1, spec2, curr_score_list = output_queue.get()
                if curr_score_list is not None and len(curr_score_list) > 0:
                    result_dict[(smile1, spec1, spec2)] = curr_score_list

                prog += 1
                pbar.update(1)

        for p in workers:
            p.join()

        new_result_dict = {}
        for smile1, spec1, spec2 in pred_dict:
            if (smile1, spec1, spec2) in result_dict:
                new_result_dict[(smile1, spec1, spec2)] = result_dict[(smile1, spec1, spec2)]

        return new_result_dict
        

    def worker_eval_by_k(self, input_queue, output_queue, mcs_pairs, eval_fn, pred_pos=True):
        while True:
            item = input_queue.get()
            if item is None:
                break

            smile1, smile2, spec1, spec2, curr_pred = item

            mol = Chem.MolFromSmiles(smile1)
            #smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                output_queue.put((smile1, spec1, spec2, None))
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)

            curr_score_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if pred_pos:
                    curr_score = eval_fn(gt_vec, curr_pred)
                    #curr_bce = log_loss(gt_vec, curr_pred)
                else:
                    curr_score = eval_fn(~gt_vec, 1-curr_pred)
                    #curr_bce = log_loss(~gt_vec, 1-curr_pred)

                curr_score_list.append(curr_score)

            output_queue.put((smile1, spec1, spec2, curr_score_list))

    """

    #################################################################################################


    def atomic_iou_by_k(self, path_pred=None, pred_dict=None, pred_pos=True, partition_k=False, exclude_mol_smaller_k=True, correct_iou_for_k=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        all_smiles = set([smile for smile_pair in mol_pair_spec_list for smile in smile_pair ])
        mol_sizes = [Chem.MolFromSmiles(smile).GetNumAtoms() for smile in all_smiles]
        max_k = int(np.max(mol_sizes))
            


        iou_list = []
        num_included = np.array([0 for i in range(max_k)])

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]
        
            idx_list = self.get_mcs_idx(smile1, smarts)
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]

            curr_k = mol.GetNumAtoms()
            curr_mcs_size = len(idx_list[0]) if len(idx_list) > 0 else 0
        
            curr_iou_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                col_i = np.arange(curr_k)
                col_i = np.repeat(col_i, col_i+1)


                row_i = np.argsort(curr_pred)[::-1]
                row_i = row_i[:curr_k]
                row_i = row_i[:, np.newaxis].repeat(curr_k, axis=1).T
                row_i = row_i[np.tril(row_i + 1) > 0.5] # since index could be 0 (conflict with mask value), we increment in mask only
                
                pred_bin = np.zeros((curr_pred.shape[0], max_k)).astype(bool)
                pred_bin[row_i, col_i] = True
                
                intersection = np.sum(pred_bin & (gt_vec.reshape((-1, 1))), axis=0)
                union = np.sum(pred_bin | (gt_vec.reshape((-1, 1))), axis=0)

                if correct_iou_for_k:
                    # normally union = A + B - A^B, but if GT is B and k < B, than what we want really is union = A+k - A^B = A + (B-(B-k) - A^B = (A + B - A^B) - (B-k)
                    union[:curr_k] -= np.sum(gt_vec) - np.arange(1, curr_k+1) 
                
                iou = np.zeros(intersection.shape[0])
                
                iou = intersection/union
                #valid_mask = (union > 0)
                #iou[valid_mask] = intersection[valid_mask]/union[valid_mask]

                curr_iou_list.append(iou.reshape((1, -1)))

            if len(curr_iou_list) == 0:
                continue

            curr_iou_list = np.vstack(curr_iou_list)

            if (partition_k == False) and (exclude_mol_smaller_k == False):
                repeat_value = curr_iou_list[:, curr_k-1]
                curr_iou_list = curr_iou_list.T
                curr_iou_list[curr_k:] = repeat_value
                curr_iou_list = curr_iou_list.T
            elif (partition_k == True):
                curr_iou_list[:, :curr_mcs_size-1] = 0
                curr_iou_list[:, curr_mcs_size:] = 0
            

            iou_list.append( np.mean(curr_iou_list, axis=0).reshape((1, -1)) )

            if partition_k:
                num_included[curr_mcs_size-1] += 1
            else:
                num_included[:curr_k] += 1

        iou_list = np.vstack(iou_list)
        
        if (partition_k == False) and (exclude_mol_smaller_k == False):
            iou_res = np.mean(iou_list, axis=0)

        else:
            iou_res = np.sum(iou_list, axis=0)
            iou_res[num_included > 0] = iou_res[num_included > 0]/num_included[num_included > 0]

        return iou_res, num_included


    def fragments_after_atom_removal(self, mol, atom_indices):
        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetIntProp('idx', atom.GetIdx())
        emol = Chem.RWMol(mol)


        # reverse order prevent re-ordering after removal from causing issues
        for idx in sorted(atom_indices, reverse=True):
            emol.RemoveAtom(int(idx))

        new_mol = emol.GetMol()

        # Get connected components as separate mols
        frags = Chem.GetMolFrags(new_mol, asMols=False)
        #frags = [tuple(int(atom.GetIntProp('idx')) for atom in frag.GetAtoms()) for frag in frags]
        frags = [tuple( int(new_mol.GetAtomWithIdx(i).GetIntProp('idx')) for i in frag  ) for frag in frags]

        return frags

    def successive_add_atoms_ties(self, mol, e_mol, frag_idx, atom_idx, frontier):
        """
        """
        successive_frags = []

        while True:
            if len(atom_idx) == 0:
                break
            while len(atom_idx & frontier) == 0:
                # add next atom onto the frontier
                if len(atom_idx) == 0:
                    break

                neighbor_idx = list(atom_idx)[0]
                neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                new_atom = Chem.Atom(neighbor_atom.GetSymbol())
                new_atom.SetIntProp('idx', neighbor_idx)
                e_mol.AddAtom(new_atom)
                new_idx = e_mol.AddAtom(new_atom)
                new_atom = e_mol.GetAtomWithIdx(new_idx) 
                neighbor_atom.SetIntProp('new_idx', new_atom.GetIdx())

                
                frag_idx = frag_idx | set([neighbor_idx])
                frontier = frontier | set([n_atom.GetIntProp('idx') for n_atom in mol.GetAtomWithIdx(neighbor_idx).GetNeighbors()])
                frontier = frontier - frag_idx
                atom_idx = atom_idx - set([neighbor_idx])


                new_mol = e_mol.GetMol()
                frags = Chem.GetMolFrags(new_mol, asMols=False)
                frags = [tuple( int(new_mol.GetAtomWithIdx(i).GetIntProp('idx')) for i in frag  ) for frag in frags]
                successive_frags.append(frags)

            if len(atom_idx) == 0:
                break

            neighbor_left = (atom_idx & frontier)
            for neighbor_idx in neighbor_left:
                neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                new_atom = Chem.Atom(neighbor_atom.GetSymbol())
                new_atom.SetIntProp('idx', neighbor_idx)
                new_idx = e_mol.AddAtom(new_atom)
                new_atom = e_mol.GetAtomWithIdx(new_idx) 

                neighbor_atom.SetIntProp('new_idx', new_atom.GetIdx())
                for bond in neighbor_atom.GetBonds():
                    atom_i = bond.GetBeginAtomIdx()
                    atom_j = bond.GetEndAtomIdx()

                    if atom_i == neighbor_atom.GetIdx():
                        other_idx = atom_j
                    else:
                        other_idx = atom_i
                    if mol.GetAtomWithIdx(other_idx).GetIntProp('idx') not in frag_idx:
                        continue


                    other_idx = mol.GetAtomWithIdx(other_idx).GetIntProp('new_idx')
                    e_mol.AddBond(new_atom.GetIdx(), other_idx, bond.GetBondType() )
            
                frag_idx = frag_idx | set([neighbor_idx])
                frontier = frontier | set([n_atom.GetIntProp('idx') for n_atom in mol.GetAtomWithIdx(neighbor_idx).GetNeighbors()])
                frontier = frontier - frag_idx
                atom_idx = atom_idx - set([neighbor_idx])

                new_mol = e_mol.GetMol()
                frags = Chem.GetMolFrags(new_mol, asMols=False)
                frags = [tuple( int(new_mol.GetAtomWithIdx(i).GetIntProp('idx')) for i in frag  ) for frag in frags]
                successive_frags.append(frags)

        return e_mol, frag_idx, frontier, successive_frags

    def fragments_after_successive_atom_removal(self, mol, atom_idx_order):
        # given a molecule and order list of atom indicies, get all connected components after each successive atom removal

        successive_frags = []

        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetIntProp('idx', atom.GetIdx())
        emol = Chem.RWMol(mol)

        new_mol = emol.GetMol()
        frags = Chem.GetMolFrags(new_mol, asMols=False)
        frags = [tuple( int(new_mol.GetAtomWithIdx(i).GetIntProp('idx')) for i in frag  ) for frag in frags]
        
        successive_frags.append(frags)
 
        removed_idx = []       
        for idx in atom_idx_order:
            shift_idx = sum( [1 for i in removed_idx if i < idx] )
            emol.RemoveAtom(int(idx - shift_idx))
            removed_idx.append(idx)
            
            new_mol = emol.GetMol()

            # Get connected components as separate mols
            frags = Chem.GetMolFrags(new_mol, asMols=False)
            #frags = [tuple(int(atom.GetIntProp('idx')) for atom in frag.GetAtoms()) for frag in frags]
            frags = [tuple( int(new_mol.GetAtomWithIdx(i).GetIntProp('idx')) for i in frag  ) for frag in frags]
            
            successive_frags.append(frags)

        return successive_frags



    def num_conn_components_by_k(self, path_pred=None, pred_dict=None, pred_pos=True, partition_k=False, exclude_mol_smaller_k=True):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        all_smiles = set([smile for smile_pair in mol_pair_spec_list for smile in smile_pair ])
        mol_sizes = [Chem.MolFromSmiles(smile).GetNumAtoms() for smile in all_smiles]
        max_k = int(np.max(mol_sizes))
            


        conn_list = []
        num_included = np.array([0 for i in range(max_k)])

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]

            curr_k = mol.GetNumAtoms()
            curr_mcs_size = len(idx_list[0]) if len(idx_list) > 0 else 0
        
            curr_conn_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                col_i = np.arange(curr_k)
                col_i = np.repeat(col_i, col_i+1)


                row_i = np.argsort(curr_pred)[::-1]
                row_i = row_i[:curr_k]
                row_i = row_i[:, np.newaxis].repeat(curr_k, axis=1).T
                row_i = row_i[np.tril(row_i + 1) > 0.5] # since index could be 0 (conflict with mask value), we increment in mask only
                
                pred_bin = np.zeros((curr_pred.shape[0], max_k)).astype(bool)
                pred_bin[row_i, col_i] = True
                
                num_connected = []
                for curr_pred_bin in pred_bin.T:
                    frag_list = self.fragments_after_atom_removal(mol, np.where(~curr_pred_bin)[0])
                    num_connected.append(len([ curr_frag for curr_frag in frag_list if len(curr_frag) > 1]))
                    

                curr_conn_list.append(np.array(num_connected).reshape((1, -1)))

            if len(curr_conn_list) == 0:
                continue

            curr_conn_list = np.vstack(curr_conn_list)

            if (partition_k == False) and (exclude_mol_smaller_k == False):
                repeat_value = curr_conn_list[:, curr_k-1]
                curr_conn_list = curr_conn_list.T
                curr_conn_list[curr_k:] = repeat_value
                curr_conn_list = curr_conn_list.T
            elif (partition_k == True):
                curr_conn_list[:, :curr_mcs_size-1] = 0
                curr_conn_list[:, curr_mcs_size:] = 0


            conn_list.append( np.mean(curr_conn_list, axis=0).reshape((1, -1)) )

            if partition_k:
                num_included[curr_mcs_size-1] += 1
            else:
                num_included[:curr_k] += 1

        conn_list = np.vstack(conn_list)
        
        if (partition_k == False) and (exclude_mol_smaller_k == False):
            conn_res = np.mean(conn_list, axis=0)
        else:
            conn_res = np.sum(conn_list, axis=0)
            conn_res[num_included > 0] = conn_res[num_included > 0]/num_included[num_included > 0]

        return conn_res, num_included

    
    
    """
    def metric_largest_conn_component_by_k(self, path_pred=None, pred_dict=None, pred_pos=True, partition_k=False, exclude_mol_smaller_k=True, correct_iou_for_k=True, metric='iou'):
        # metric: ['iou', 'recall', 'precision']
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        all_smiles = set([smile for smile_pair in mol_pair_spec_list for smile in smile_pair ])
        mol_sizes = [Chem.MolFromSmiles(smile).GetNumAtoms() for smile in all_smiles]
        max_k = int(np.max(mol_sizes))
            


        iou_list = []
        num_included = np.array([0 for i in range(max_k)])

        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]
        
            smarts = Chem.MolFromSmarts(smarts)
        
            idx_list = mol.GetSubstructMatches(smarts)
            curr_pred = pred_dict[(smile1, spec1, spec2)]

            curr_k = mol.GetNumAtoms()
            curr_mcs_size = len(idx_list[0]) if len(idx_list) > 0 else 0
        
            curr_iou_list = []
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec
                    curr_pred = 1-curr_pred

                col_i = np.arange(curr_k)
                col_i = np.repeat(col_i, col_i+1)


                row_i = np.argsort(curr_pred)[::-1]
                row_i = row_i[:curr_k]
                row_i = row_i[:, np.newaxis].repeat(curr_k, axis=1).T
                row_i = row_i[np.tril(row_i + 1) > 0.5] # since index could be 0 (conflict with mask value), we increment in mask only
                
                pred_bin = np.zeros((curr_pred.shape[0], max_k)).astype(bool)
                pred_bin[row_i, col_i] = True

                iou_align = []
                for k_i, curr_pred_bin in enumerate(pred_bin.T):
                    k = k_i + 1

                    frag_list = self.fragments_after_atom_removal(mol, np.where(~curr_pred_bin)[0])
                    frag_list = sorted(frag_list, key=len, reverse=True)

                    if len(frag_list) == 0:
                        idx_largest = tuple()
                    else:
                        idx_largest = frag_list[0]

                    pred_largest = np.zeros(mol.GetNumAtoms()).astype(bool)
                    pred_largest[list(idx_largest)] = True

                    intersect = np.sum(pred_largest & gt_vec)

                    if metric == 'iou':
                        union = np.sum(pred_largest | gt_vec)
                    elif metric == 'precision':
                        union = np.sum(pred_largest)
                    elif metric == 'recall':
                        union = np.sum(gt_vec)

                    if correct_iou_for_k and metric == 'iou':
                        # normally union = A + B - A^B, but if GT is B and k < B, than what we want really is union = A+k - A^B = A + (B-(B-k) - A^B = (A + B - A^B) - (B-k)
                        union -= np.sum(gt_vec) - k

                    iou_align.append(intersect/union)

                curr_iou_list.append(np.array(iou_align).reshape((1, -1)))
                
            if len(curr_iou_list) == 0:
                continue
            curr_iou_list = np.vstack(curr_iou_list)

            if (partition_k == False) and (exclude_mol_smaller_k == False):
                repeat_value = curr_iou_list[:, curr_k-1]
                curr_iou_list = curr_iou_list.T
                curr_iou_list[curr_k:] = repeat_value
                curr_iou_list = curr_iou_list.T
            elif (partition_k == True):
                curr_iou_list[:, :curr_mcs_size-1] = 0
                curr_iou_list[:, curr_mcs_size:] = 0


            iou_list.append( np.mean(curr_iou_list, axis=0).reshape((1, -1)) )

            if partition_k:
                num_included[curr_mcs_size-1] += 1
            else:
                num_included[:curr_k] += 1

        iou_list = np.vstack(iou_list)
        
        if (partition_k == False) and (exclude_mol_smaller_k == False):
            iou_res = np.mean(iou_list, axis=0)

        else:
            iou_res = np.sum(iou_list, axis=0)
            iou_res[num_included > 0] = iou_res[num_included > 0]/num_included[num_included > 0]

        return iou_res, num_included
    """


    def _metric_largest_conn_component_by_k_eval(self, gt, pred, ref_mol, max_k, successive_frag_list, **kwargs): 
        metric_results = [{'data': [], 'curr_k': [], 'curr_mcs': []} for i in range(len(self.metrics))]

        curr_mcs_size = np.sum(gt)
        curr_k = ref_mol.GetNumAtoms()

        for k_i in range(max_k):
            k = k_i + 1

            if k <= curr_k:
                frag_list = successive_frag_list[k_i]
                frag_list = sorted(frag_list, key=len, reverse=True)

                if len(frag_list) == 0:
                    idx_largest = tuple()
                else:
                    idx_largest = frag_list[0]

                pred_largest = np.zeros(ref_mol.GetNumAtoms()).astype(bool)
                pred_largest[list(idx_largest)] = True
            else:
                pred_largest = np.zeros(ref_mol.GetNumAtoms()).astype(bool)

            for metric_i,curr_metric in enumerate(self.metrics):
                metric_value = curr_metric.update_metric(pred_largest, gt, k, save_metric=False)
                metric_results[metric_i]['data'].append(metric_value)

        for metric_i in range(len(self.metrics)):
            metric_results[metric_i]['curr_k'] = curr_k
            metric_results[metric_i]['curr_mcs'] = curr_mcs_size

        return metric_results

    def _metric_largest_conn_component_by_k_init(self, mcs_pairs, mol_pair_spec_list, pred_dict, **kwargs):
        all_smiles = set([smile for smile_pair in mol_pair_spec_list for smile in smile_pair ])
        mol_sizes = [Chem.MolFromSmiles(smile).GetNumAtoms() for smile in all_smiles]
        max_k = int(np.max(mol_sizes))

        for metric in self.metrics:
            metric.setup(max_k)

        return {'max_k': max_k}
        
    def _metric_largest_conn_component_by_k_pair_init_fn(self, smile1, smile2, spec1, spec2, idx_list, curr_pred, max_k, use_LCC=True, **kwargs):
        
        mol = Chem.MolFromSmiles(smile1)
        curr_k = mol.GetNumAtoms()
        curr_mcs_size = len(idx_list[0]) if len(idx_list) > 0 else 0

        #successive_frag_list = self.fragments_after_successive_atom_removal(mol, np.argsort(curr_pred)[:-1]) 
        #successive_frag_list = successive_frag_list[::-1]

        #sort_idx = np.argsort(curr_pred)[:-1]
        #scores = curr_pred[sort_idx]

        if use_LCC:

            successive_frag_list = []
            e_mol = Chem.RWMol()
            frag_idx = set([])
            frontier = set([])

            mol = Chem.Mol(mol)
            for atom in mol.GetAtoms():
                atom.SetIntProp('idx', atom.GetIdx())

            for curr_value in np.sort(np.unique(curr_pred))[::-1]:
                curr_idx = set(np.where(curr_pred == curr_value)[0].tolist())
                e_mol, frag_idx, frontier, new_frags = self.successive_add_atoms_ties(mol, e_mol, frag_idx, curr_idx, frontier)
                successive_frag_list += new_frags
        else:
            successive_frag_list = []
            top_pred_idx = []
            for pred_i in np.argsort(curr_pred)[::-1]:
                top_pred_idx.append(pred_i)
                successive_frag_list.append([tuple(top_pred_idx)])

        return {'successive_frag_list': successive_frag_list}
        
                

    def metric_largest_conn_component_by_k2(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True, use_LCC=True, metrics=[]):
        self.metrics = metrics

        init_fn = self._metric_largest_conn_component_by_k_init
        pair_init_fn = self._metric_largest_conn_component_by_k_pair_init_fn
        result_dict = self.run_eval_multiprocess(num_workers, self._metric_largest_conn_component_by_k_eval , path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos, init_fn=init_fn, pair_init_fn=pair_init_fn, use_LCC=use_LCC)
        bce_list = []

        for smile1, spec1, spec2 in result_dict:
            curr_result = result_dict[(smile1, spec1, spec2)] # alignment, metric, data
            curr_k = curr_result[0][0]['curr_k']               
            curr_mcs_size = curr_result[0][0]['curr_mcs']
            for align_res in curr_result:
                for metric, metric_res in zip(self.metrics, align_res):
                    for entry in metric_res['data']:
                        metric.insert_metric(entry)
                    metric.increment_next_alignment()

            for metric in self.metrics:
                metric.aggregate_align_scores(curr_k, curr_mcs_size)
                metric.update_num_included(curr_k, curr_mcs_size)

        metric_dict = {}

        for curr_metric in metrics:
            curr_res, num_included = curr_metric.aggregate_dataset()
            metric_dict[curr_metric.metric] = (curr_res, num_included)


        return metric_dict


    def metric_largest_conn_component_by_k(self, path_pred=None, pred_dict=None, pred_pos=True, metrics=[]):
        with open(self.path_mcs_pairs, 'rb') as f:
            mcs_pairs = pickle.load(f)
        with open(self.path_mol_pair_spec_list, 'rb') as f:
            mol_pair_spec_list = pickle.load(f)
        if pred_dict is None:
            with open(path_pred, 'rb') as f:
                pred_dict = pickle.load(f)
        
        spec_to_smile = {}
        
        for smile1, smile2 in mol_pair_spec_list:
            for spec1, spec2 in mol_pair_spec_list[(smile1, smile2)]:
                spec_to_smile[spec1] = smile1
                spec_to_smile[spec2] = smile2

        all_smiles = set([smile for smile_pair in mol_pair_spec_list for smile in smile_pair ])
        mol_sizes = [Chem.MolFromSmiles(smile).GetNumAtoms() for smile in all_smiles]
        max_k = int(np.max(mol_sizes))

        for metric in metrics:
            metric.setup(max_k)


        for smile1, spec1, spec2 in tqdm.tqdm(pred_dict):
            mol = Chem.MolFromSmiles(smile1)
            inchi = Chem.MolToInchi(mol)
            #mol = Chem.MolFromInchi(inchi)
        
            smile2 = spec_to_smile[spec2]
        
            if (smile1, smile2) not in mcs_pairs and (smile2, smile1) not in mcs_pairs:
                continue
            elif (smile1, smile2) not in mcs_pairs:
                smarts = mcs_pairs[(smile2, smile1)][0]
            else:
                smarts = mcs_pairs[(smile1, smile2)][0]

            idx_list = self.get_mcs_idx(smile1, smarts)
        
            #smarts = Chem.MolFromSmarts(smarts)
            #idx_list = mol.GetSubstructMatches(smarts)
            
            curr_pred = pred_dict[(smile1, spec1, spec2)]

            curr_k = mol.GetNumAtoms()
            curr_mcs_size = len(idx_list[0]) if len(idx_list) > 0 else 0

            #########################################################
            if not pred_pos:
                curr_pred = 1-curr_pred

            successive_frag_list = self.fragments_after_successive_atom_removal(mol, np.argsort(curr_pred)[:-1]) 
            successive_frag_list = successive_frag_list[::-1]
            #########################################################
        
            curr_num_align = 0
            for curr_idx in idx_list:
                gt_vec = np.zeros(curr_pred.shape[0]).astype(bool)
                gt_vec[list(curr_idx)] = True
                if np.all(gt_vec):
                    continue

                if not pred_pos:
                    gt_vec = ~gt_vec

                for k_i in range(max_k):
                    k = k_i + 1

                    if k <= curr_k:
                        frag_list = successive_frag_list[k_i]
                        frag_list = sorted(frag_list, key=len, reverse=True)
    
                        if len(frag_list) == 0:
                            idx_largest = tuple()
                        else:
                            idx_largest = frag_list[0]
    
                        pred_largest = np.zeros(mol.GetNumAtoms()).astype(bool)
                        pred_largest[list(idx_largest)] = True
                    else:
                        pred_largest = np.zeros(mol.GetNumAtoms()).astype(bool)

                    for curr_metric in metrics:
                        curr_metric.update_metric(pred_largest, gt_vec, k)

                curr_num_align += 1
                for curr_metric in metrics:
                    curr_metric.increment_next_alignment()

            if curr_num_align == 0:
                continue

            for curr_metric in metrics:
                curr_metric.aggregate_align_scores(curr_k, curr_mcs_size)

            for curr_metric in metrics:
                curr_metric.update_num_included(curr_k, curr_mcs_size)

        metric_dict = {}

        for curr_metric in metrics:
            curr_res, num_included = curr_metric.aggregate_dataset()
            metric_dict[curr_metric.metric] = (curr_res, num_included)
        
        return metric_dict

    
    def _metric_by_thr_init_fn(self, smile1, smile2, spec1, spec2, idx_list, curr_pred, thr_list, **kwargs):
        
        mol = Chem.MolFromSmiles(smile1)
        thr_frag_list = []

        for thr in thr_list:

            rm_idx = np.where(~(curr_pred >= thr))[0]

            frag_list = self.fragments_after_atom_removal(mol, rm_idx)
            frag_list = sorted(frag_list, key=len, reverse=True)
            if len(frag_list) == 0:
                idx_largest = tuple()
            else:
                idx_largest = frag_list[0]

            thr_frag_list.append(idx_largest)


        return {'thr_frag_list': thr_frag_list}

    def _metric_by_thr_eval(self, gt, pred, ref_mol, thr_frag_list, thr_list, **kwargs):
        res = [] # threshold x metric

        for thr_idx in thr_frag_list:
            thr_idx = list(thr_idx)
            res.append([])
            for metric in self.metrics:
                if metric == 'precision':
                    eval_value = np.sum(gt[thr_idx])/len(thr_idx)
                elif metric == 'recall':
                    eval_value = np.sum(gt[thr_idx])/np.sum(gt) 

                res[-1].append(eval_value)

        return res

    def metric_by_thr(self, num_workers, path_pred=None, pred_dict=None, pred_pos=True, metrics=[], thr_list=[]):
        self.metrics = metrics

        init_fn = lambda mcs_pairs, mol_pair_spec_list, pred_dict: {'thr_list': thr_list}
        pair_init_fn = self._metric_by_thr_init_fn
        result_dict = self.run_eval_multiprocess(num_workers, self._metric_by_thr_eval , path_pred=path_pred, pred_dict=pred_dict, pred_pos=pred_pos, init_fn=init_fn, pair_init_fn=pair_init_fn, skip_all_true=False)
        metric_dict = {metric:[] for metric in metrics}

        for smile1, spec1, spec2 in result_dict:
            curr_res_entry = {} # metric x alignment x thr
            for metric in metrics:
                curr_res_entry[metric] = [] 

            curr_result = result_dict[(smile1, spec1, spec2)] # alignment, threshold, metric
            for align_res in curr_result:
                for metric in metrics:
                    curr_res_entry[metric].append([])

                for thr_data in align_res:
                    for metric, metric_res in zip(self.metrics, thr_data):
                        curr_res_entry[metric][-1].append(metric_res)


            for metric in curr_res_entry:
                metric_dict[metric].append(np.max(np.array(curr_res_entry[metric]), axis=0))

        return metric_dict



    
class EvalMetricLargestCCByK:
    def __init__(self, metric, correct_iou_for_k=True, partition_k=False, exclude_mol_smaller_k=True):
        # parition_k override exclude_mol_smaller_k
        # exclude_mol_smaller_k -> when evaluate at per k only include molecules whose total atoms are of that size or smaller
        
        # metric: ['iou', 'recall', 'precision']
        if metric not in ['iou', 'recall', 'precision', 'size_lcc']:
            raise Exception(f'Invalid metric: {metric}')
        self.metric = metric
        self.metric_list = []

        self.curr_align_scores = []
        self.align_scores_list = []

        self.correct_iou_for_k = correct_iou_for_k
        self.correct_iou_for_k = correct_iou_for_k
        self.partition_k = partition_k
        self.exclude_mol_smaller_k = exclude_mol_smaller_k

        self.mcs_list = []
        self.sample_included = []
        self.ref_mol_size = []


    def setup(self, max_k):
        self.max_k = max_k
        self.num_included = np.array([0 for i in range(max_k)])
        
    def update_metric(self, pred_largest_cc, gt_vec, k, save_metric=True):
        if self.metric == 'size_lcc':
            return np.sum(pred_largest_cc)
        
        intersect = np.sum(pred_largest_cc & gt_vec)

        if self.metric == 'iou':
            union = np.sum(pred_largest_cc | gt_vec)
        elif self.metric == 'precision':
            union = np.sum(pred_largest_cc)
        elif self.metric == 'recall':
            union = np.sum(gt_vec)
            

        if self.correct_iou_for_k and self.metric == 'iou':
            # normally union = A + B - A^B, but if GT is B and k < B, than what we want really is union = A+k - A^B = A + (B-(B-k) - A^B = (A + B - A^B) - (B-k)
            union -= np.sum(gt_vec) - k

        metric = intersect/union
        if save_metric:
            self.curr_align_scores.append(metric)

        return metric

    def insert_metric(self, metric_value):
        self.curr_align_scores.append(metric_value)

    def increment_next_alignment(self):
        self.align_scores_list.append(np.array(self.curr_align_scores).reshape((1, -1)))
        self.curr_align_scores = []

    def aggregate_align_scores(self, num_atoms, mcs_size):
        align_scores = self.align_scores_list
        align_scores = np.vstack(align_scores)

        curr_sample_included = np.zeros((1, self.max_k)).astype(bool)

        if (self.partition_k == False) and (self.exclude_mol_smaller_k == False):
            repeat_value = align_scores[:, num_atoms-1]
            align_scores = align_scores.T
            align_scores[num_atoms:] = repeat_value
            align_scores = align_scores.T
            curr_sample_included[0, num_atoms:] = True
        elif (self.partition_k == True):
            align_scores[:, :mcs_size-1] = 0
            align_scores[:, mcs_size:] = 0
            curr_sample_included[0, mcs_size-1] = True


        #self.metric_list.append( np.mean(align_scores, axis=0).reshape((1, -1)) )
        self.metric_list.append( np.max(align_scores, axis=0).reshape((1, -1)) )
        self.curr_align_scores = []
        self.align_scores_list = []

        self.mcs_list.append(mcs_size)
        self.ref_mol_size.append(num_atoms)
        self.sample_included.append(curr_sample_included)

    def update_num_included(self, num_atoms, mcs_size):
        if self.partition_k:
            self.num_included[mcs_size-1] += 1
        else:
            self.num_included[:num_atoms] += 1

    def aggregate_dataset(self):
        metric_list = np.vstack(self.metric_list)

        if (self.partition_k == False) and (self.exclude_mol_smaller_k == False):
            res = np.mean(metric_list, axis=0)

        else:
            res = np.sum(metric_list, axis=0)
            res[self.num_included > 0] = res[self.num_included > 0]/self.num_included[self.num_included > 0]

        return res, self.num_included.copy()

    def aggregate_by_k_over_mcs(self):
        # return metric for each data point and get k/mcs for each data point

        if not self.partition_k:
            raise Exception('partition_k must be True')

        sample_included = np.vstack(self.sample_included)
        metric_list = np.vstack(self.metric_list)
        ref_mol_size = np.array(self.ref_mol_size)

        k_idx = np.where(sample_included)[1]
        mcs = np.array(self.mcs_list)
        scores = metric_list[np.arange(len(metric_list)), k_idx]

        return scores, mcs/ref_mol_size
    
