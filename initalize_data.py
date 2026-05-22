import pickle
from src.preproc.MCS_calc import MCSBatchRun
import time
import tqdm

"""
mcs_batch_run = MCSBatchRun('data/msgym/mcs_pair_train.pkl')

with open('data/msgym/train_pairs.pkl', 'rb') as f:
    train_pairs = pickle.load(f)

#mcs_batch_run.run(train_pairs, timeout=1, num_workers=30)
mcs_batch_run.run(timeout=10, num_workers=30)
"""

"""
mcs_batch_run = MCSBatchRun('data/msgym/mcs_pair_valid.pkl')

with open('data/msgym/valid_pairs.pkl', 'rb') as f:
    valid_pairs = pickle.load(f)

mcs_batch_run.run(valid_pairs, timeout=60, num_workers=30)
#mcs_batch_run.run(timeout=60, num_workers=30)

mcs_batch_run = MCSBatchRun('data/msgym/mcs_pair_test.pkl')

with open('data/msgym/test_pairs.pkl', 'rb') as f:
    test_pairs = pickle.load(f)

mcs_batch_run.run(test_pairs, timeout=60, num_workers=30)
#mcs_batch_run.run(timeout=60, num_workers=30)
"""

"""
mcs_batch_run = MCSBatchRun('data/modifinder/mcs_pairs.pkl')

with open('data/modifinder/smiles_pairs.pkl', 'rb') as f:
    all_pairs = pickle.load(f)

#mcs_batch_run.run(all_pairs, timeout=1, num_workers=30)
#mcs_batch_run.run(timeout=60, num_workers=30)
mcs_batch_run.run(timeout=600, num_workers=5)
"""

#mcs_batch_run = MCSBatchRun('data/msgym/splits/spec_tanimoto_high_test_test/mcs_pairs.pkl')
#mcs_batch_run.run(timeout=600, num_workers=5)

#mcs_batch_run = MCSBatchRun('data/msgym/splits/spec_tanimoto_high_shuffle_pairs/mcs_pairs.pkl')
#mcs_batch_run.run(timeout=600, num_workers=5)

#mcs_batch_run = MCSBatchRun('data/msgym/splits/spec_tanimoto_high_shuffle_pairs_rand/mcs_pairs.pkl')
#mcs_batch_run.run(timeout=600, num_workers=5)

#with open('data/ms2deepscore/smiles_pairs.pkl', 'rb') as f:
#    all_pairs = pickle.load(f)

mcs_batch_run = MCSBatchRun('data/ms2deepscore/splits/ms2deepscore_sampling/mcs_pairs2.pkl')
#mcs_batch_run.run(all_pairs, timeout=1, num_workers=30)
#mcs_batch_run.run(timeout=10, num_workers=30)
#mcs_batch_run.run(timeout=1, num_workers=30)
#mcs_batch_run.run(timeout=10, num_workers=30)
#mcs_batch_run.run(timeout=60, num_workers=30)
mcs_batch_run.run(timeout=600, num_workers=5)
