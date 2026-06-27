import pickle
from src.preproc.MCS_calc import MCSBatchRun

#with open('data/ms2deepscore/frigid_smile_pairs.pkl', 'rb') as f:
#    all_pairs = pickle.load(f)

mcs_batch_run = MCSBatchRun('data/ms2deepscore/frigid_mcs_pairs.pkl')
mcs_batch_run.run(timeout=1, num_workers=30)
mcs_batch_run.run(timeout=10, num_workers=30)
mcs_batch_run.run(timeout=60, num_workers=30)
mcs_batch_run.run(timeout=600, num_workers=10)

