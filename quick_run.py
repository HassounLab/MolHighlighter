from src.notebook.build_MCES import run_mces_batch
import pickle

with open('data/msgym/mces_pairs_rand.pkl', 'rb') as f:
    smile_pairs = pickle.load(f)

run_mces_batch(smile_pairs, 'data/ms2deepscore/mces_dict_rand.pkl')
