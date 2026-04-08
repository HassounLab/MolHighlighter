import torch
import pickle

class DreaMSEmbeddings(torch.nn.Module):

    def __init__(self, path_embeddings, device):
        super(DreaMSEmbeddings, self).__init__()
        
        with open(path_embeddings, 'rb') as f:
            self.spec_id_to_emb = pickle.load(f)

        self.device = device

    def forward(self, spec_ids):
        reps = [torch.tensor(self.spec_id_to_emb[curr_spec_id]).reshape((1, -1)) for curr_spec_id in spec_ids]
        reps = torch.vstack(reps).to(self.device)
        return reps
