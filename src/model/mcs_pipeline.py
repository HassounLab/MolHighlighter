import torch

class MCSModel(torch.nn.Module):

    def __init__(self, spec_enc, mol_enc, mlp_pred):
        super(MCSModel, self).__init__()

        self.spec_enc = spec_enc
        self.mol_enc = mol_enc
        self.mlp_pred = mlp_pred

    def forward(self, batch):
        
        query_spec_rep = self.spec_enc(batch['query_spec_ids'])
        ref_spec_rep = self.spec_enc(batch['ref_spec_ids'])

        delta_rep = ref_spec_rep - query_spec_rep
        dgl_graph = batch['ref_mol']

        node_reps = self.mol_enc(dgl_graph, dgl_graph.ndata['h'], graph_feat=delta_rep)
        node_liklihood = self.mlp_pred(node_reps)

        return node_liklihood
