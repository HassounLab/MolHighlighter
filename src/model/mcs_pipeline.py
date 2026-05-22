import torch
from torch.nn.utils.rnn import pad_sequence
import pickle

from src.data.batch import ReplicateMolBatch

import numpy as np

class ParallelMolPipeline(torch.nn.Module):
    
    def __init__(self, mol_enc_name, model_dict):
        super(ParallelMolPipeline, self).__init__()
        
        self.mol_enc_name = mol_enc_name
        self.model_dict = model_dict
    
    #TODO: need to implement collate and batch for MCS batch with molecule
    def forward(self, batch):
        query_mol_rep = self.model_dict[self.mol_enc_name](batch.query_mol_batch)
        ref_mol_rep = self.model_dict[self.mol_enc_name](batch.ref_mol_batch)

        return query_mol_rep, ref_mol_rep

class JointMolPipeline(torch.nn.Module): 
    def __init__(self, mol_enc_name, model_dict):
        super(JointMolPipeline, self).__init__()

        self.mol_enc_name = mol_enc_name
        self.model_dict = model_dict

    def forward(self, batch):
        query_mol_rep, ref_mol_rep = self.model_dict[self.mol_enc_name](batch.query_mol_batch, batch.ref_mol_batch)
        return query_mol_rep, ref_mol_rep

class ParallelSpectraPipeline(torch.nn.Module): # runs same spectra encoder on each spectra in pair of spectra indendently

    def __init__(self, spec_enc_name, model_dict):
        super(ParallelSpectraPipeline, self).__init__()
        self.spec_enc_name = spec_enc_name
        self.model_dict = model_dict

    def forward(self, batch):
        query_spec_rep = self.model_dict[self.spec_enc_name](batch.query_spec_batch)
        ref_spec_rep = self.model_dict[self.spec_enc_name](batch.ref_spec_batch)

        return query_spec_rep, ref_spec_rep

class JointSpectraPipeline(torch.nn.Module): # runs a pair of spectra through a joint model to get new representtation fo each spectra (where the joint spectra encoder each spectra can cross communciate to better produce spectra rep of each each spectra in the pair)
    def __init__(self, spec_enc_name, model_dict):
        super(JointSpectraPipeline, self).__init__()
        self.spec_enc_name = spec_enc_name
        self.model_dict = model_dict

    def forward(self, batch):
        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_enc_name](batch.query_spec_batch, batch.ref_spec_batch)
        return query_spec_rep, ref_spec_rep

class MCSMolModel(torch.nn.Module):

    def __init__(self, mol_pipeline_name, mol_enc_name, mlp_pred_name, model_dict):
        super(MCSMolModel, self).__init__()

        self.mol_pipeline_name = mol_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name
        self.model_dict = model_dict

    def forward(self, batch):
        query_mol_rep, ref_mol_rep = self.model_dict[self.mol_pipeline_name](batch)

        #delta_rep = ref_spec_rep - query_spec_rep
        delta_rep = torch.cat([ref_mol_rep, query_mol_rep], dim=1)
        
        node_reps = self.model_dict[self.mol_enc_name](batch.ref_mol_batch, graph_rep=delta_rep)
        node_liklihood = self.model_dict[self.mlp_pred_name](node_reps)

        return node_liklihood
        

class MCSModel(torch.nn.Module):

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict):
        super(MCSModel, self).__init__()

        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name
        self.model_dict = model_dict

    def forward(self, batch):

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch)

        #delta_rep = ref_spec_rep - query_spec_rep
        delta_rep = torch.cat([ref_spec_rep, query_spec_rep], dim=1)

        node_reps = self.model_dict[self.mol_enc_name](batch.ref_mol_batch, graph_rep=delta_rep)
        node_liklihood = self.model_dict[self.mlp_pred_name](node_reps)

        return node_liklihood

class AbstractFlareMCSModel(torch.nn.Module):
    PAD = -1

    def __init__(self, path_flare_pair_scores, model_dict, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78):
        super(AbstractFlareMCSModel, self).__init__()
        self.model_dict = model_dict

        self.device = device

        if path_flare_pair_scores is not None:
            with open(path_flare_pair_scores, 'rb') as f:
                self.spec_atom_scores = pickle.load(f)

        self.spec_flare_enc_name = spec_flare_enc_name
        self.mol_flare_enc_name = mol_flare_enc_name
        self.peak_mol_enc_name = peak_mol_enc_name

        if peak_mol_enc_name is not None:
            self.node_score_mlp = torch.nn.Sequential(
                torch.nn.Linear(1, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, score_dim)
            )

        #self.sim_mlp = torch.nn.Sequential(
        #    torch.nn.Linear(1024, 256),
        #    torch.nn.ReLU(),
        #    torch.nn.Linear(256, 32),
        #    torch.nn.ReLU(),
        #    torch.nn.Linear(32, 1)
        #)

    def get_peak_gnn_emb(self, batch_flare_scores, mol_batch, atom_counts):
        # batch_flare_scores : B x P x A, as scores not prob norms
        # peak_gnn_emb : B x P x D, GNN component of representation for each peak

        score_emb = self.node_score_mlp(batch_flare_scores.unsqueeze(-1))

        B_batch_size = batch_flare_scores.shape[0]
        P_num_peaks = batch_flare_scores.shape[1]
        A_num_atoms = batch_flare_scores.shape[2]
        D_dim = score_emb.shape[-1]

        # [mask] -> (B x A x D -> A_all x D)
        mask = torch.arange(A_num_atoms).unsqueeze(0).repeat(B_batch_size, 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        score_emb = score_emb.transpose(1, 2)
        score_emb = score_emb[mask]
        score_emb = score_emb.transpose(0, 1) # P_peaks x A_all x D

        replicate_batch = ReplicateMolBatch(mol_batch.smiles, mol_batch.dgl_batch, K_copies=P_num_peaks, list_extra_node_features=score_emb)
        peak_gnn_emb = self.model_dict[self.peak_mol_enc_name](replicate_batch)
        peak_gnn_emb = replicate_batch.dereplicate(peak_gnn_emb).transpose(0,1)

        """
        peak_gnn_emb = []

        for peak_i in range(P_num_peaks):
            curr_peak_atom_scores = score_emb[:, peak_i, :, :]
            curr_node_score_emb = curr_peak_atom_scores[mask]
            mol_batch.extra_node_features = curr_node_score_emb
            curr_peak_emb = self.model_dict[self.peak_mol_enc_name](mol_batch)
            peak_gnn_emb.append(curr_peak_emb.unsqueeze(1)) # B x 1 x D

        peak_gnn_emb = torch.cat(peak_gnn_emb, dim=1)
        mol_batch.extra_node_features = None
        """

        return peak_gnn_emb

    def get_batch_flare_scores_from_file(self, spec_ids, smile_list): # B x P x A

        # spec_atom_scores : list (B) of [N_i peaks x A_i atoms]
        flare_score_mat_list = [ self.spec_atom_scores[(spec_id, smile)] for spec_id, smile in zip(spec_ids, smile_list)]
        max_peak_count = max([mat.shape[0] for mat in flare_score_mat_list])
        max_atom_count = max([mat.shape[1] for mat in flare_score_mat_list])
        B_batch_size = len(flare_score_mat_list)

        batch_flare_scores = torch.zeros(B_batch_size, max_peak_count, max_atom_count).to(self.device)
        for i,curr_mat in enumerate(flare_score_mat_list):
            num_peak = curr_mat.shape[0]
            num_atom = curr_mat.shape[1]
            batch_flare_scores[i, :num_peak, :num_atom] = torch.tensor(curr_mat).to(self.device)

        peak_counts = torch.tensor([ score_mat.shape[0] for score_mat in flare_score_mat_list ]).to(self.device)
        atom_counts = torch.tensor([ score_mat.shape[1] for score_mat in flare_score_mat_list ]).to(self.device)

        #batch_flare_scores[torch.arange(batch_flare_scores.shape[1]).unsqueeze(0).repeat(batch_flare_scores.shape[0], 1).to(self.device) >= peak_counts.unsqueeze(1)] = float('-inf')

        return batch_flare_scores, peak_counts, atom_counts

    def norm_batch_flare_scores_prob(self, batch_flare_scores, peak_counts):
        batch_flare_probs = 1*batch_flare_scores
        batch_flare_probs[torch.arange(batch_flare_scores.shape[1]).unsqueeze(0).repeat(batch_flare_scores.shape[0], 1).to(self.device) >= peak_counts.unsqueeze(1)] = float('-inf')
        batch_flare_probs = torch.exp(batch_flare_probs) / torch.sum(torch.exp(batch_flare_probs), dim=1, keepdim=True)

        return batch_flare_probs

    def get_score(self, norm_spec, norm_mol):
        # norm_spec : B x P x D
        # norm_mol : B x A x D

        #sim = torch.einsum('ijk,ilk->ijl', norm_spec, norm_mol) # (B, P, A)
        sim = torch.matmul(norm_spec, norm_mol.transpose(1,2))

        #B_batch_size = norm_spec.shape[0]
        #P_num_peaks = norm_spec.shape[1]
        #A_num_atoms = norm_mol.shape[1]
        #D_dim = norm_mol.shape[2]

        #norm_spec = norm_spec.unsqueeze(2).repeat(1, 1, A_num_atoms, 1)
        #norm_mol = norm_mol.unsqueeze(1).repeat(1, P_num_peaks, 1, 1)

        #rep = torch.cat([norm_spec, norm_mol], dim=-1)

        #sim = self.sim_mlp(rep).squeeze(-1)

        return sim

    def get_batch_flare_scores_from_model(self, spec_batch, mol_batch, spec_rep=None, mol_rep=None, mol_rep_padded=None):
        # when spec_rep/mol_rep is given, will not re-calculate and use pre-calculated atom/peak representations
        #for model_name in self.model_dict:
        #    self.model_dict[model_name].eval()

        if spec_rep is None:
            spec_rep = self.model_dict[self.spec_flare_enc_name](spec_batch)
        if mol_rep_padded is None:
            if mol_rep is None:
                mol_rep = self.model_dict[self.mol_flare_enc_name](mol_batch)
            mol_rep_padded = torch.split(mol_rep, tuple(mol_batch.dgl_batch.batch_num_nodes().cpu().numpy().tolist()))
            mol_rep_padded = pad_sequence(mol_rep_padded, batch_first=True)


        ################################

        """
        with open('data/msgym/splits/spec_tanimoto_high_shuffle_pairs/mol_reps.pkl', 'rb') as f:
            mol_to_rep = pickle.load(f)

        smile = mol_batch.smiles[0]
        num_atoms = mol_batch.dgl_batch.batch_num_nodes()[0]
        a = mol_to_rep[smile]
        b = mol_rep[:num_atoms]

        a = a[np.all(a != 0, axis=-1)]
        a = torch.tensor(a).to(self.device)

        print(a)
        print(b)

        #print(torch.linalg.norm(b-a))
        exit()
        """
        """
        with open('data/msgym/splits/spec_tanimoto_high_shuffle_pairs/spec_reps.pkl', 'rb') as f:
            spec_to_rep = pickle.load(f)

        spec_pad = spec_batch.intensity == AbstractFlareMCSModel.PAD
        spec_pad = spec_pad[0]

        spec_id = spec_batch.spec_id[0]


        a = spec_rep[0][~spec_pad]
        b = spec_to_rep[spec_id]
        b = b[np.all(b != -5, axis=-1)]
        
        print(a)
        print(b)

        #print(torch.sum(~spec_pad))
        #print(np.sum(np.all(b != -5, axis=-1)))

        exit()
        """
        ################################

        spec_pad = spec_batch.intensity == AbstractFlareMCSModel.PAD
        #mol_pad = pad_sequence([torch.ones(size).to(torch.bool) for size in mol_batch.dgl_batch.batch_num_nodes()], batch_first=True, padding_value=False).to(self.device)
        mol_pad = torch.arange(max(mol_batch.dgl_batch.batch_num_nodes())).unsqueeze(0) < torch.tensor([size for size in mol_batch.dgl_batch.batch_num_nodes()]).unsqueeze(1)
        mol_pad = mol_pad.to(self.device)
        mol_pad = ~mol_pad



        norm_spec = torch.nn.functional.normalize(spec_rep, dim=-1) # get norm and applies it
        norm_mol = torch.nn.functional.normalize(mol_rep_padded, dim=-1)


        sim = self.get_score(norm_spec, norm_mol)

        #zero out padding entries, broad cast along other axis and apply zeroing for each modality along matrix
        sim[spec_pad] = 0
        sim = sim.transpose(1,2)
        sim[mol_pad] = 0
        sim = sim.transpose(1,2)

        peak_counts = torch.sum(~spec_pad, dim=1).to(torch.int)
        atom_counts = torch.sum(~mol_pad, dim=1).to(torch.int)

        #sim[torch.arange(sim.shape[1]).unsqueeze(0).repeat(sim.shape[0], 1).to(self.device) >= peak_counts.unsqueeze(1)] = float('-inf')

        #max_atom_count = max(mol_batch.dgl_batch.batch_num_nodes().cpu().numpy().tolist())
        #max_peak_count = torch.max(peak_counts)


        return sim, peak_counts, atom_counts, spec_rep, mol_rep_padded
        

class PeakwiseFlareMCSModel(AbstractFlareMCSModel):
    # get spec_id and smiles -> get all atom representations   
    # calculate weighted sums and then concat into all the graphs

    # path_flare_pair_scores is peaks -> atom scores

    PAD = -1

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, path_flare_pair_scores, dim_peak, dim_proj, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78):
        super(PeakwiseFlareMCSModel, self).__init__(path_flare_pair_scores, model_dict, device, spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=score_dim)
        
        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name

        self.model_dict = model_dict

        self.proj = torch.nn.Linear(dim_peak*2, dim_proj)


    def get_weighted_sum(self, batch_flare_scores, spec_rep, atom_counts):
        # spec_rep : B_batch x N_peaks x D_dim
        """
        if self.spec_flare_enc is not None:
            pad_wt, peak_counts, atom_counts = self.get_batch_flare_scores_from_model(spec_ids, smile_list)

        else:
            pad_wt, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(spec_ids, smile_list)
        """

        # [multiply] -> { B x N_peaks x A } * {B x N_peaks x D}

        weighted_prod = batch_flare_scores.unsqueeze(-1) * spec_rep.unsqueeze(2)
        
        # [sum] -> B x A x D
        weighted_sum = torch.sum(weighted_prod, dim=1)

        # [mask] -> A x D
        mask = torch.arange(weighted_sum.shape[1]).unsqueeze(0).repeat(spec_rep.shape[0], 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        res = weighted_sum[mask]
        return res

    def forward(self, batch):
        smile_list = batch.ref_mol_batch.smiles        

        query_spec_ids = batch.query_spec_batch.spec_id
        ref_spec_ids = batch.ref_spec_batch.spec_id

        if self.spec_flare_enc_name is None and self.mol_flare_enc_name is None:
            query_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
            ref_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
        else:
            query_batch_flare_scores, peak_counts, atom_counts, _, flare_mol_rep_padded = self.get_batch_flare_scores_from_model(batch.query_spec_batch, batch.ref_mol_batch)
            ref_batch_flare_scores, peak_counts, atom_counts, _, _ = self.get_batch_flare_scores_from_model(batch.ref_spec_batch, batch.ref_mol_batch, mol_rep_padded=flare_mol_rep_padded)

        if self.peak_mol_enc_name is not None:
            query_gnn_peak_emb = self.get_peak_gnn_emb(query_batch_flare_scores, batch.ref_mol_batch, atom_counts)
            ref_gnn_peak_emb = self.get_peak_gnn_emb(ref_batch_flare_scores, batch.ref_mol_batch, atom_counts)

            batch.query_spec_batch.extra_peak_features = query_gnn_peak_emb
            batch.ref_spec_batch.extra_peak_features = ref_gnn_peak_emb

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch)

        batch.query_spec_batch.extra_peak_features = None
        batch.ref_spec_batch.extra_peak_features = None


        ####################################
        """
        query_batch_flare_scores = query_batch_flare_scores.detach()
        ref_batch_flare_scores = ref_batch_flare_scores.detach()

        true_query_batch_flare_scores, _, _ = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
        true_ref_batch_flare_scores, _, _ = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
        print(true_query_batch_flare_scores)
        print(query_batch_flare_scores)
        print(true_query_batch_flare_scores - query_batch_flare_scores)
        print('========================')
        print(true_ref_batch_flare_scores)
        print(ref_batch_flare_scores)
        print(true_ref_batch_flare_scores - ref_batch_flare_scores)
        exit()
        """
        ####################################

        query_batch_flare_scores = self.norm_batch_flare_scores_prob(query_batch_flare_scores, peak_counts)
        ref_batch_flare_scores = self.norm_batch_flare_scores_prob(ref_batch_flare_scores, peak_counts)
        #query_batch_flare_scores = torch.exp(query_batch_flare_scores) / torch.sum(torch.exp(query_batch_flare_scores), dim=1, keepdim=True)
        #ref_batch_flare_scores = torch.exp(ref_batch_flare_scores) / torch.sum(torch.exp(ref_batch_flare_scores), dim=1, keepdim=True)

        atom_rep_with_query_emb = self.get_weighted_sum(query_batch_flare_scores, query_spec_rep, atom_counts)
        atom_rep_with_ref_emb = self.get_weighted_sum(ref_batch_flare_scores, ref_spec_rep, atom_counts)

        #atom_rep = atom_rep_with_query_emb - atom_rep_with_ref_emb
        atom_rep = torch.cat([atom_rep_with_query_emb, atom_rep_with_ref_emb], dim=1)

        atom_rep = self.proj(atom_rep)

        batch.ref_mol_batch.extra_node_features = atom_rep

        #batch.ref_mol_batch.dgl_batch.ndata['h'] = torch.cat([
        #    batch.ref_mol_batch.dgl_batch.ndata['h'],
        #    atom_rep
        #], dim=1)
        
        node_reps = self.model_dict[self.mol_enc_name](batch.ref_mol_batch)
        node_liklihood = self.model_dict[self.mlp_pred_name](node_reps)

        return node_liklihood

class FeaturizedPeakwiseFlareMCSModel(AbstractFlareMCSModel): # same as PeakwiseFlareMCSModel but use cross attention between peaks to atoms featurized on FLARE scores
    pass

class FlareAttentionMCSModel(AbstractFlareMCSModel):
    PAD = -1

    def __init__(self, spec_pipeline_name, mol_enc_name, mol_dec_name, mlp_pred_name, path_flare_pair_scores, dim_peak, dim_atom, nhead, dropout, model_dict, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78):
        super(FlareAttentionMCSModel, self).__init__(path_flare_pair_scores, model_dict, device, spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=score_dim)
        
        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mol_dec_name = mol_dec_name
        self.mlp_pred_name = mlp_pred_name

        self.attn_ref = torch.nn.MultiheadAttention(dim_atom, nhead, kdim=dim_peak*2, vdim=dim_peak*2, dropout=dropout, batch_first=True)
        self.attn_query = torch.nn.MultiheadAttention(dim_atom, nhead, kdim=dim_peak*2, vdim=dim_peak*2, dropout=dropout, batch_first=True)

        self.proj = torch.nn.Linear(2*dim_atom, dim_atom)
        self.score_mlp = torch.nn.Sequential(
            torch.nn.Linear(1, dim_peak),
            torch.nn.ReLU(),
            torch.nn.Linear(dim_peak, dim_peak),
            torch.nn.ReLU()
        )


    def get_cross_attn(self, batch_flare_scores, spec_rep, spec_pad, atom_reps, atom_batch_sizes, atom_counts, is_ref=False):
        flare_score_emb = batch_flare_scores.transpose(1, 2).unsqueeze(-1)
        flare_score_emb = self.score_mlp(flare_score_emb)

        spec_emb = spec_rep.unsqueeze(1).repeat( (1, flare_score_emb.shape[1], 1, 1) )
        spec_pad = spec_pad.unsqueeze(1).repeat( (1, flare_score_emb.shape[1], 1) )

        peak_reps = torch.cat([spec_emb, flare_score_emb], dim=-1)
        atom_reps = torch.split(atom_reps, tuple(atom_batch_sizes.cpu().numpy().tolist()))
        atom_reps = pad_sequence(atom_reps, batch_first=True).unsqueeze(2) # B x A x 1 x D

        B_batch_size = atom_reps.shape[0]
        A_num_atoms = atom_reps.shape[1]
        P_num_peaks = peak_reps.shape[2]

        peak_reps = peak_reps.reshape((-1, P_num_peaks, peak_reps.shape[-1]))
        atom_reps = atom_reps.reshape((-1, 1, atom_reps.shape[-1]))
        spec_pad = spec_pad.reshape((-1, P_num_peaks))
        
        if is_ref:
            attn_atom_rep, _ = self.attn_ref(atom_reps, peak_reps, peak_reps, key_padding_mask=spec_pad)
        else:
            attn_atom_rep, _ = self.attn_query(atom_reps, peak_reps, peak_reps, key_padding_mask=spec_pad)

        attn_atom_rep = attn_atom_rep.reshape((B_batch_size, A_num_atoms, -1))
        
        mask = torch.arange(A_num_atoms).unsqueeze(0).repeat(B_batch_size, 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        return attn_atom_rep[mask]

    """
    def get_cross_attn(self, spec_rep, spec_pad, atom_reps, atom_batch_sizes, spec_ids, smile_list, is_ref=False):
        # B x A x P x d -> B x A x 1 x d   => B x A x 1 x d =(mask)=> A_total x 1 x d => A_total x d
        # (FLARE scores)   ( atom reps)

        pad_wt = [ self.spec_atom_scores[(spec_id, smile)] for spec_id, smile in zip(spec_ids, smile_list)]
        pad_wt = [ torch.tensor(score_mat).to(self.device) for score_mat in pad_wt]
        peak_counts = torch.tensor([ score_mat.shape[0] for score_mat in pad_wt ]).to(self.device)
        atom_counts = torch.tensor([ score_mat.shape[1] for score_mat in pad_wt ]).to(self.device)
        max_peak_count = torch.max(peak_counts)
        pad_wt = [torch.nn.functional.pad(score_mat, (0, 0, 0, max_peak_count - score_mat.shape[0])) for score_mat in pad_wt]

        pad_wt = [score_mat.T for score_mat in pad_wt]

        pad_wt = pad_sequence(pad_wt, batch_first=True) # [B x A x N_peaks]
        flare_score_emb = self.score_mlp(pad_wt.unsqueeze(-1)) # [B x A x P x d]
        spec_emb = spec_rep.unsqueeze(1).repeat( (1, flare_score_emb.shape[1], 1, 1) )
        spec_pad = spec_pad.unsqueeze(1).repeat( (1, flare_score_emb.shape[1], 1) )

        peak_reps = torch.cat([spec_emb, flare_score_emb], dim=-1)
        atom_reps = torch.split(atom_reps, tuple(atom_batch_sizes.cpu().numpy().tolist()))
        atom_reps = pad_sequence(atom_reps, batch_first=True).unsqueeze(2) # B x A x 1 x D

        B_batch_size = atom_reps.shape[0]
        A_num_atoms = atom_reps.shape[1]
        P_num_peaks = peak_reps.shape[2]

        peak_reps = peak_reps.reshape((-1, P_num_peaks, peak_reps.shape[-1]))
        atom_reps = atom_reps.reshape((-1, 1, atom_reps.shape[-1]))
        spec_pad = spec_pad.reshape((-1, P_num_peaks))
        
        if is_ref:
            attn_atom_rep, _ = self.attn_ref(atom_reps, peak_reps, peak_reps, key_padding_mask=spec_pad)
        else:
            attn_atom_rep, _ = self.attn_query(atom_reps, peak_reps, peak_reps, key_padding_mask=spec_pad)

        attn_atom_rep = attn_atom_rep.reshape((B_batch_size, A_num_atoms, -1))
        
        mask = torch.arange(A_num_atoms).unsqueeze(0).repeat(B_batch_size, 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        return attn_atom_rep[mask]
    """

    def forward(self, batch):
        smile_list = batch.ref_mol_batch.smiles        

        query_spec_ids = batch.query_spec_batch.spec_id
        ref_spec_ids = batch.ref_spec_batch.spec_id

        node_reps = self.model_dict[self.mol_enc_name](batch.ref_mol_batch)
        
        pad_query = (batch.query_spec_batch.formulas == FlareAttentionMCSModel.PAD)
        pad_query = torch.all(pad_query, -1)
        pad_ref = (batch.ref_spec_batch.formulas == FlareAttentionMCSModel.PAD)
        pad_ref = torch.all(pad_ref, -1)

        if self.spec_flare_enc_name is None and self.mol_flare_enc_name is None:
            query_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
            ref_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
        else:
            query_batch_flare_scores, peak_counts, atom_counts, _, flare_mol_rep_padded = self.get_batch_flare_scores_from_model(batch.query_spec_batch, batch.ref_mol_batch)
            ref_batch_flare_scores, peak_counts, atom_counts, _, _ = self.get_batch_flare_scores_from_model(batch.ref_spec_batch, batch.ref_mol_batch, mol_rep_padded=flare_mol_rep_padded)

        if self.peak_mol_enc_name is not None:
            query_gnn_peak_emb = self.get_peak_gnn_emb(query_batch_flare_scores, batch.ref_mol_batch, atom_counts)
            ref_gnn_peak_emb = self.get_peak_gnn_emb(ref_batch_flare_scores, batch.ref_mol_batch, atom_counts)

            batch.query_spec_batch.extra_peak_features = query_gnn_peak_emb
            batch.ref_spec_batch.extra_peak_features = ref_gnn_peak_emb

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch)

        batch.query_spec_batch.extra_peak_features = None
        batch.ref_spec_batch.extra_peak_features = None

        #query_batch_flare_scores = self.norm_batch_flare_scores_prob(query_batch_flare_scores, peak_counts)
        #ref_batch_flare_scores = self.norm_batch_flare_scores_prob(ref_batch_flare_scores, peak_counts)
        #query_batch_flare_scores = torch.exp(query_batch_flare_scores) / torch.sum(torch.exp(query_batch_flare_scores), dim=1, keepdim=True)
        #ref_batch_flare_scores = torch.exp(ref_batch_flare_scores) / torch.sum(torch.exp(ref_batch_flare_scores), dim=1, keepdim=True)

        atom_rep_with_query_emb = self.get_cross_attn(query_batch_flare_scores, query_spec_rep, pad_query, node_reps, batch.ref_mol_batch.dgl_batch.batch_num_nodes(), atom_counts, is_ref=False)
        atom_rep_with_ref_emb = self.get_cross_attn(ref_batch_flare_scores, ref_spec_rep, pad_ref, node_reps, batch.ref_mol_batch.dgl_batch.batch_num_nodes(), atom_counts, is_ref=True)

        atom_rep = torch.cat([atom_rep_with_query_emb, atom_rep_with_ref_emb], dim=1)
        atom_rep = self.proj(atom_rep)
        node_reps = atom_rep
        
        #batch.ref_mol_batch.dgl_batch.ndata['h'] = atom_rep
        
        node_reps = self.model_dict[self.mol_dec_name](batch.ref_mol_batch, node_rep=node_reps)
        node_liklihood = self.model_dict[self.mlp_pred_name](node_reps)

        return node_liklihood

class DeconvolvePeakMCSModel(AbstractFlareMCSModel):

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, path_flare_pair_scores, dim_peak, model_dict, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78):

        super(DeconvolvePeakMCSModel, self).__init__(path_flare_pair_scores, model_dict, device, spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=score_dim)
    
        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name

        self.peak_prob_mlp = torch.nn.Sequential(
            torch.nn.Linear(dim_peak, dim_peak),
            torch.nn.ReLU(),
            torch.nn.Linear(dim_peak, 1),
            torch.nn.Sigmoid()
        )

     
    def convolve_peak_atom(self, batch_flare_scores, peak_probs, atom_counts):   
        # peak_probs : B x P x 1

        """
        pad_wt = [ self.spec_atom_scores[(spec_id, smile)] for spec_id, smile in zip(spec_ids, smile_list)]
        pad_wt = [ torch.tensor(score_mat).to(self.device) for score_mat in pad_wt]
        peak_counts = torch.tensor([ score_mat.shape[0] for score_mat in pad_wt ]).to(self.device)
        atom_counts = torch.tensor([ score_mat.shape[1] for score_mat in pad_wt ]).to(self.device)
        max_peak_count = torch.max(peak_counts)
        pad_wt = [torch.nn.functional.pad(score_mat, (0, 0, 0, max_peak_count - score_mat.shape[0])) for score_mat in pad_wt]

        pad_wt = [score_mat.T for score_mat in pad_wt]

        pad_wt = pad_sequence(pad_wt, batch_first=True) # [B x A x N_peaks]
        pad_wt = pad_wt.transpose(1,2) # [B x P x A]
        """
        
        atom_scores = batch_flare_scores * peak_probs # pad_wt already 0 at padded locations
        atom_scores = torch.sum(atom_scores, dim=1).unsqueeze(-1)

        mask = torch.arange(atom_scores.shape[1]).unsqueeze(0).repeat(atom_scores.shape[0], 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        res = atom_scores[mask]
        return res
        
    def forward(self, batch):
        smile_list = batch.ref_mol_batch.smiles        

        query_spec_ids = batch.query_spec_batch.spec_id
        ref_spec_ids = batch.ref_spec_batch.spec_id

        pad_query = (batch.query_spec_batch.formulas == FlareAttentionMCSModel.PAD)
        pad_query = torch.all(pad_query, -1)
        pad_ref = (batch.ref_spec_batch.formulas == FlareAttentionMCSModel.PAD)
        pad_ref = torch.all(pad_ref, -1)

        if self.spec_flare_enc_name is None and self.mol_flare_enc_name is None:
            query_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
            ref_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
        else:
            query_batch_flare_scores, peak_counts, atom_counts, _, flare_mol_rep_padded = self.get_batch_flare_scores_from_model(batch.query_spec_batch, batch.ref_mol_batch)
            ref_batch_flare_scores, peak_counts, atom_counts, _, _ = self.get_batch_flare_scores_from_model(batch.ref_spec_batch, batch.ref_mol_batch, mol_rep_padded=flare_mol_rep_padded)

        if self.peak_mol_enc_name is not None:
            query_gnn_peak_emb = self.get_peak_gnn_emb(query_batch_flare_scores, batch.ref_mol_batch, atom_counts)
            ref_gnn_peak_emb = self.get_peak_gnn_emb(ref_batch_flare_scores, batch.ref_mol_batch, atom_counts)

            batch.query_spec_batch.extra_peak_features = query_gnn_peak_emb
            batch.ref_spec_batch.extra_peak_features = ref_gnn_peak_emb

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch)

        batch.query_spec_batch.extra_peak_features = None
        batch.ref_spec_batch.extra_peak_features = None

        peak_prob_pred = self.peak_prob_mlp(query_spec_rep) 
        atom_scores = self.convolve_peak_atom(query_batch_flare_scores, peak_prob_pred, atom_counts)
           
        res = self.model_dict[self.mlp_pred_name](atom_scores)
        return res
