import torch
from torch.nn.utils.rnn import pad_sequence
import pickle
from src.data.feature import FeatureGroup, RepresentationFeature

import numpy as np

class ParallelMolPipeline(torch.nn.Module):

    def __init__(self, mol_enc_name, model_dict, pred_feature):
        super(ParallelMolPipeline, self).__init__()

        self.mol_enc_name = mol_enc_name
        self.model_dict = model_dict
        self.pred_feature = pred_feature

        assert type(pred_feature) == FeatureGroup
        assert len(pred_feature.feat_list) == 2
        assert all(isinstance(f, RepresentationFeature) for f in pred_feature.feat_list)

    def forward(self, batch, rep_dict=None):
        query_mol_rep = self.model_dict[self.mol_enc_name](batch.query_mol_batch)
        ref_mol_rep = self.model_dict[self.mol_enc_name](batch.ref_mol_batch)

        if self.pred_feature is not None:
            rep_dict[self.pred_feature.feat_list[0].name] = query_mol_rep
            rep_dict[self.pred_feature.feat_list[1].name] = ref_mol_rep

        return query_mol_rep, ref_mol_rep

class JointMolPipeline(torch.nn.Module):
    def __init__(self, mol_enc_name, model_dict, pred_feature):
        super(JointMolPipeline, self).__init__()

        self.mol_enc_name = mol_enc_name
        self.model_dict = model_dict
        self.pred_feature = pred_feature

        assert type(pred_feature) == FeatureGroup
        assert len(pred_feature.feat_list) == 2
        assert all(isinstance(f, RepresentationFeature) for f in pred_feature.feat_list)

    def forward(self, batch, rep_dict=None):
        query_mol_rep, ref_mol_rep = self.model_dict[self.mol_enc_name](batch.query_mol_batch, batch.ref_mol_batch)

        if self.pred_feature is not None:
            rep_dict[self.pred_feature.feat_list[0].name] = query_mol_rep
            rep_dict[self.pred_feature.feat_list[1].name] = ref_mol_rep

        return query_mol_rep, ref_mol_rep

class MCSMolModel(torch.nn.Module):

    def __init__(self, mol_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, joint_mol_rep_feature):
        super(MCSMolModel, self).__init__()

        self.mol_pipeline_name = mol_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name
        self.model_dict = model_dict
        self.joint_mol_rep_feature = joint_mol_rep_feature
        joint_mol_rep_feature.dim = model_dict[mol_pipeline_name].pred_feature.get_dim()

    def forward(self, batch, rep_dict=None):
        query_mol_rep, ref_mol_rep = self.model_dict[self.mol_pipeline_name](batch, rep_dict)

        delta_rep = torch.cat([ref_mol_rep, query_mol_rep], dim=1)
        rep_dict[self.joint_mol_rep_feature.name] = delta_rep

        node_reps = self.model_dict[self.mol_enc_name](batch.ref_mol_batch, graph_rep=delta_rep)
        node_liklihood = self.model_dict[self.mlp_pred_name](node_reps)

        return node_liklihood

class ParallelSpectraPipeline(torch.nn.Module): # runs same spectra encoder on each spectra in pair of spectra indendently

    def __init__(self, input_spectra_feature, spec_enc_name, model_dict, pred_feature=None):
        super(ParallelSpectraPipeline, self).__init__()

        assert type(input_spectra_feature) == FeatureGroup 
        assert len(input_spectra_feature.feat_list) == 2
        assert all(isinstance(f, RepresentationFeature) for f in input_spectra_feature.feat_list)

        if pred_feature is not None:
            assert type(pred_feature) == FeatureGroup 
            assert len(pred_feature.feat_list) == 2
            assert all(isinstance(f, RepresentationFeature) for f in pred_feature.feat_list)

            pred_feature.feat_list[0].dim = input_spectra_feature.feat_list[0].dim
            pred_feature.feat_list[1].dim = input_spectra_feature.feat_list[1].dim

            

        self.spec_enc_name = spec_enc_name
        self.model_dict = model_dict
        self.pair_spectra_feature = input_spectra_feature
        self.pred_feature = pred_feature

        self.finished_construction = True
        self.finish_construction()

    def forward(self, batch, rep_dict=None):
        query_spec_rep = self.model_dict[self.spec_enc_name](batch.query_spec_batch, {})
        ref_spec_rep = self.model_dict[self.spec_enc_name](batch.ref_spec_batch, {})

        if self.pred_feature is not None:
            rep_dict[self.pred_feature.feat_list[0].name] = query_spec_rep
            rep_dict[self.pred_feature.feat_list[1].name] = ref_spec_rep

        return query_spec_rep, ref_spec_rep

    def finish_construction(self):
        if self.finished_construction:
            return

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction


class JointSpectraPipeline(torch.nn.Module): # runs a pair of spectra through a joint model to get new representtation fo each spectra (where the joint spectra encoder each spectra can cross communciate to better produce spectra rep of each each spectra in the pair)
    def __init__(self, input_spectra_feature, spec_enc_name, model_dict, pred_feature=None):
        super(JointSpectraPipeline, self).__init__()

        assert type(input_spectra_feature) == FeatureGroup 
        assert len(input_spectra_feature.feat_list) == 2
        assert all(isinstance(f, RepresentationFeature) for f in input_spectra_feature.feat_list)

        if pred_feature is not None:
            assert type(pred_feature) == FeatureGroup 
            assert len(pred_feature.feat_list) == 2
            assert all(isinstance(f, RepresentationFeature) for f in pred_feature.feat_list)

            pred_feature.feat_list[0].dim = input_spectra_feature.feat_list[0].dim
            pred_feature.feat_list[1].dim = input_spectra_feature.feat_list[1].dim

        self.spec_enc_name = spec_enc_name
        self.model_dict = model_dict
        self.input_spectra_feature = input_spectra_feature
        self.pred_feature = pred_feature

        self.finished_construction = True
        self.finish_construction()

    def forward(self, batch, rep_dict=None):
        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_enc_name](batch.query_spec_batch, batch.ref_spec_batch, {})

        if self.pred_feature is not None:
            rep_dict[self.pred_feature.feat_list[0].name] = query_spec_rep
            rep_dict[self.pred_feature.feat_list[1].name] = ref_spec_rep

        return query_spec_rep, ref_spec_rep

    def finish_construction(self):
        if self.finished_construction:
            return

        self.finished_construction = True

    def is_constructed(self):
        return self.finished_construction

class MCSModel(torch.nn.Module):
    PRED_NODE = True

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, joint_spec_rep_feature, mlp_pred_k_name=None):
        super(MCSModel, self).__init__()

        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name
        self.model_dict = model_dict
        self.joint_spec_rep_feature = joint_spec_rep_feature
        joint_spec_rep_feature.dim = model_dict[spec_pipeline_name].pred_feature.feat_list[0].get_dim() * 2

        self.mlp_pred_k_name = mlp_pred_k_name

        self.model_dict[self.spec_pipeline_name].finish_construction()
        self.model_dict[self.mol_enc_name].finish_construction()
        self.model_dict[self.mlp_pred_name].finish_construction()
        if mlp_pred_k_name is not None:
            self.model_dict[self.mlp_pred_k_name].finish_construction()

    def forward(self, batch, rep_dict=None):

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch, rep_dict)

        #delta_rep = ref_spec_rep - query_spec_rep
        delta_rep = torch.cat([ref_spec_rep, query_spec_rep], dim=1)
        rep_dict[self.joint_spec_rep_feature.name] = delta_rep

        self.model_dict[self.mol_enc_name](batch.ref_mol_batch, rep_dict=rep_dict)
        node_likelihood = self.model_dict[self.mlp_pred_name](batch, rep_dict=rep_dict)

        if self.mlp_pred_k_name is not None:
            k_likelihood = self.model_dict[self.mlp_pred_k_name](batch, rep_dict=rep_dict)

            return node_likelihood, k_likelihood
        else:
            return node_likelihood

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

        sim = torch.matmul(norm_spec, norm_mol.transpose(1,2))
        return sim

    def get_batch_flare_scores_from_model(self, spec_batch, mol_batch, spec_rep=None, mol_rep=None, mol_rep_padded=None, rep_dict=None):
        # when spec_rep/mol_rep is given, will not re-calculate and use pre-calculated atom/peak representations
        #for model_name in self.model_dict:
        #    self.model_dict[model_name].eval()

        if spec_rep is None:
            spec_rep = self.model_dict[self.spec_flare_enc_name](spec_batch, rep_dict)
        if mol_rep_padded is None:
            if mol_rep is None:
                mol_rep = self.model_dict[self.mol_flare_enc_name](mol_batch, rep_dict)
            mol_rep_padded = torch.split(mol_rep, tuple(mol_batch.dgl_batch.batch_num_nodes().cpu().numpy().tolist()))
            mol_rep_padded = pad_sequence(mol_rep_padded, batch_first=True)

        spec_pad = spec_batch.intensity.squeeze(-1) == AbstractFlareMCSModel.PAD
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

        return sim, peak_counts, atom_counts, spec_rep, mol_rep_padded
        

class PeakwiseFlareMCSModel(AbstractFlareMCSModel):
    PRED_NODE = True
    # get spec_id and smiles -> get all atom representations   
    # calculate weighted sums and then concat into all the graphs

    # path_flare_pair_scores is peaks -> atom scores

    PAD = -1

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, path_flare_pair_scores, dim_proj, node_flare_score_feat, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78, mlp_pred_k_name=None):
        super(PeakwiseFlareMCSModel, self).__init__(path_flare_pair_scores, model_dict, device, spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=score_dim)
        
        self.spec_pipeline_name = spec_pipeline_name
        self.mol_enc_name = mol_enc_name
        self.mlp_pred_name = mlp_pred_name
        self.spec_flare_enc_name = spec_flare_enc_name
        self.mol_flare_enc_name = mol_flare_enc_name

        self.mlp_pred_k_name = mlp_pred_k_name

        self.model_dict = model_dict

        self.node_flare_score_feat = node_flare_score_feat
        node_flare_score_feat.dim = dim_proj

        dim_peak_pair = model_dict[spec_pipeline_name].pred_feature.get_dim()
        self.proj = torch.nn.Linear(dim_peak_pair, dim_proj)

        self.model_dict[self.spec_pipeline_name].finish_construction()
        self.model_dict[self.mol_enc_name].finish_construction()
        if mlp_pred_k_name is not None:
            self.model_dict[self.mlp_pred_k_name].finish_construction()
        self.model_dict[self.mlp_pred_name].finish_construction()

        if self.spec_flare_enc_name is not None:
            self.model_dict[self.spec_flare_enc_name].finish_construction()
            self.model_dict[self.mol_flare_enc_name].finish_construction()

    def get_weighted_sum(self, batch_flare_scores, spec_rep, atom_counts):
        # spec_rep : B_batch x N_peaks x D_dim

        # [multiply] -> { B x N_peaks x A } * {B x N_peaks x D}
        weighted_prod = batch_flare_scores.unsqueeze(-1) * spec_rep.unsqueeze(2)
        
        # [sum] -> B x A x D
        weighted_sum = torch.sum(weighted_prod, dim=1)

        # [mask] -> A x D
        mask = torch.arange(weighted_sum.shape[1]).unsqueeze(0).repeat(spec_rep.shape[0], 1).to(self.device)
        mask = mask < atom_counts.reshape((-1, 1))

        res = weighted_sum[mask]
        return res

    def forward(self, batch, rep_dict=None):
        smile_list = batch.ref_mol_batch.smiles        

        query_spec_ids = batch.query_spec_batch.spec_id
        ref_spec_ids = batch.ref_spec_batch.spec_id

        if self.spec_flare_enc_name is None and self.mol_flare_enc_name is None:
            query_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
            ref_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
        else:
            query_batch_flare_scores, peak_counts, atom_counts, _, flare_mol_rep_padded = self.get_batch_flare_scores_from_model(batch.query_spec_batch, batch.ref_mol_batch, rep_dict=rep_dict)
            ref_batch_flare_scores, peak_counts, atom_counts, _, _ = self.get_batch_flare_scores_from_model(batch.ref_spec_batch, batch.ref_mol_batch, mol_rep_padded=flare_mol_rep_padded, rep_dict=rep_dict)

        query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch, rep_dict)

        query_batch_flare_scores = self.norm_batch_flare_scores_prob(query_batch_flare_scores, peak_counts)
        ref_batch_flare_scores = self.norm_batch_flare_scores_prob(ref_batch_flare_scores, peak_counts)

        atom_rep_with_query_emb = self.get_weighted_sum(query_batch_flare_scores, query_spec_rep, atom_counts)
        atom_rep_with_ref_emb = self.get_weighted_sum(ref_batch_flare_scores, ref_spec_rep, atom_counts)

        atom_rep = torch.cat([atom_rep_with_query_emb, atom_rep_with_ref_emb], dim=1)
        atom_rep = self.proj(atom_rep)

        rep_dict[self.node_flare_score_feat.name] = atom_rep
        
        self.model_dict[self.mol_enc_name](batch.ref_mol_batch, rep_dict)
        if self.mlp_pred_k_name is not None:
            k_likelihood = self.model_dict[self.mlp_pred_k_name](batch, rep_dict=rep_dict)

        node_likelihood = self.model_dict[self.mlp_pred_name](batch, rep_dict)

        if self.mlp_pred_k_name is not None:
            return node_likelihood, k_likelihood
        else:
            return node_likelihood

class PeakwiseFlareMCSFreezeModel(PeakwiseFlareMCSModel):
    PRED_NODE = False

    def __init__(self, spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, path_flare_pair_scores, dim_proj, node_flare_score_feat, device, spec_flare_enc_name=None, mol_flare_enc_name=None, peak_mol_enc_name=None, score_dim=78, mlp_pred_k_name=None):
        super(PeakwiseFlareMCSFreezeModel, self).__init__(spec_pipeline_name, mol_enc_name, mlp_pred_name, model_dict, path_flare_pair_scores, dim_proj, node_flare_score_feat, device, spec_flare_enc_name, mol_flare_enc_name, peak_mol_enc_name, score_dim, mlp_pred_k_name)

        self.frozen_reps = {}

        self.graph_rep_name = self.model_dict[self.mlp_pred_k_name].input_feature.name

        for curr_model in [
            self.model_dict[self.spec_pipeline_name],
            self.model_dict[self.mol_enc_name],
            self.model_dict[self.mlp_pred_name],
            self.model_dict[self.spec_flare_enc_name],
            self.model_dict[self.mol_flare_enc_name]
        ]:
            for param in curr_model.parameters():
                param.requires_grad = False

    def forward(self, batch, rep_dict=None):
        smile_list = batch.ref_mol_batch.smiles        

        query_spec_ids = batch.query_spec_batch.spec_id
        ref_spec_ids = batch.ref_spec_batch.spec_id

        """
        for curr_model in [
            self.model_dict[self.spec_pipeline_name],
            self.model_dict[self.mol_enc_name],
            self.model_dict[self.mlp_pred_name],
            self.model_dict[self.spec_flare_enc_name],
            self.model_dict[self.mol_flare_enc_name]
        ]:
            curr_model.eval()
        """

        if False: # np.all([(ref_spec_ids[i], query_spec_ids[i]) in self.frozen_reps for i in range(len(ref_spec_ids))]):
            print('entered')
            reps = torch.cat([self.frozen_reps[(i,j)] for i,j in zip(ref_spec_ids, query_spec_ids)], dim=0)
        else:
            if self.spec_flare_enc_name is None and self.mol_flare_enc_name is None:
                query_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(query_spec_ids, smile_list)
                ref_batch_flare_scores, peak_counts, atom_counts = self.get_batch_flare_scores_from_file(ref_spec_ids, smile_list)
            else:
                query_batch_flare_scores, peak_counts, atom_counts, _, flare_mol_rep_padded = self.get_batch_flare_scores_from_model(batch.query_spec_batch, batch.ref_mol_batch, rep_dict=rep_dict)
                ref_batch_flare_scores, peak_counts, atom_counts, _, _ = self.get_batch_flare_scores_from_model(batch.ref_spec_batch, batch.ref_mol_batch, mol_rep_padded=flare_mol_rep_padded, rep_dict=rep_dict)

            query_spec_rep, ref_spec_rep = self.model_dict[self.spec_pipeline_name](batch, rep_dict)

            query_batch_flare_scores = self.norm_batch_flare_scores_prob(query_batch_flare_scores, peak_counts)
            ref_batch_flare_scores = self.norm_batch_flare_scores_prob(ref_batch_flare_scores, peak_counts)

            atom_rep_with_query_emb = self.get_weighted_sum(query_batch_flare_scores, query_spec_rep, atom_counts)
            atom_rep_with_ref_emb = self.get_weighted_sum(ref_batch_flare_scores, ref_spec_rep, atom_counts)

            atom_rep = torch.cat([atom_rep_with_query_emb, atom_rep_with_ref_emb], dim=1)
            atom_rep = self.proj(atom_rep)

            rep_dict[self.node_flare_score_feat.name] = atom_rep
            
            self.model_dict[self.mol_enc_name](batch.ref_mol_batch, rep_dict)

            reps = rep_dict[self.graph_rep_name]
            node_likelihood = self.model_dict[self.mlp_pred_name](batch, rep_dict)
            
            for i,(curr_ref_spec_id, curr_query_spec_id) in enumerate(zip(ref_spec_ids, query_spec_ids)):
                self.frozen_reps[(curr_ref_spec_id, curr_query_spec_id)] = rep_dict[self.graph_rep_name][i].unsqueeze(0).detach()

        reps = reps.detach()

        rep_dict[self.graph_rep_name] = reps
        k_likelihood = self.model_dict[self.mlp_pred_k_name](batch, rep_dict=rep_dict)

        return k_likelihood

    


        

        
