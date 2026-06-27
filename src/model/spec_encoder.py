import torch
import pickle
from src.model.encoder import MLP
from src.data.feature import get_from_batch
from types import SimpleNamespace

from src.data.feature import RepresentationFeature
from src.data.feature import FeatureGroup

class DreaMSEmbeddings(torch.nn.Module):

    def __init__(self, path_embeddings, device, pred_feature=None):
        super(DreaMSEmbeddings, self).__init__()

        if pred_feature is not None:
            pred_feature.dim = 1024

        if type(path_embeddings) != list:
            path_embeddings = [path_embeddings]

        self.spec_id_to_emb = {}

        for curr_path in path_embeddings:
            with open(curr_path, 'rb') as f:
                self.spec_id_to_emb = self.spec_id_to_emb | pickle.load(f)

        self.device = device
        self.pred_feature = pred_feature


    def _forward(self, spec_ids):
        reps = [torch.tensor(self.spec_id_to_emb[curr_spec_id]).reshape((1, -1)) for curr_spec_id in spec_ids]
        reps = torch.vstack(reps).to(self.device)
        return reps

    def forward(self, spec_batch, rep_dict=None):
        rep = self._forward(spec_batch.spec_id)

        if self.pred_feature is not None:
            rep_dict[self.pred_feature.name] = rep
        return rep

    def is_constructed(self):
        return True

    def finish_construction(self):
        pass

class FormulaTransformer(torch.nn.Module):
    """
    Get peak rep and pooling representation 
    """

    PAD = -1

    def __init__(self, spectra_feature, tokenization_dims, num_layers, d_model, nhead, ff_dim, dropout, use_pool=False, pred_feature=None):
        super(FormulaTransformer, self).__init__()

        if pred_feature is not None:
            pred_feature.dim = d_model

        self.spectra_feature = spectra_feature
        self.pred_feature = pred_feature
        self.hparam = SimpleNamespace(tokenization_dims=tokenization_dims, num_layers=num_layers, d_model=d_model, nhead=nhead, ff_dim=ff_dim, dropout=dropout, use_pool=use_pool)

        self.finished_construction = False
        if spectra_feature.is_complete():
            self.finish_construction()

    def _forward(self, spec, pad):
        spec_reps = self.formula_tokenizer(spec)

        if self.hparam.use_pool:
            cls_embed = self.cls_embed(torch.tensor(0).to(spec.device))
            spec_reps = torch.concat((cls_embed.repeat(spec.shape[0], 1).unsqueeze(1), spec_reps), dim=1)
            pad = torch.concat((torch.tensor(False).repeat(pad.shape[0],1).to(spec.device), pad), dim=1)

        spec_reps = self.transformer_encoder(spec_reps, src_key_padding_mask=pad)

        if self.hparam.use_pool:
            spec_reps = spec_reps[:, 0, :]
            
            #spec_reps = torch.sum(spec_reps * (~pad.unsqueeze(-1)), dim=1)
            #spec_reps = spec_reps / torch.sum(~pad , dim=1).unsqueeze(-1)

        return spec_reps

    def forward(self, spec_batch, rep_dict=None):
        feat_list = [
            get_from_batch(spec_batch.formulas, self.spectra_feature.formula_features, rep_dict),
            get_from_batch(spec_batch.mz, self.spectra_feature.mz_features, rep_dict),
            get_from_batch(spec_batch.intensity, self.spectra_feature.intensity_features, rep_dict)
        ]

        spec = torch.cat([f for f in feat_list if f is not None], dim=-1)
        pad = (spec == FormulaTransformer.PAD)
        pad = torch.all(pad, -1)

        rep = self._forward(spec, pad)
        if self.pred_feature is not None:
            rep_dict[self.pred_feature.name] = rep
        return rep

    def is_constructed(self):
        return self.finished_construction

    def finish_construction(self):
        if self.finished_construction:
            return

        form_in_dim = 0
        form_in_dim += 0 if self.spectra_feature.formula_features is None else self.spectra_feature.formula_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.mz_features is None else self.spectra_feature.mz_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.intensity_features is None else self.spectra_feature.intensity_features.get_dim()

        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=self.hparam.tokenization_dims+[self.hparam.d_model], dropout=self.hparam.dropout)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=self.hparam.d_model, nhead=self.hparam.nhead, dim_feedforward=self.hparam.ff_dim, dropout=self.hparam.dropout, batch_first=True)
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=self.hparam.num_layers)
        if self.hparam.use_pool:
            self.cls_embed = torch.nn.Embedding(1, self.hparam.d_model)

        self.finished_construction = True

class JointCrossAttentionFormulaTransformer(torch.nn.Module):
    PAD = -1

    def __init__(self, spectra_feature, tokenization_dims, num_layers, d_model, nhead, ff_dim, dropout, use_pool=False, pred_feature=None):
        super(JointCrossAttentionFormulaTransformer, self).__init__()


        if pred_feature is not None:
            assert type(pred_feature) == FeatureGroup 
            assert len(pred_feature.feat_list) == 2
            assert all(isinstance(f, RepresentationFeature) for f in pred_feature.feat_list)

            for f in pred_feature.feat_list:
                f.dim = d_model

        self.spectra_feature = spectra_feature
        self.pred_feature = pred_feature
        self.hparam = SimpleNamespace(tokenization_dims=tokenization_dims, num_layers=num_layers, d_model=d_model, nhead=nhead, ff_dim=ff_dim, dropout=dropout, use_pool=use_pool)

        self.finished_construction = False
        if spectra_feature.is_complete():
            self.finish_construction()

    def _forward(self, query_spec, ref_spec, pad_query, pad_ref):

        query_reps = self.formula_tokenizer(query_spec)
        ref_reps = self.formula_tokenizer(ref_spec)

        if self.hparam.use_pool:
            cls_embed = self.cls_embed(torch.tensor(0).to(query_spec.device)).unsqueeze(0)
            query_reps = torch.concat((cls_embed.repeat(query_spec.shape[0], 1).unsqueeze(1), query_reps), dim=1)
            pad_query = torch.concat((torch.tensor(False).repeat(pad_query.shape[0],1).to(query_spec.device), pad_query), dim=1)
            ref_reps = torch.concat((cls_embed.repeat(ref_spec.shape[0], 1).unsqueeze(1), ref_reps), dim=1)
            pad_ref = torch.concat((torch.tensor(False).repeat(pad_ref.shape[0],1).to(ref_spec.device), pad_ref), dim=1)

        for transf_layer, cross_attn_layer_q, cross_attn_layer_r, norm_cross in zip(self.encoder_layers, self.cross_attn_ref_query_layers, self.cross_attn_query_ref_layers, self.norm_cross):
            query_reps = transf_layer(query_reps, src_key_padding_mask=pad_query)
            ref_reps = transf_layer(ref_reps, src_key_padding_mask=pad_ref)

            residual_query = query_reps
            residual_ref = ref_reps

            query_reps_cross, _ = cross_attn_layer_q(query_reps, ref_reps, ref_reps, key_padding_mask=pad_ref)    
            query_reps_cross = norm_cross(residual_query + self.dropout(query_reps_cross))

            ref_reps_cross, _ = cross_attn_layer_r(ref_reps, query_reps, query_reps, key_padding_mask=pad_query)    
            ref_reps_cross = norm_cross(residual_ref + self.dropout(ref_reps_cross))

            query_reps = query_reps_cross
            ref_reps = ref_reps_cross

        if self.hparam.use_pool:
            query_reps = query_reps[:, 0, :]
            ref_reps = ref_reps[:, 0, :]

        return query_reps, ref_reps

    def forward(self, query_spec_batch, ref_spec_batch, rep_dict=None):

        query_feat_list = [
            get_from_batch(query_spec_batch.formulas, self.spectra_feature.formula_features, rep_dict),
            get_from_batch(query_spec_batch.mz, self.spectra_feature.mz_features, rep_dict),
            get_from_batch(query_spec_batch.intensity, self.spectra_feature.intensity_features, rep_dict)
        ]

        query_spec = torch.cat([f for f in query_feat_list if f is not None], dim=-1)

        ref_feat_list = [
            get_from_batch(ref_spec_batch.formulas, self.spectra_feature.formula_features, rep_dict),
            get_from_batch(ref_spec_batch.mz, self.spectra_feature.mz_features, rep_dict),
            get_from_batch(ref_spec_batch.intensity, self.spectra_feature.intensity_features, rep_dict)
        ]

        ref_spec = torch.cat([f for f in ref_feat_list if f is not None], dim=-1)

        pad_query = (query_spec == JointCrossAttentionFormulaTransformer.PAD)
        pad_query = torch.all(pad_query, -1)
        pad_ref = (ref_spec == JointCrossAttentionFormulaTransformer.PAD)
        pad_ref = torch.all(pad_ref, -1)

        query_reps, ref_reps = self._forward(query_spec, ref_spec, pad_query, pad_ref)
        if self.pred_feature is not None:
            rep_dict[self.pred_feature.feat_list[0].name] = query_reps
            rep_dict[self.pred_feature.feat_list[1].name] = ref_reps

        return query_reps, ref_reps

    def is_constructed(self):
        return self.finished_construction

    def finish_construction(self):
        if self.finished_construction:
            return
        
        form_in_dim = 0
        form_in_dim += 0 if self.spectra_feature.formula_features is None else self.spectra_feature.formula_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.mz_features is None else self.spectra_feature.mz_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.intensity_features is None else self.spectra_feature.intensity_features.get_dim()


        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=self.hparam.tokenization_dims+[self.hparam.d_model], dropout=self.hparam.dropout)
        
        self.encoder_layers = torch.nn.ModuleList([torch.nn.TransformerEncoderLayer(d_model=self.hparam.d_model, nhead=self.hparam.nhead, dim_feedforward=self.hparam.ff_dim, dropout=self.hparam.dropout, batch_first=True) for i in range(self.hparam.num_layers)])
        self.cross_attn_query_ref_layers = torch.nn.ModuleList([torch.nn.MultiheadAttention(self.hparam.d_model, self.hparam.nhead, dropout=self.hparam.dropout, batch_first=True) for i in range(self.hparam.num_layers)])
        self.cross_attn_ref_query_layers = torch.nn.ModuleList([torch.nn.MultiheadAttention(self.hparam.d_model, self.hparam.nhead, dropout=self.hparam.dropout, batch_first=True) for i in range(self.hparam.num_layers)])

        self.norm_cross = torch.nn.ModuleList([torch.nn.LayerNorm(self.hparam.d_model) for i in range(self.hparam.num_layers)])
        self.dropout = torch.nn.Dropout(self.hparam.dropout)
        if self.hparam.use_pool:
            self.cls_embed = torch.nn.Embedding(1, self.hparam.d_model)

        self.finished_construction = True

class FLARE_FormulaTransformer(torch.nn.Module):
    PAD = -1

    # mlp: formula_dims [512, 256, 512] , formula_dropout: 0.2
    # encoder: d_model=formula_dims[-1], formula_attn_heads: 4,   (ff: 2048, dropout=0.1)
    # encoder: formula_transformer_layers = 2

    def __init__(self, spectra_feature, tokenization_dims=[512, 256], d_model=512, formula_dropout=0.2, transformer_dropout=0.1, nhead=4, ff_dim=2048, num_layers=2, pred_feature=None):
        super(FLARE_FormulaTransformer, self).__init__()

        if pred_feature is not None:
            pred_feature.dim = d_model

        self.spectra_feature = spectra_feature
        self.pred_feature = pred_feature
        self.hparam = SimpleNamespace(tokenization_dims=tokenization_dims, num_layers=num_layers, d_model=d_model, nhead=nhead, ff_dim=ff_dim, formula_dropout=formula_dropout, transformer_dropout=transformer_dropout)

        self.finished_construction = False
        if spectra_feature.is_complete():
            self.finish_construction()

    def _forward(self, spec):
        pad = (spec == FLARE_FormulaTransformer.PAD)
        pad = torch.all(pad, -1)

        spec_reps = self.formula_tokenizer(spec)
        spec_reps = self.transformer_encoder(spec_reps, src_key_padding_mask=pad)

        return spec_reps

    def forward(self, spec_batch, rep_dict=None):
        feat_list = [
            get_from_batch(spec_batch.formulas, self.spectra_feature.formula_features, rep_dict),
            get_from_batch(spec_batch.mz, self.spectra_feature.mz_features, rep_dict),
            get_from_batch(spec_batch.intensity, self.spectra_feature.intensity_features, rep_dict)
        ]

        spec = torch.cat([f for f in feat_list if f is not None], dim=-1)

        rep = self._forward(spec)
        if self.pred_feature is not None:
            rep_dict[self.pred_feature.name] = rep
        return rep

    def load_pretrained(self, device, model_ckpt):
        pretrain_path = model_ckpt 
        state_dict = torch.load(pretrain_path, map_location=device)['state_dict']

        fix_state_dict = {}
        mlp_linear_layer_idx = [i for i,module in enumerate(self.formula_tokenizer.lin) if type(module) == torch.nn.Linear]

        for key in state_dict:
            if 'spec_enc_model.transformer.' == key[:len('spec_enc_model.transformer.')]:
                splits = key.split('.')
                splits = ['transformer_encoder'] + splits[2:]
                new_key = '.'.join(splits)
                fix_state_dict[new_key] = state_dict[key]
            if 'spec_enc_model.formulaEnc.' == key[:len('spec_enc_model.formulaEnc.')]:
                splits = key.split('.')
                splits = ['formula_tokenizer', 'lin'] + [str(mlp_linear_layer_idx[int(splits[3])])]  + splits[4:]
                new_key = '.'.join(splits)
                fix_state_dict[new_key] = state_dict[key]
                
        self.load_state_dict(fix_state_dict, strict=True)

    def is_constructed(self):
        return self.finished_construction

    def finish_construction(self):
        if self.finished_construction:
            return
        
        form_in_dim = 0
        form_in_dim += 0 if self.spectra_feature.formula_features is None else self.spectra_feature.formula_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.mz_features is None else self.spectra_feature.mz_features.get_dim()
        form_in_dim += 0 if self.spectra_feature.intensity_features is None else self.spectra_feature.intensity_features.get_dim()

        if self.spectra_feature.mz_features is not None:
            raise Warning('FLARE_FormulaTransformer in publication does not use mz_features, are you sure you want to pass m/z features to this model?')

        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=self.hparam.tokenization_dims+[self.hparam.d_model], dropout=self.hparam.formula_dropout)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=self.hparam.d_model, nhead=self.hparam.nhead, dim_feedforward=self.hparam.ff_dim, dropout=self.hparam.transformer_dropout, batch_first=True)
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=self.hparam.num_layers)

        self.finished_construction = True
