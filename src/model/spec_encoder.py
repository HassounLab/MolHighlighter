import torch
import pickle
from src.model.encoder import MLP

class DreaMSEmbeddings(torch.nn.Module):

    def __init__(self, path_embeddings, device):
        super(DreaMSEmbeddings, self).__init__()
        
        if type(path_embeddings) != list:
            path_embeddings = [path_embeddings]

        self.spec_id_to_emb = {}

        for curr_path in path_embeddings:
            with open(curr_path, 'rb') as f:
                self.spec_id_to_emb = self.spec_id_to_emb | pickle.load(f)

        self.device = device

    def _forward(self, spec_ids):
        reps = [torch.tensor(self.spec_id_to_emb[curr_spec_id]).reshape((1, -1)) for curr_spec_id in spec_ids]
        reps = torch.vstack(reps).to(self.device)
        return reps

    def forward(self, spec_batch):
        return self._forward(spec_batch.spec_id)

class FormulaTransformer(torch.nn.Module):
    """
    Get peak rep and pooling representation 
    """

    INTENSITY = 1
    PAD = -1

    def __init__(self, form_in_dim, tokenization_dims, num_layers, d_model, nhead, ff_dim, dropout, use_pool=False):
        super(FormulaTransformer, self).__init__()

        form_in_dim += FormulaTransformer.INTENSITY
        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=tokenization_dims+[d_model], dropout=dropout)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, dropout=dropout, batch_first=True)
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.use_pool = use_pool
        if use_pool:
            self.cls_embed = torch.nn.Embedding(1, d_model)

    def _forward(self, spec, pad):
        spec_reps = self.formula_tokenizer(spec)

        if self.use_pool:
            cls_embed = self.cls_embed(torch.tensor(0).to(spec.device))
            spec_reps = torch.concat((cls_embed.repeat(spec.shape[0], 1).unsqueeze(1), spec_reps), dim=1)
            pad = torch.concat((torch.tensor(False).repeat(pad.shape[0],1).to(spec.device), pad), dim=1)

        spec_reps = self.transformer_encoder(spec_reps, src_key_padding_mask=pad)

        if self.use_pool:
            spec_reps = spec_reps[:, 0, :]
            
            #spec_reps = torch.sum(spec_reps * (~pad.unsqueeze(-1)), dim=1)
            #spec_reps = spec_reps / torch.sum(~pad , dim=1).unsqueeze(-1)

        return spec_reps

    def forward(self, spec_batch):
        spec = torch.cat([spec_batch.formulas, spec_batch.intensity.unsqueeze(-1)], dim=-1)
        pad = (spec == FormulaTransformer.PAD)
        pad = torch.all(pad, -1)

        if spec_batch.extra_peak_features is not None:
            spec = torch.cat([spec, spec_batch.extra_peak_features], dim=-1)

        return self._forward(spec, pad)

class JointCrossAttentionFormulaTransformer(torch.nn.Module):
    INTENSITY = 1
    PAD = -1

    def __init__(self, form_in_dim, tokenization_dims, num_layers, d_model, nhead, ff_dim, dropout, use_pool=False):
        super(JointCrossAttentionFormulaTransformer, self).__init__()

        form_in_dim += FormulaTransformer.INTENSITY
        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=tokenization_dims+[d_model], dropout=dropout)
        
        self.encoder_layers = torch.nn.ModuleList([torch.nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, dropout=dropout, batch_first=True) for i in range(num_layers)])
        #self.cross_attn_query_ref_layers = torch.nn.ModuleList([torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for i in range(num_layers)])
        self.cross_attn_ref_query_layers = torch.nn.ModuleList([torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for i in range(num_layers)])

        self.norm = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(dropout)
        self.use_pool = use_pool
        if use_pool:
            self.cls_embed = torch.nn.Embedding(1, d_model)

    def _forward(self, query_spec, ref_spec, pad_query, pad_ref):

        query_reps = self.formula_tokenizer(query_spec)
        ref_reps = self.formula_tokenizer(ref_spec)

        if self.use_pool:
            cls_embed = self.cls_embed(torch.tensor(0).to(query_spec.device)).unsqueeze(0)
            query_reps = torch.concat((cls_embed.repeat(query_spec.shape[0], 1).unsqueeze(1), query_reps), dim=1)
            pad_query = torch.concat((torch.tensor(False).repeat(pad_query.shape[0],1).to(query_spec.device), pad_query), dim=1)
            ref_reps = torch.concat((cls_embed.repeat(ref_spec.shape[0], 1).unsqueeze(1), ref_reps), dim=1)
            pad_ref = torch.concat((torch.tensor(False).repeat(pad_ref.shape[0],1).to(ref_spec.device), pad_ref), dim=1)

        #for transf_layer, cross_attn_layer_q, cross_attn_layer_r in zip(self.encoder_layers, self.cross_attn_ref_query_layers, self.cross_attn_query_ref_layers):
        for transf_layer, cross_attn_layer_q in zip(self.encoder_layers, self.cross_attn_ref_query_layers):
            start_query_reps = query_reps
            start_ref_reps = ref_reps

            query_reps = transf_layer(query_reps, src_key_padding_mask=pad_query)
            ref_reps = transf_layer(ref_reps, src_key_padding_mask=pad_ref)

            residual_query_reps = query_reps
            query_reps, _ = cross_attn_layer_q(query_reps, start_ref_reps, start_ref_reps, key_padding_mask=pad_ref)    
            query_reps = self.norm(query_reps + self.dropout(residual_query_reps))

            #residual_ref_reps = ref_reps
            #ref_reps, _ = cross_attn_layer_r(ref_reps, start_query_reps, start_query_reps, key_padding_mask=pad_query)    
            #ref_reps = self.norm(ref_reps + self.dropout(residual_ref_reps))

        if self.use_pool:
            query_reps = query_reps[:, 0, :]
            ref_reps = ref_reps[:, 0, :]


            #query_reps = torch.sum(query_reps * (~pad_query.unsqueeze(-1)), dim=1 )
            #query_reps = query_reps / torch.sum(~pad_query, dim=1).unsqueeze(-1) 
            #ref_reps = torch.sum(ref_reps * (~pad_ref.unsqueeze(-1)), dim=1 )
            #ref_reps = ref_reps / torch.sum(~pad_ref, dim=1).unsqueeze(-1) 

        return query_reps, ref_reps

    def forward(self, query_spec_batch, ref_spec_batch):
        query_spec = torch.cat([query_spec_batch.formulas, query_spec_batch.intensity.unsqueeze(-1)], dim=-1)
        ref_spec = torch.cat([ref_spec_batch.formulas, ref_spec_batch.intensity.unsqueeze(-1)], dim=-1)

        pad_query = (query_spec == JointCrossAttentionFormulaTransformer.PAD)
        pad_query = torch.all(pad_query, -1)
        pad_ref = (ref_spec == JointCrossAttentionFormulaTransformer.PAD)
        pad_ref = torch.all(pad_ref, -1)

        if query_spec_batch.extra_peak_features is not None:
            query_spec = torch.cat([query_spec, query_spec_batch.extra_peak_features], dim=-1)
        if ref_spec_batch.extra_peak_features is not None:
            ref_spec = torch.cat([ref_spec, ref_spec_batch.extra_peak_features], dim=-1)

        return self._forward(query_spec, ref_spec, pad_query, pad_ref)
        

class FLARE_FormulaTransformer(torch.nn.Module):
    INTENSITY = 1
    PAD = -1

    # mlp: formula_dims [512, 256, 512] , formula_dropout: 0.2
    # encoder: d_model=formula_dims[-1], formula_attn_heads: 4,   (ff: 2048, dropout=0.1)
    # encoder: formula_transformer_layers = 2

    def __init__(self, form_in_dim=14, tokenization_dims=[512, 256], d_model=512, formula_dropout=0.2, transformer_dropout=0.1, nhead=4, ff_dim=2048, num_layers=2 ):
        super(FLARE_FormulaTransformer, self).__init__()

        form_in_dim += FLARE_FormulaTransformer.INTENSITY
        self.formula_tokenizer = MLP(in_dim=form_in_dim, hidden_dims=tokenization_dims+[d_model], dropout=formula_dropout)
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, dropout=transformer_dropout, batch_first=True)
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def _forward(self, spec):
        pad = (spec == FLARE_FormulaTransformer.PAD)
        pad = torch.all(pad, -1)

        spec_reps = self.formula_tokenizer(spec)
        spec_reps = self.transformer_encoder(spec_reps, src_key_padding_mask=pad)

        return spec_reps

    def forward(self, spec_batch):
        spec = torch.cat([spec_batch.flare_formulas, spec_batch.intensity.unsqueeze(-1)], dim=-1)
        return self._forward(spec)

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

        
