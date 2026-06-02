from src.model.mcs_pipeline import ParallelMolPipeline
from src.model.mcs_pipeline import JointMolPipeline
from src.model.mcs_pipeline import ParallelSpectraPipeline
from src.model.mcs_pipeline import JointSpectraPipeline
from src.model.mcs_pipeline import MCSMolModel
from src.model.mcs_pipeline import MCSModel
from src.model.mcs_pipeline import PeakwiseFlareMCSModel
from src.model.mcs_pipeline import FlareAttentionMCSModel
from src.model.mcs_pipeline import DeconvolvePeakMCSModel

from src.model.mol_encoder import GCNModel
from src.model.mol_encoder import FLARE_GCN
from src.model.graph_transformer import GraphTransformer

from src.model.spec_encoder import DreaMSEmbeddings
from src.model.dreams_enc import DreaMSFormula
from src.model.spec_encoder import FormulaTransformer
from src.model.spec_encoder import JointCrossAttentionFormulaTransformer
from src.model.spec_encoder import FLARE_FormulaTransformer

from src.model.mcs_predictor import NodeMLPPredictor

#mol_enc = GraphTransformer(n_layers=params['graph_transformer_n_layers'], input_dims={'node': 78, 'edge': 5, 'graph': 1024*2}, hidden_mlp_dims={'node': params['graph_transformer_node_proj_dim'], 'edge': params['graph_transformer_edge_proj_dim'], 'graph': params['graph_transformer_graph_proj_dim']},
#                           hidden_dims={'node_emb': params['graph_transformer_node_dim'], 'edge_emb': params['graph_transformer_edge_dim'], 'graph_emb': params['graph_transformer_graph_dim'], 'n_head': params['graph_transformer_n_heads'], 'node_ff': params['graph_transformer_node_ff_dim'], 'edge_ff': params['graph_transformer_edge_ff_dim'], 'graph_ff': params['graph_transformer_graph_ff_dim'] },
#                           output_dims={'node': params['graph_transformer_node_proj_dim'], 'edge': params['graph_transformer_edge_proj_dim'], 'graph': params['graph_transformer_graph_proj_dim']},
#                           act_fn_in = torch.nn.ReLU(), act_fn_out=torch.nn.ReLU(), device=params['device'], use_no_edge_attr=True)


class ModelLoader:
    def __init__(self, params):
        self.params = params
        self.model_dict = {}

        if params['dataset_name'] == 'msgym':
            self.node_feat_dim = 78
            self.form_feat_dim = 14
        elif params['dataset_name'] == 'ms2deepscore':
            self.node_feat_dim = 85
            self.form_feat_dim = 21
        else:
            raise Exception(f'Invalid dataset_name: {params["dataset_name"]}')

    def get_spec_model(self, model_type, spec_model_type):
        params = self.params

        if model_type == 'mcs':
            use_pool = True
        else:
            use_pool = False

        if params['use_peak_mol_score_enc']:
            form_in_dim = self.form_feat_dim + params['gnn_channels'][-1]

        else:
            form_in_dim = self.form_feat_dim

        if spec_model_type == 'freeze_dreams' and model_type == 'mcs':
            spec_enc_name = 'spec_enc'
            if spec_enc_name not in self.model_dict:
                if self.params['test_dreams_emb_path'] is not None:
                    spec_enc = DreaMSEmbeddings([params['dreams_emb_path'], params['test_dreams_emb_path']], params['device'])
                else:
                    spec_enc = DreaMSEmbeddings(params['dreams_emb_path'], params['device'])
                self.model_dict[spec_enc_name] = spec_enc
        elif spec_model_type == 'dreams_formula' and model_type == 'mcs':
            spec_enc_name = 'spec_enc'
            if spec_enc_name not in self.model_dict:
                spec_enc = DreaMSFormula(form_in_dim=form_in_dim, form_dims=params['dreams_form_dims'])
                spec_enc.load_pretrained('cpu', params['dreams_ckpt_path'])
                self.model_dict[spec_enc_name] = spec_enc
        elif spec_model_type == 'transformer_formula':
            spec_enc_name = 'spec_enc'
            if spec_enc_name not in self.model_dict:
                if params['use_spec_cross_attn']:
                    spec_enc = JointCrossAttentionFormulaTransformer(form_in_dim=form_in_dim, tokenization_dims=params['spec_form_dims'], num_layers=params['spec_transformer_nlayers'], d_model=params['spec_dmodel'], nhead=params['spec_nhead'], ff_dim=params['spec_transformer_ff'], dropout=params['dropout'], use_pool=use_pool)
                else:
                    spec_enc = FormulaTransformer(form_in_dim=form_in_dim, tokenization_dims=params['spec_form_dims'], num_layers=params['spec_transformer_nlayers'], d_model=params['spec_dmodel'], nhead=params['spec_nhead'], ff_dim=params['spec_transformer_ff'], dropout=params['dropout'], use_pool=use_pool)

                self.model_dict[spec_enc_name] = spec_enc
                
        elif spec_model_type == 'flare_formula' and model_type != 'mcs':
            spec_enc_name = 'flare_formula'
            if spec_enc_name not in self.model_dict:
                spec_enc = FLARE_FormulaTransformer()
                spec_enc.load_pretrained(params['device'], params['flare_ckpt_path'])
                self.model_dict[spec_enc_name] = spec_enc
        else:
            raise Exception(f'Invalid spec_model_type: {spec_model_type}')

        return spec_enc_name

    def get_mol_model(self, model_type, mol_model_type):
        params = self.params

        if model_type == 'mcs_mol':
            mol_model_name = 'mol_mol'
            if mol_model_name not in self.model_dict:
                mol_model = GCNModel(node_dim=self.node_feat_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], use_pool=True) 
                self.model_dict[mol_model_name] = mol_model
        else:
            raise Exception(f'Invalid model_type: {model_type}')

        return mol_model_name

    def get_spec_flare_score_model(self, model_type, spec_model_type):
        params = self.params

        if model_type in ['flare_aggregate', 'flare_score_attention', 'peak_deconvolve']:
            if spec_model_type == 'flare_formula':
                spec_enc_name = 'flare_formula'
                if spec_enc_name not in self.model_dict:
                    spec_enc = FLARE_FormulaTransformer(form_in_dim=self.form_feat_dim,formula_dropout=params['dropout'])
                    #spec_enc = FLARE_FormulaTransformer(formula_dropout=0.0)
                    spec_enc.load_pretrained(params['device'], params['flare_ckpt_path'])
                    self.model_dict[spec_enc_name] = spec_enc

            else:
                raise Exception(f'Invalid spec_model_type: {spec_model_type}')
        else:
            raise Exception(f'Invalid modle_type {model_type}')

        return spec_enc_name

    def get_mol_flare_score_model(self, model_type, mol_model_type):
        params = self.params

        if model_type in ['flare_aggregate', 'flare_score_attention', 'peak_deconvolve']:
            if mol_model_type == 'flare_gcn':
                mol_enc_name = 'flare_gcn'
                if mol_enc_name not in self.model_dict:
                    mol_enc = FLARE_GCN(node_dim=self.node_feat_dim, dropout=params['dropout'])
                    #mol_enc = FLARE_GCN(dropout=0.0)
                    mol_enc.load_pretrained(params['device'], params['flare_ckpt_path'])
                    self.model_dict[mol_enc_name] = mol_enc
            else:
                raise Exception(f'Invalid mol_model_type: {mol_model_type}')
        else:
            raise Exception(f'Invalid model_type: {model_type}')

        return mol_enc_name

    def get_peak_mol_enc_model(self, model_type, mol_model_type):
        params = self.params

        score_dim = params['peak_mol_score_dim']

        if model_type == 'flare_aggregate' and mol_model_type == 'gcn':
            mol_enc_name = 'peak_mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim+score_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], use_pool=True)
                self.model_dict[mol_enc_name] = mol_enc
        elif model_type == 'flare_score_attention' and mol_model_type == 'gcn':
            mol_enc_name = 'peak_mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim+score_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], use_pool=True)
                self.model_dict[mol_enc_name] = mol_enc

        elif model_type == 'peak_deconvolve' and mol_model_type == 'gcn':
            mol_enc_name = 'peak_mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim+score_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], use_pool=True)
                self.model_dict[mol_enc_name] = mol_enc
            
        else:
            raise Exception(f'Invalid model_type for molecule encoder: {model_type}')

        return mol_enc_name

    def get_mol_enc_model(self, model_type, spec_model_type, mol_model_type):
        params = self.params

        if spec_model_type in ['freeze_dreams', 'dreams_formula']:
            spec_emb_dim = 1024
        elif spec_model_type == 'flare_formula':
            spec_emb_dim = 512
        else:
            spec_emb_dim = params['spec_dmodel']

        if model_type == 'mcs' and mol_model_type == 'gcn':
            mol_enc_name = 'mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], graph_dim=spec_emb_dim*2, graph_proj_dim=params['graph_proj_dim'])
                self.model_dict[mol_enc_name] = mol_enc
        elif model_type == 'mcs_mol' and mol_model_type == 'gcn':
            mol_enc_name = 'mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'], graph_dim=params['gnn_channels'][-1]*2, graph_proj_dim=params['graph_proj_dim'])
                self.model_dict[mol_enc_name] = mol_enc
        elif model_type == 'flare_aggregate' and mol_model_type == 'gcn':
            mol_enc_name = 'mol_enc'
            if mol_enc_name not in self.model_dict:
                mol_enc = GCNModel(node_dim=self.node_feat_dim + params['graph_proj_node_dim'], gnn_channels=params['gnn_channels'], dropout=params['dropout'])
                self.model_dict[mol_enc_name] = mol_enc
        elif model_type == 'flare_score_attention':
            if mol_model_type == 'gcn':
                mol_enc_name = 'mol_enc'
                if mol_enc_name not in self.model_dict:
                    mol_enc = GCNModel(node_dim=self.node_feat_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'])
                    self.model_dict[mol_enc_name] = mol_enc
            elif mol_model_type == 'flare_gcn':
                mol_enc_name = 'flare_gcn'
                if mol_enc_name not in self.model_dict:
                    mol_enc = FLARE_GCN()
                    mol_enc.load_pretrained(params['device'], params['flare_ckpt_path'])
                    self.model_dict[mol_enc_name] = mol_enc
            else:
                raise Exception(f'Invalid mol_model_type: {mol_model_type}')
        elif model_type == 'peak_deconvolve':
            if mol_model_type == 'gcn':
                mol_enc_name = 'mol_enc'
                if mol_enc_name not in self.model_dict:
                    mol_enc = GCNModel(node_dim=self.node_feat_dim, gnn_channels=params['gnn_channels'], dropout=params['dropout'])
                    self.model_dict[mol_enc_name] = mol_enc
            elif mol_model_type == 'flare_gcn':
                mol_enc_name = 'flare_gcn'
                if mol_enc_name not in self.model_dict:
                    mol_enc = FLARE_GCN()
                    mol_enc.load_pretrained(params['device'], params['flare_ckpt_path'])
                    self.model_dict[mol_enc_name] = mol_enc
            else:
                raise Exception(f'Invalid mol_model_type: {mol_model_type}')
        else:
            raise Exception(f'Invalid model_type for molecule encoder: {model_type}')

        return mol_enc_name

    def get_mol_dec_model(self, model_type, mol_model_type):
        params = self.params

        if model_type == 'flare_score_attention':
            if mol_model_type == 'gcn':
                mol_dec_name = 'mol_dec'
                if mol_dec_name not in self.model_dict:
                    mol_dec = GCNModel(node_dim=params['gnn_channels'][-1], gnn_channels=params['gnn_channels'], dropout=params['dropout'])
                    self.model_dict[mol_dec_name] = mol_dec
            elif mol_model_type == 'flare_gcn':
                raise Exception('Unconfirmed mode')
                mol_dec_name = 'flare_gcn'
                if mol_dec_name not in self.model_dict:
                    mol_dec = FLARE_GCN()
                    mol_dec.load_pretrained(params['device'], params['flare_ckpt_path'])
                    self.model_dict[mol_dec_name] = mol_dec
            else:
                raise Exception(f'Invalid mol_model_type: {mol_model_type}')
        else:
            raise Exception(f'Invalid model_type for molecule decoder: {model_type}')

        return mol_dec_name

    def get_mlp_pred_model(self, model_type, spec_model_type, mol_model_type):
        params = self.params

        if mol_model_type == 'gcn':
            atom_dim = params['gnn_channels'][-1]
        else:
            atom_dim = 512

        mlp_pred_name = 'mlp_pred'

        if model_type == 'peak_deconvolve':
            mlp_pred = NodeMLPPredictor(node_emb_dim=1, hidden_dims=params['mlp_dims'], dropout=params['dropout'])
        elif model_type in ['mcs', 'mcs_mol', 'flare_aggregate', 'flare_score_attention']:
            mlp_pred = NodeMLPPredictor(node_emb_dim=atom_dim, hidden_dims=params['mlp_dims'], dropout=params['dropout'])
        else:
            raise Exception(f'Invalid model_type for mlp head: {model_type}')

        if mlp_pred_name not in self.model_dict:
            self.model_dict[mlp_pred_name] = mlp_pred

        return mlp_pred_name


    def get_model(self, model_type, spec_model_type, mol_model_type):
        """
        Parameters:
        -----------
        model_type : str {'mcs', 'flare_aggreagte', 'flare_score_attention', 'peak_deconvolve'}
        
        spec_model_type: str {'freeze_dreams', 'dreams_formula', 'transformer_formula', 'flare_formula'}

        mol_model_type: str {'gcn', 'flare_gcn'}
        """

        params = self.params

        if spec_model_type == 'flare_formula':
            spec_dim = 512
        else:
            spec_dim = params['spec_dmodel']

        if mol_model_type == 'gcn':
            atom_dim = params['gnn_channels'][-1]
        else:
            atom_dim = 512

        mol_enc_name = self.get_mol_enc_model(model_type, spec_model_type, mol_model_type)
        mlp_pred_name = self.get_mlp_pred_model(model_type, spec_model_type, mol_model_type)

        if model_type == 'mcs_mol':
            mol_name = self.get_mol_model(model_type, mol_model_type)
            mol_pipeline_name = 'mol_pipeline'
            if params['use_mol_cross_attn']:
                mol_pipeline = JointMolPipeline(mol_name, self.model_dict)
            else:
                mol_pipeline = ParallelMolPipeline(mol_name, self.model_dict)

            if mol_pipeline_name not in self.model_dict:
                self.model_dict[mol_pipeline_name] = mol_pipeline

            model = MCSMolModel(mol_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict)

            return model
            


        spec_enc_name = self.get_spec_model(model_type, spec_model_type)
        spec_pipeline_name = 'spec_pipeline'
        if spec_model_type == 'transformer_formula' and params['use_spec_cross_attn']:
            spec_pipeline = JointSpectraPipeline(spec_enc_name, self.model_dict)
        else:
            spec_pipeline = ParallelSpectraPipeline(spec_enc_name, self.model_dict)

        if spec_pipeline_name not in self.model_dict:
            self.model_dict[spec_pipeline_name] = spec_pipeline

        if params['finetune_flare']:
            spec_flare_enc_name = self.get_spec_flare_score_model(model_type, 'flare_formula')
            mol_flare_enc_name = self.get_mol_flare_score_model(model_type, 'flare_gcn')
        else:
            spec_flare_enc_name = None
            mol_flare_enc_name = None
        
        if model_type == 'mcs':
            model = MCSModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict)
        elif model_type == 'flare_aggregate':
            if params['use_peak_mol_score_enc']:
                peak_mol_enc_name = self.get_peak_mol_enc_model(model_type, mol_model_type)
            else:
                peak_mol_enc_name = None

            model = PeakwiseFlareMCSModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict, path_flare_pair_scores=params['flare_pair_scores'],
                                          dim_peak=spec_dim, dim_proj=params['graph_proj_node_dim'], device=params['device'], spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name,
                                          peak_mol_enc_name=peak_mol_enc_name, score_dim=params['peak_mol_score_dim'])
        elif model_type == 'flare_score_attention':
            if params['use_peak_mol_score_enc']:
                peak_mol_enc_name = self.get_peak_mol_enc_model(model_type, mol_model_type)
            else:
                peak_mol_enc_name = None

            mol_dec_name = self.get_mol_dec_model(model_type, mol_model_type)
            model = FlareAttentionMCSModel(spec_pipeline_name, mol_enc_name, mol_dec_name, mlp_pred_name, path_flare_pair_scores=params['flare_pair_scores'],
                                           dim_peak=spec_dim, dim_atom=atom_dim, nhead=params['spec_nhead'], dropout=params['dropout'], model_dict=self.model_dict, device=params['device'], 
                                           spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=params['peak_mol_score_dim'])
        elif model_type == 'peak_deconvolve':
            if params['use_peak_mol_score_enc']:
                peak_mol_enc_name = self.get_peak_mol_enc_model(model_type, mol_model_type)
            else:
                peak_mol_enc_name = None

            model = DeconvolvePeakMCSModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, path_flare_pair_scores=params['flare_pair_scores'], 
                    dim_peak=spec_dim, model_dict=self.model_dict, device=params['device'],
                    spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, peak_mol_enc_name=peak_mol_enc_name, score_dim=params['peak_mol_score_dim'])
        else:
            raise Exception(f'Invalid model_type {model_type}')
            
        return model
