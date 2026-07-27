from src.model.mcs_pipeline import ParallelMolPipeline
from src.model.mcs_pipeline import JointMolPipeline
from src.model.mcs_pipeline import ParallelSpectraPipeline
from src.model.mcs_pipeline import JointSpectraPipeline
from src.model.mcs_pipeline import MCSMolModel
from src.model.mcs_pipeline import MCSModel
from src.model.mcs_pipeline import PeakwiseFlareMCSModel
from src.model.mcs_pipeline import PeakwiseFlareMCSFreezeModel

from src.model.mol_encoder import GCNModel
from src.model.mol_encoder import GINEModel
from src.model.mol_encoder import FLARE_GCN
from src.model.graph_transformer import GraphTransformer

from src.model.spec_encoder import DreaMSEmbeddings
from src.model.dreams_enc import DreaMSFormula
from src.model.spec_encoder import FormulaTransformer
from src.model.spec_encoder import JointCrossAttentionFormulaTransformer
from src.model.spec_encoder import FLARE_FormulaTransformer

from src.model.mcs_predictor import NodeMLPPredictor
from src.model.mcs_predictor import NumAtomsMLP

from src.data.feature import MoleculeFeature
from src.data.feature import concat_feature

from src.data.feature import RepresentationFeature
from src.data.feature import FeatureGroup

#mol_enc = GraphTransformer(n_layers=params['graph_transformer_n_layers'], input_dims={'node': 78, 'edge': 5, 'graph': 1024*2}, hidden_mlp_dims={'node': params['graph_transformer_node_proj_dim'], 'edge': params['graph_transformer_edge_proj_dim'], 'graph': params['graph_transformer_graph_proj_dim']},
#                           hidden_dims={'node_emb': params['graph_transformer_node_dim'], 'edge_emb': params['graph_transformer_edge_dim'], 'graph_emb': params['graph_transformer_graph_dim'], 'n_head': params['graph_transformer_n_heads'], 'node_ff': params['graph_transformer_node_ff_dim'], 'edge_ff': params['graph_transformer_edge_ff_dim'], 'graph_ff': params['graph_transformer_graph_ff_dim'] },
#                           output_dims={'node': params['graph_transformer_node_proj_dim'], 'edge': params['graph_transformer_edge_proj_dim'], 'graph': params['graph_transformer_graph_proj_dim']},
#                           act_fn_in = torch.nn.ReLU(), act_fn_out=torch.nn.ReLU(), device=params['device'], use_no_edge_attr=True)


class ModelLoader:
    """Factory for constructing and caching the sub-models that form a pipeline.

    Sub-models are lazily built on first request and stored in
    ``self.model_dict`` so that shared weights are reused across pipeline
    stages rather than instantiated twice.

    Attributes
    ----------
    params : dict
        Hyperparameter and path configuration forwarded to each model
        constructor.
    model_dict : dict of {str, torch.nn.Module}
        Registry of built sub-models keyed by their canonical name.
    spectra_feature : feature descriptor
        Feature specification used when building spectrum encoders.
    molecule_feature : MoleculeFeature
        Feature specification used when building molecule encoders.
    flare_spectra_feature : feature descriptor or None
        Feature specification for the FLARE spectrum encoder, if used.
    flare_molecule_feature : feature descriptor or None
        Feature specification for the FLARE molecule encoder, if used.
    """

    def __init__(self, params, spectra_feature, molecule_feature, norm_stats, flare_spectra_feature=None, flare_molecule_feature=None):
        """Store configuration and feature descriptors; initialise the model registry.

        Parameters
        ----------
        params : dict
            Configuration dictionary containing hyperparameters, file paths,
            and flags consumed by sub-model constructors.
        spectra_feature : feature descriptor
            Feature specification passed to spectrum encoder constructors.
        molecule_feature : MoleculeFeature
            Feature specification passed to molecule encoder constructors.
        flare_spectra_feature : feature descriptor, optional
            Feature specification for the FLARE spectrum encoder.
            Default ``None`` disables FLARE spectra components.
        flare_molecule_feature : feature descriptor, optional
            Feature specification for the FLARE molecule encoder.
            Default ``None`` disables FLARE molecule components.
        """
        self.params = params
        self.model_dict = {}

        self.spectra_feature = spectra_feature
        self.molecule_feature = molecule_feature
        self.flare_spectra_feature = flare_spectra_feature
        self.flare_molecule_feature = flare_molecule_feature

        self.norm_stats = norm_stats

    def update_model_dict(self, key, model_build_fn):
        """Lazily build and register a model if it is not already cached.

        Parameters
        ----------
        key : str
            Key under which the model is stored in ``self.model_dict``.
        model_build_fn : callable
            Zero-argument function that constructs and returns the model.
            Only called when ``key`` is absent from ``self.model_dict``.

        Returns
        -------
        built : bool
            ``True`` if the model was newly constructed and registered,
            ``False`` if ``key`` was already present.
        """
        # model_build_fn is a function that returns the constructed model to assign to the model_dict at that key, function shuold be a zero parameter function that just returns the constructed result

        if key not in self.model_dict:
            model = model_build_fn()
            self.model_dict[key] = model

            return True
        else:
            return False

    def get_spec_model(self, spectra_feature, model_type, spec_model_type):
        """Build or retrieve a spectrum encoder and its output feature descriptor.

        Registers the encoder in ``self.model_dict`` under the returned name.
        Pretrained weights are loaded automatically for ``'dreams_formula'``
        and ``'flare_formula'`` variants.

        Parameters
        ----------
        spectra_feature : feature descriptor
            Feature specification for the spectrum encoder.
        model_type : str
            Pipeline type, specifies general framework model uses to address the problem ``'mcs'``, ``'flare_aggregate'``.
        spec_model_type : str
            Spectrum encoder variant. One of ``'freeze_dreams'``,
            ``'dreams_formula'``, ``'transformer_formula'``,
            ``'flare_formula'``.

        Returns
        -------
        spec_enc_name : str
            Key of the registered encoder in ``self.model_dict``.
        rep_feat : RepresentationFeature or FeatureGroup
            Output feature descriptor produced by the encoder.

        Raises
        ------
        Exception
            If ``spec_model_type`` does not match any supported variant.
        """
        params = self.params

        if model_type == 'mcs':
            use_pool = True
        else:
            use_pool = False

        if spec_model_type == 'freeze_dreams' and model_type == 'mcs':
            spec_enc_name = 'spec_enc'

            rep_feat = RepresentationFeature('spectra_rep')
            if self.params['test_dreams_emb_path'] is not None:
                self.update_model_dict(spec_enc_name,
                                       lambda : DreaMSEmbeddings([params['dreams_emb_path'], params['test_dreams_emb_path']], params['device'], pred_feature=rep_feat)
                )
            else:
                self.update_model_dict(spec_enc_name,
                                       lambda : DreaMSEmbeddings(params['dreams_emb_path'], params['device'], pred_feature=rep_feat)
                )

        elif spec_model_type == 'dreams_formula' and model_type == 'mcs':
            spec_enc_name = 'spec_enc'

            rep_feat = RepresentationFeature('spectra_rep')
            if self.update_model_dict(spec_enc_name,
                                      lambda : DreaMSFormula(self.spectra_feature, form_dims=params['dreams_form_dims'], pred_feature=rep_feat)
            ):
                self.model_dict[spec_enc_name].load_pretrained('cpu', params['dreams_ckpt_path'])

        elif spec_model_type == 'transformer_formula':
            spec_enc_name = 'spec_enc'

            if params['use_spec_cross_attn']:
                rep_feat = FeatureGroup('spec_cross_attn_rep', [RepresentationFeature('spectra_rep_query'), RepresentationFeature('spectra_rep_ref')])
                self.update_model_dict(spec_enc_name,
                                       lambda : JointCrossAttentionFormulaTransformer(spectra_feature, tokenization_dims=params['spec_form_dims'], num_layers=params['spec_transformer_nlayers'],
                                                                                      d_model=params['spec_dmodel'], nhead=params['spec_nhead'], ff_dim=params['spec_transformer_ff'],
                                                                                      dropout=params['dropout'], use_pool=use_pool, pred_feature=rep_feat)
                )
            else:
                rep_feat = RepresentationFeature('spectra_rep')
                self.update_model_dict(spec_enc_name,
                                       lambda : FormulaTransformer(spectra_feature, tokenization_dims=params['spec_form_dims'], num_layers=params['spec_transformer_nlayers'],
                                                                   d_model=params['spec_dmodel'], nhead=params['spec_nhead'], ff_dim=params['spec_transformer_ff'], dropout=params['dropout'], use_pool=use_pool, pred_feature=rep_feat)
                )

        elif spec_model_type == 'flare_formula' and model_type != 'mcs':
            spec_enc_name = 'flare_formula'
            rep_feat = RepresentationFeature('flare_spec_rep')
            if self.update_model_dict(spec_enc_name,
                                      lambda : FLARE_FormulaTransformer(spectra_feature)
            ):
                self.model_dict[spec_enc_name].load_pretrained(params['device'], params['flare_ckpt_path'])

        else:
            raise Exception(f'Invalid spec_model_type: {spec_model_type}')

        return spec_enc_name, rep_feat

    def get_spec_flare_score_model(self, spectra_feature, model_type, spec_model_type):
        """Build or retrieve the FLARE spectrum encoder for aggregate scoring.

        Loads pretrained FLARE weights automatically on first construction.

        Parameters
        ----------
        spectra_feature : feature descriptor
            Feature specification for the FLARE spectrum encoder.
        model_type : str
            Must be ``'flare_aggregate'``.
        spec_model_type : str
            Must be ``'flare_formula'``.

        Returns
        -------
        spec_enc_name : str
            Key of the registered encoder in ``self.model_dict``.
        rep_feat : RepresentationFeature
            Output feature descriptor produced by the encoder.

        Raises
        ------
        Exception
            If ``model_type`` or ``spec_model_type`` is not supported.
        """
        params = self.params

        if model_type == 'flare_aggregate':
            rep_feat = RepresentationFeature('flare_spec_rep')
            if spec_model_type == 'flare_formula':
                spec_enc_name = 'flare_formula'
                if self.update_model_dict(spec_enc_name,
                                         lambda : FLARE_FormulaTransformer(spectra_feature, formula_dropout=params['dropout'], pred_feature=rep_feat)
                ):
                    self.model_dict[spec_enc_name].load_pretrained(params['device'], params['flare_ckpt_path'])
            else:
                raise Exception(f'Invalid spec_model_type: {spec_model_type}')
        else:
            raise Exception(f'Invalid modle_type {model_type}')

        return spec_enc_name, rep_feat

    def get_mol_flare_score_model(self, molecule_feature, model_type, mol_model_type):
        """Build or retrieve the FLARE molecule encoder for aggregate scoring.

        Loads pretrained FLARE weights automatically on first construction.

        Parameters
        ----------
        molecule_feature : feature descriptor
            Feature specification for the FLARE molecule encoder.
        model_type : str
            Must be ``'flare_aggregate'``.
        mol_model_type : str
            Must be ``'flare_gcn'``.

        Returns
        -------
        mol_enc_name : str
            Key of the registered encoder in ``self.model_dict``.
        rep_feat : RepresentationFeature
            Output feature descriptor produced by the encoder.

        Raises
        ------
        Exception
            If ``model_type`` or ``mol_model_type`` is not supported.
        """
        params = self.params

        if model_type == 'flare_aggregate':
            rep_feat = RepresentationFeature('flare_mol_rep')
            if mol_model_type == 'flare_gcn':
                mol_enc_name = 'flare_gcn'

                if self.update_model_dict(mol_enc_name,
                                       lambda : FLARE_GCN(molecule_feature, dropout=params['dropout'], pred_feature=rep_feat)
                ):
                    self.model_dict[mol_enc_name].load_pretrained(params['device'], params['flare_ckpt_path'])
            else:
                raise Exception(f'Invalid mol_model_type: {mol_model_type}')
        else:
            raise Exception(f'Invalid model_type: {model_type}')

        return mol_enc_name, rep_feat


    def get_mol_enc_model(self, molecule_feature, model_type, spec_model_type, mol_model_type):
        """Build or retrieve the GNN molecule encoder.

        Parameters
        ----------
        molecule_feature : MoleculeFeature
            Feature specification (node, edge, and graph features) passed to
            the GNN constructor.
        model_type : str
            Pipeline type. One of ``'mcs'``, ``'mcs_mol'``,
            ``'flare_aggregate'``.
        spec_model_type : str
            Spectrum encoder variant; passed through for interface consistency
            but not used by this method.
        mol_model_type : str
            Molecule encoder variant. Currently only ``'gcn'`` is supported.

        Returns
        -------
        mol_enc_name : str
            Key of the registered encoder in ``self.model_dict``.
        rep_feat : RepresentationFeature
            Output feature descriptor produced by the encoder.

        Raises
        ------
        Exception
            If the ``(model_type, mol_model_type)`` combination is not
            supported.
        """
        params = self.params

        rep_node_feat = RepresentationFeature('gnn_node_rep')

        if mol_model_type == 'gcn':
            """
            if params['use_graph_feat']:
                rep_graph_feat = RepresentationFeature('gnn_graph_rep')
                rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, rep_graph_feat)
            else:
                rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, None)
            """
            rep_graph_feat = RepresentationFeature('gnn_graph_rep')
            rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, rep_graph_feat)

            mol_enc_name = 'mol_enc'

            if model_type == 'flare_aggregate':
                self.update_model_dict(mol_enc_name,
                                       lambda : GCNModel(molecule_feature, gnn_channels=params['gnn_channels'], dropout=params['dropout'], pred_feature=rep_feat)
                )
            else:
                self.update_model_dict(mol_enc_name,
                                       lambda : GCNModel(molecule_feature, gnn_channels=params['gnn_channels'], dropout=params['dropout'], graph_proj_dim=params['graph_proj_dim'], pred_feature=rep_feat)
                )
        elif mol_model_type == 'gine':
            """
            if params['use_graph_feat']:
                rep_graph_feat = RepresentationFeature('gnn_graph_rep')
                rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, rep_graph_feat)
            else:
                rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, None)
            """
            rep_graph_feat = RepresentationFeature('gnn_graph_rep')
            rep_feat = MoleculeFeature('gnn_reps', rep_node_feat, None, rep_graph_feat)

            mol_enc_name = 'mol_enc'
            if model_type == 'flare_aggregate':
                self.update_model_dict(mol_enc_name,
                                       lambda : GINEModel(molecule_feature, gnn_channels=params['gnn_channels'], dropout=params['dropout'], pred_feature=rep_feat)
                )
            else:
                self.update_model_dict(mol_enc_name,
                                       lambda : GINEModel(molecule_feature, gnn_channels=params['gnn_channels'], dropout=params['dropout'], graph_proj_dim=params['graph_proj_dim'], pred_feature=rep_feat)
                )
        else:
            raise Exception(f'Invalid model_type for molecule encoder: {model_type}')

        return mol_enc_name, rep_feat

        """
        if params['use_graph_feat']:
            return mol_enc_name, rep_feat
        else:
            return mol_enc_name, rep_node_feat
        """


    def get_mlp_pred_model(self, input_feature, model_type, spec_model_type, mol_model_type):
        """Build or retrieve the MLP prediction head.

        Parameters
        ----------
        input_feature : feature descriptor
            Feature descriptor for the MLP's input representation.
        model_type : str
            Pipeline type. One of ``'mcs'``, ``'flare_aggregate'``.
        spec_model_type : str
            Spectrum encoder variant; passed through for interface consistency
            but not used by this method.
        mol_model_type : str
            Molecule encoder variant; passed through for interface consistency
            but not used by this method.

        Returns
        -------
        mlp_pred_name : str
            Key of the registered MLP head in ``self.model_dict``.

        Raises
        ------
        Exception
            If ``model_type`` is not supported.
        """
        params = self.params

        mlp_pred_name = 'mlp_pred'
        if model_type in ['mcs', 'flare_aggregate']:
            self.update_model_dict(mlp_pred_name,
                                   lambda : NodeMLPPredictor(input_feature, hidden_dims=params['mlp_dims'], dropout=params['dropout'])
            )
        else:
            raise Exception(f'Invalid model_type for mlp head: {model_type}')

        return mlp_pred_name

    def get_mlp_pred_k_model(self, input_feature, model_type, spec_mode3l_type, mol_model_type):
        params = self.params

        mlp_pred_name = 'mlp_pred_k'
        if model_type in ['mcs', 'flare_aggregate']:
            rep_k_feat = RepresentationFeature('pred_k_rep')

            self.update_model_dict(mlp_pred_name,
                                   lambda : NumAtomsMLP(input_feature, hidden_dims=params['mlp_k_dims'], dropout=params['dropout'], num_atoms = self.norm_stats['max_mcs_size'], pred_feature=rep_k_feat)
            )
        else:
            raise Exception(f'Invalid model_type for mlp head: {model_type}')

        return mlp_pred_name, rep_k_feat


    def get_model(self, model_type, spec_model_type, mol_model_type):
        """Assemble and return the complete end-to-end pipeline model.

        Calls the appropriate ``get_*`` helpers to build and register all
        sub-models, then wires them together into a single pipeline object.

        Parameters
        ----------
        model_type : str
            Top-level pipeline architecture. One of ``'mcs'``,
            ``'flare_aggregate'``.
        spec_model_type : str
            Spectrum encoder variant. One of ``'freeze_dreams'``,
            ``'dreams_formula'``, ``'transformer_formula'``,
            ``'flare_formula'``.
        mol_model_type : str
            Molecule encoder variant. One of ``'gcn'``, ``'flare_gcn'``.

        Returns
        -------
        model : torch.nn.Module
            Fully assembled pipeline model ready for training or inference.

        Raises
        ------
        Exception
            If ``model_type`` is not supported.
        """

        params = self.params

        spec_pipeline_pred_feature = FeatureGroup('spec_pipeline_rep', [RepresentationFeature('query_spec_rep'), RepresentationFeature('ref_spec_rep')])
        spec_pipeline_name = 'spec_pipeline'
        if spec_model_type == 'transformer_formula' and params['use_spec_cross_attn']:
            spec_enc_name, pair_spec_cross_rep_feat = self.get_spec_model(self.spectra_feature, model_type, spec_model_type)
            self.update_model_dict(spec_pipeline_name,
                                   lambda : JointSpectraPipeline(pair_spec_cross_rep_feat, spec_enc_name, self.model_dict, pred_feature=spec_pipeline_pred_feature)
            )
        else:
            spec_enc_name, spec_rep_feat = self.get_spec_model(self.spectra_feature, model_type, spec_model_type)
            pair_spec_rep_feat = FeatureGroup('pair_spec_rep', [spec_rep_feat, spec_rep_feat])
            self.update_model_dict(spec_pipeline_name,
                                   lambda : ParallelSpectraPipeline(pair_spec_rep_feat, spec_enc_name, self.model_dict, pred_feature=spec_pipeline_pred_feature)
            )

        if params['finetune_flare']:
            spec_flare_enc_name, _ = self.get_spec_flare_score_model(self.flare_spectra_feature, model_type, 'flare_formula')
            mol_flare_enc_name, _ = self.get_mol_flare_score_model(self.flare_molecule_feature, model_type, 'flare_gcn')
        else:
            spec_flare_enc_name = None
            mol_flare_enc_name = None

        if model_type == 'mcs':
            joint_spec_rep_feat = RepresentationFeature('joint_spec_rep')
            gnn_dec_input_feature = MoleculeFeature(
                self.molecule_feature.name,
                node_features = self.molecule_feature.node_features,
                edge_features = self.molecule_feature.edge_features,
                graph_features = concat_feature('graph_dec', [self.molecule_feature.graph_features, joint_spec_rep_feat])
            )

            mol_enc_name, gnn_rep_feat = self.get_mol_enc_model(gnn_dec_input_feature, model_type, spec_model_type, mol_model_type)

            if params['pred_k_atoms']:
                if isinstance(gnn_rep_feat, MoleculeFeature):
                    gnn_graph_rep_feat = gnn_rep_feat.graph_features
                else:
                    raise Exception('Must use "use_graph_feat=True"')

                mlp_pred_k_name, pred_k_feat = self.get_mlp_pred_k_model(gnn_graph_rep_feat, model_type, spec_model_type, mol_model_type)
            else:
                mlp_pred_k_name = None

            if params['pred_k_atoms'] and 'use_k' in params and params['use_k']:
                gnn_rep_feat = MoleculeFeature(
                    gnn_rep_feat.name,
                    node_features = gnn_rep_feat.node_features,
                    edge_features = None,
                    graph_features = concat_feature('mlp_dec', [gnn_rep_feat.graph_features, pred_k_feat])
                )

            if params['use_graph_feat']:
                mlp_pred_name = self.get_mlp_pred_model(gnn_rep_feat, model_type, spec_model_type, mol_model_type)
            else:
                mlp_pred_name = self.get_mlp_pred_model(gnn_rep_feat.node_features, model_type, spec_model_type, mol_model_type)


            model = MCSModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict, joint_spec_rep_feature=joint_spec_rep_feat, mlp_pred_k_name=mlp_pred_k_name)
        elif model_type == 'flare_aggregate':
            node_flare_score_feat = RepresentationFeature('node_flare_score_rep')
            gnn_dec_input_feature = MoleculeFeature(
                self.molecule_feature.name,
                node_features = concat_feature('node_dec', [self.molecule_feature.node_features, node_flare_score_feat]),
                edge_features = self.molecule_feature.edge_features,
                graph_features = self.molecule_feature.graph_features
            )

            mol_enc_name, gnn_rep_feat = self.get_mol_enc_model(gnn_dec_input_feature, model_type, spec_model_type, mol_model_type)

            if params['pred_k_atoms']:
                if isinstance(gnn_rep_feat, MoleculeFeature):
                    gnn_graph_rep_feat = gnn_rep_feat.graph_features
                else:
                    raise Exception('Must use "use_graph_feat=True"')

                mlp_pred_k_name, pred_k_feat = self.get_mlp_pred_k_model(gnn_graph_rep_feat, model_type, spec_model_type, mol_model_type)
            else:
                mlp_pred_k_name = None

            if params['pred_k_atoms'] and 'use_k' in params and params['use_k']:
                gnn_rep_feat = MoleculeFeature(
                    gnn_rep_feat.name,
                    node_features = gnn_rep_feat.node_features,
                    edge_features = None,
                    graph_features = concat_feature('mlp_dec', [gnn_rep_feat.graph_features, pred_k_feat])
                )

            if params['use_graph_feat']:
                mlp_pred_name = self.get_mlp_pred_model(gnn_rep_feat, model_type, spec_model_type, mol_model_type)
            else:
                mlp_pred_name = self.get_mlp_pred_model(gnn_rep_feat.node_features, model_type, spec_model_type, mol_model_type)

            if 'freeze_enc' in params and params['freeze_enc']:
                model = PeakwiseFlareMCSFreezeModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict, path_flare_pair_scores=params['flare_pair_scores'],
                                              dim_proj=params['graph_proj_node_dim'], node_flare_score_feat=node_flare_score_feat, device=params['device'],
                                              spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, mlp_pred_k_name=mlp_pred_k_name)

            else:
                model = PeakwiseFlareMCSModel(spec_pipeline_name, mol_enc_name, mlp_pred_name, self.model_dict, path_flare_pair_scores=params['flare_pair_scores'],
                                              dim_proj=params['graph_proj_node_dim'], node_flare_score_feat=node_flare_score_feat, device=params['device'],
                                              spec_flare_enc_name=spec_flare_enc_name, mol_flare_enc_name=mol_flare_enc_name, mlp_pred_k_name=mlp_pred_k_name)

        else:
            raise Exception(f'Invalid model_type {model_type}')

        return model
