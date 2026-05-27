from flare.models.spec_encoder import SpecEncMLP_BIN, SpecFormulaEncMLP, SpecFormulaTransformer,SpecFormula_mz_Encoder, SpecMzIntTokenTransformer
from flare.models.mol_encoder import MolEnc
from flare.models.contrastive import ContrastiveModel, CrossAttenContrastive, FilipContrastive, FilipGlobalContrastive

import torch

def get_spec_encoder(spec_enc:str, args):
    return {"MLP_BIN": SpecEncMLP_BIN,
            "MLP_Formula":SpecFormulaEncMLP,
            "Transformer_Formula": SpecFormulaTransformer,
            "Formula_BinnedSpec": SpecFormula_mz_Encoder,
            "Transformer_MzInt": SpecMzIntTokenTransformer}[spec_enc](args)

def get_mol_encoder(mol_enc: str, args):
    return {'GNN': MolEnc}[mol_enc](args, in_dim=85)

def get_model(model:str,
              params):
    
    if model == 'contrastive':
        model= ContrastiveModel(**params)
    elif model =='crossAttenContrastive':
        model = CrossAttenContrastive(**params)
    elif model == "filipContrastive":
        model = FilipContrastive(**params)
    elif model == "filipGlobalContrastive":
        model = FilipGlobalContrastive(**params)
    else:
        raise Exception(f"Model {model} not implemented.")
    
    # If checkpoint path is provided, load the model from the checkpoint instead
    if params['checkpoint_pth'] is not None and params['checkpoint_pth'] != "":

        checkpoint = torch.load(params['checkpoint_pth'], map_location="cpu")
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        
        #model = type(model).load_from_checkpoint(
        #    params['checkpoint_pth'],
        #    log_only_loss_at_stages=params['log_only_loss_at_stages'],
        #    df_test_path=params['df_test_path'],
        #    experiment_dir=params['experiment_dir'],
        #    map_location='cpu'
        #)
        print("Loaded Model from checkpoint")

        #import yaml
        #with open('best_model_hparam.yaml', 'w') as f:
        #    yaml.dump(model.hparams,f)
        
    return model
