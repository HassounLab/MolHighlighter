from src.model.spec_encoder import FLARE_FormulaTransformer
from src.model.mol_encoder import FLARE_GCN

gcn = FLARE_GCN()
gcn.load_pretrained(device='cpu', model_ckpt='results/pretrained_reps/flare.ckpt')

