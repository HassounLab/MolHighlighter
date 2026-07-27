import yaml
import hashlib
from pathlib import Path
import optuna
import copy
import os
import uuid
import subprocess
import pickle
import multiprocessing as mp
import time
import pandas as pd


def make_run_name() -> str:
    # pick only fields that define experiment identity
    u = uuid.uuid4()

    # Convert to string
    uuid_str = str(u)

    return "optuna_" + uuid_str

def save_config(cfg, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(cfg, f)

BASE_CONFIG_PATH = "config.yaml"

def load_base():
    import yaml
    with open(BASE_CONFIG_PATH) as f:
        return yaml.safe_load(f)

def objective(trial, gpu):

    params = load_base()

    # sample hyperparams
    params['use_graph_feat'] = bool(trial.suggest_categorical("use_graph_feat", [True, False]))
    params['use_spec_cross_attn'] = bool(trial.suggest_categorical("use_spec_cross_attn", [True, False]))

    # list-valued params: sample num layers and per-layer dim, then build [dim]*n_layers
    layer_dims = [32, 64, 128, 256, 512, 1024]
    for name in ['gnn_channels', 'mlp_dims', 'mlp_k_dims', 'spec_form_dims']:
        n_layers = trial.suggest_int(f"{name}_n_layers", 1, 5)
        dim = trial.suggest_categorical(f"{name}_dim", layer_dims)
        params[name] = [dim] * n_layers

    # scalar params
    params['graph_proj_node_dim'] = trial.suggest_categorical("graph_proj_node_dim", [16, 32, 64, 128, 256, 512, 1024])
    params['spec_transformer_nlayers'] = trial.suggest_categorical("spec_transformer_nlayers", [1, 2, 3])
    params['spec_dmodel'] = trial.suggest_categorical("spec_dmodel", [32, 64, 128, 256, 512, 1024])
    params['spec_nhead'] = trial.suggest_categorical("spec_nhead", [1, 2, 4, 8])
    params['spec_transformer_ff'] = trial.suggest_categorical("spec_transformer_ff", [64, 128, 256, 512, 1024, 2048])

    params['dropout'] = trial.suggest_float("dropout", 0.0, 0.5)
    params['lr'] = trial.suggest_float("lr", 1e-6, 1e-2, log=True)
    params['lr_flare'] = trial.suggest_float("lr_flare", 1e-6, 1e-2, log=True)

    use_l2 = trial.suggest_categorical("use_l2", [True, False])
    if use_l2:
        params['l2'] = trial.suggest_float("l2", 1e-6, 1e-2, log=True)
    else:
        params['l2'] = 0.0

    params['weight_ce_k'] = trial.suggest_float("weight_ce_k", 1e-6, 10, log=True)

    params['device'] = f'cuda:{gpu}'

    # create run name
    run_name = make_run_name()
    params['run_name'] = run_name

    config_path = f'config_optuna/{run_name}.yaml'

    save_config(params, Path( config_path ))

    cmd = [
        "python", "train.py",
        "--yaml_path", str(config_path)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    df = pd.read_csv(f'results/{params["run_name"]}/logs.csv')
    return df['valid_IOU_argmax_k'].max().item()


study = optuna.create_study(
    direction="maximize",
    storage="sqlite:///study.db",
    study_name="exp",
    load_if_exists=True
)

def worker(gpu_id):
    study = optuna.create_study(
        direction="maximize",
        storage="sqlite:///study.db",
        study_name="exp",
        load_if_exists=True
    )

    def objective_wrapper(trial):
        return objective(trial, gpu_id)

    study.optimize(objective_wrapper, n_trials=12)


start_time = time.time()

procs = []
for gpu in [0, 1, 2]:
    p = mp.Process(target=worker, args=(gpu,))
    p.start()
    procs.append(p)


for p in procs:
    p.join()

