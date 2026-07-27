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

    return "optuna_k_" + uuid_str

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

    # list-valued params: sample num layers and per-layer dim, then build [dim]*n_layers
    layer_dims = [32, 64, 128, 256, 512, 1024]
    n_layers = trial.suggest_int(f"mlp_n_layers", 0, 5)
    dim = trial.suggest_categorical(f"mlp_dim", layer_dims)
    params['mlp_k_dims'] = [dim] * n_layers

    # scalar params
    params['dropout'] = trial.suggest_float("dropout", 0.0, 0.5)
    params['lr'] = trial.suggest_float("lr", 1e-6, 1e-2, log=True)

    use_l2 = trial.suggest_categorical("use_l2", [True, False])
    if use_l2:
        params['l2'] = trial.suggest_float("l2", 1e-6, 1e-2, log=True)
    else:
        params['l2'] = 0.0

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
    return df['valid_loss'].max().item()


study = optuna.create_study(
    direction="minimize",
    storage="sqlite:///study_k.db",
    study_name="exp",
    load_if_exists=True
)

def worker(gpu_id):
    study = optuna.create_study(
        direction="minimize",
        storage="sqlite:///study_k.db",
        study_name="exp",
        load_if_exists=True
    )

    def objective_wrapper(trial):
        return objective(trial, gpu_id)

    study.optimize(objective_wrapper, n_trials=15)


start_time = time.time()

procs = []
for gpu in [2, 3, 5]:
    p = mp.Process(target=worker, args=(gpu,))
    p.start()
    procs.append(p)


for p in procs:
    p.join()

