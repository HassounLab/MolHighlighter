import argparse
import datetime
import os
import sys
from pathlib import Path


def _add_local_dependency_paths() -> None:
    flare_repo_root = Path(__file__).resolve().parents[1]
    candidate_roots = [flare_repo_root, flare_repo_root / "massspecgym"]
    for env_var in ("MASSSPECGYM_ROOT",):
        env_value = os.environ.get(env_var)
        if env_value:
            candidate_roots.append(Path(env_value).expanduser())
    for root in candidate_roots:
        if root.exists():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)


_add_local_dependency_paths()

from functools import partial

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from rdkit import RDLogger
from massspecgym.models.base import Stage

from flare.data.data_module import TestDataModule
from flare.data.datasets import ContrastiveDataset
from flare.definitions import DATA_DIR, TEST_RESULTS_DIR
from flare.utils.config import default_param_path, load_param_file
from flare.utils.data import get_mol_featurizer, get_spec_featurizer, get_test_ms_dataset
from flare.utils.models import get_model

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--param_pth",
    type=str,
    default=None,
    help="YAML hyperparameters (default: FLARE_PARAMS or repo params.yaml)",
)
parser.add_argument("--checkpoint_pth", type=str, default="")
parser.add_argument("--checkpoint_choice", type=str, default="train", choices=["train", "val"])
parser.add_argument("--df_test_pth", type=str, help="result file name under experiment_dir")
parser.add_argument("--exp_dir", type=str, help="experiment directory (overrides auto-detect)")
parser.add_argument("--candidates_pth", type=str, help="override candidates JSON path")
parser.add_argument(
    "--external_test",
    action="store_true",
    help="external data without ground-truth labels in the candidate list",
)


def main(params):
    pl.seed_everything(params["seed"])

    if params.get("debug"):
        dbg = os.environ.get("FLARE_DEBUG_DATASET")
        if dbg:
            params["dataset_pth"] = dbg
        else:
            sample_tsv = DATA_DIR / "sample" / "data.tsv"
            if sample_tsv.is_file():
                params["dataset_pth"] = str(sample_tsv)
        params["split_pth"] = None
        params["df_test_path"] = os.path.join(params["experiment_dir"], "debug_result.pkl")

    spec_featurizer = get_spec_featurizer(params["spectra_view"], params)
    mol_featurizer = get_mol_featurizer(params["molecule_view"], params)
    dataset = get_test_ms_dataset(
        params["spectra_view"], params["molecule_view"], spec_featurizer, mol_featurizer, params
    )

    collate_fn = partial(
        ContrastiveDataset.collate_fn,
        spec_enc=params["spec_enc"],
        spectra_view=params["spectra_view"],
        stage=Stage.TEST,
    )
    data_module = TestDataModule(
        dataset=dataset,
        collate_fn=collate_fn,
        split_pth=params["split_pth"],
        batch_size=params["batch_size"],
        num_workers=params["num_workers"],
    )

    model = get_model(params["model"], params)
    model.df_test_path = params["df_test_path"]
    model.external_test = params["external_test"]

    trainer = Trainer(
        accelerator=params["accelerator"],
        devices=params["devices"],
        default_root_dir=params["experiment_dir"],
    )

    data_module.prepare_data()
    data_module.setup(stage="test")
    trainer.test(model, datamodule=data_module)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)

    param_path = args.param_pth or str(default_param_path())
    params = load_param_file(param_path)

    exp_dir = None
    if args.exp_dir:
        exp_dir = args.exp_dir
    else:
        run_name = params["run_name"]
        found = False
        if TEST_RESULTS_DIR.is_dir():
            for exp in sorted(os.listdir(TEST_RESULTS_DIR), reverse=True):
                if exp.endswith("_" + run_name):
                    exp_dir = str(TEST_RESULTS_DIR / exp)
                    break

            if not found:
                exp_dir = False
        if not exp_dir:
            today_str = datetime.datetime.now().strftime("%Y%m%d")
            exp_dir = str(TEST_RESULTS_DIR / f"{today_str}_{run_name}")
            os.makedirs(exp_dir, exist_ok=True)
    params["experiment_dir"] = exp_dir

    if args.checkpoint_pth:
        params["checkpoint_pth"] = args.checkpoint_pth

    if not params.get("checkpoint_pth"):
        print("No checkpoint in params; searching experiment_dir for a .ckpt file")
        for f in sorted(os.listdir(exp_dir)):
            if f.endswith("ckpt") and f.startswith("epoch") and args.checkpoint_choice in f:
                params["checkpoint_pth"] = os.path.join(exp_dir, f)
                break
    assert params.get("checkpoint_pth"), "No checkpoint found; pass --checkpoint_pth"

    if args.external_test:
        params["external_test"] = True
    else:
        params["external_test"] = params.get("external_test", False)

    if args.candidates_pth:
        params["candidates_pth"] = args.candidates_pth
        from flare.utils.config import resolve_repo_paths

        resolve_repo_paths(params)

    if args.df_test_pth:
        params["df_test_path"] = os.path.join(exp_dir, args.df_test_pth)
    if not params.get("df_test_path"):
        cand = params.get("candidates_pth") or "candidates.json"
        stem = Path(cand).stem
        params["df_test_path"] = os.path.join(exp_dir, f"result_{stem}.pkl")

    print("DF TEST PATH: ", params["df_test_path"])
    print("EXP DIR: ", exp_dir)

    main(params)
