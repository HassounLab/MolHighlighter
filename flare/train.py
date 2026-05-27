import argparse
import datetime
import os
import sys

from functools import partial

import pytorch_lightning as pl
import yaml
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from rdkit import RDLogger

from flare.data.data_module import ContrastiveDataModule
from flare.data.datasets import ContrastiveDataset
from flare.definitions import DATA_DIR, TEST_RESULTS_DIR
from flare.utils.config import default_param_path, load_param_file
from flare.utils.data import get_ms_dataset, get_mol_featurizer, get_spec_featurizer
from flare.utils.models import get_model

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--param_pth",
    type=str,
    default=None,
    help="YAML hyperparameters (default: FLARE_PARAMS env or repo params.yaml)",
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
        params["candidates_pth"] = None
        params["split_pth"] = None

    spec_featurizer = get_spec_featurizer(params["spectra_view"], params)
    mol_featurizer = get_mol_featurizer(params["molecule_view"], params)
    dataset = get_ms_dataset(
        params["spectra_view"], params["molecule_view"], spec_featurizer, mol_featurizer, params
    )

    collate_fn = partial(
        ContrastiveDataset.collate_fn, spec_enc=params["spec_enc"], spectra_view=params["spectra_view"]
    )
    data_module = ContrastiveDataModule(
        dataset=dataset,
        collate_fn=collate_fn,
        split_pth=params["split_pth"],
        batch_size=params["batch_size"],
        num_workers=params["num_workers"],
    )

    model = get_model(params["model"], params)

    """
    tb_logger = pl.loggers.TensorBoardLogger(
        save_dir=params["experiment_dir"],
        name="",
        version="",
    )
    logger = tb_logger
    """
    logger = None

    callbacks = [pl.callbacks.ModelCheckpoint(save_last=False)]
    for i, monitor in enumerate(model.get_checkpoint_monitors()):
        monitor_name = monitor["monitor"]
        checkpoint = pl.callbacks.ModelCheckpoint(
            monitor=monitor_name,
            save_top_k=1,
            mode=monitor["mode"],
            dirpath=params["experiment_dir"],
            filename=f"{{epoch}}-{{{monitor_name}:.2f}}",
            auto_insert_metric_name=True,
        )
        callbacks.append(checkpoint)
        if monitor.get("early_stopping", False):
            early_stopping = EarlyStopping(
                monitor=monitor_name,
                mode=monitor["mode"],
                verbose=True,
                patience=params["early_stopping_patience"],
            )
            callbacks.append(early_stopping)

    trainer = Trainer(
        accelerator=params["accelerator"],
        devices=params["devices"],
        max_epochs=params["max_epochs"],
        logger=logger,
        log_every_n_steps=params["log_every_n_steps"],
        val_check_interval=params["val_check_interval"],
        callbacks=callbacks,
        default_root_dir=params["experiment_dir"],
    )

    data_module.prepare_data()
    data_module.setup()

    trainer.validate(model, datamodule=data_module)
    trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)

    param_path = args.param_pth or str(default_param_path())
    params = load_param_file(param_path)

    now = datetime.datetime.now()
    now_formatted = now.strftime("%Y%m%d")
    experiment_dir = str(TEST_RESULTS_DIR / f"{now_formatted}_{params['run_name']}")
    params["experiment_dir"] = experiment_dir

    if not params.get("df_test_path"):
        params["df_test_path"] = os.path.join(experiment_dir, "result.pkl")

    main(params)
