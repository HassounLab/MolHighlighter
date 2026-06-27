"""API for predicting MCS node labels from matchms spectra and a reference SMILES."""

import os
import pickle
import tempfile
import typing as T
import uuid
import yaml
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from src.data.batch import MCSBatch, SpectraBatch
from src.data.feature import DGLEdgeFeature, DGLNodeFeature, MoleculeFeature
from src.utils.model_loader import ModelLoader


class MCSPredictor:
    """Predicts per-atom MCS membership probabilities from a pair of spectra and a reference SMILES.

    Spectra are passed as ``matchms.Spectrum`` objects. Only ``peaks.mz``,
    ``peaks.intensities``, and ``metadata['precursor_mz']`` are required.
    DreaMS embeddings are computed on-the-fly from the raw peaks.
    """

    def __init__(
        self,
        checkpoint_path: T.Union[str, Path],
        params: dict,
        norm_config: dict,
        device: T.Optional[str] = None,
    ):
        from dreams.api import PreTrainedModel
        from dreams.definitions import PRETRAINED
        from dreams.models.dreams.dreams import DreaMS as DreaMSModel

        params = dict(params)
        if device is not None:
            params["device"] = device
        params["finetune_flare"] = False

        self.device = torch.device(params["device"])

        node_features = DGLNodeFeature(
            name="dgl_nodes", element_list=tuple(norm_config["elements"])
        )
        edge_features = DGLEdgeFeature(name="dgl_edges")
        self._mol_features = MoleculeFeature(
            "mol_feats", node_features, edge_features, graph_features=None
        )

        self._dreams_backbone = PreTrainedModel.from_ckpt(
            PRETRAINED / "ssl_model.ckpt",
            DreaMSModel,
            n_highest_peaks=None,
        )

        # DreaMSEmbeddings.__init__ needs a pkl path to set pred_feature.dim = 1024.
        # Provide an empty dict; actual embeddings are injected at inference time.
        tmp = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
        pickle.dump({}, tmp)
        tmp.close()
        params["dreams_emb_path"] = tmp.name
        params["test_dreams_emb_path"] = None

        model_loader = ModelLoader(params, None, self._mol_features)
        self._model = model_loader.get_model(
            params["model_type"], "freeze_dreams", params["mol_model_type"]
        )
        self._model_dict = model_loader.model_dict

        os.unlink(tmp.name)
        self._dreams_enc = self._model_dict["spec_enc"]

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self._model.load_state_dict(ckpt["model"])
        for name in self._model.model_dict:
            if name in ckpt:
                self._model.model_dict[name].load_state_dict(ckpt[name])

        self._model = self._model.to(self.device).eval()
        for name in self._model_dict:
            self._model_dict[name] = self._model_dict[name].to(self.device).eval()

    @classmethod
    def from_yaml(
        cls,
        checkpoint_path: T.Union[str, Path],
        yaml_path: T.Union[str, Path],
        norm_config: T.Union[dict, str, Path],
        device: T.Optional[str] = None,
    ) -> "MCSPredictor":
        """Load a predictor from a YAML config file (same format used by train.py).

        Parameters
        ----------
        norm_config : dict or path
            Normalisation config, either already loaded as a dict or a path to the
            YAML file (e.g. ``'ori_data/ms2deepscore/norm_config.yaml'``).
        """
        params = yaml.safe_load(open(yaml_path, "r"))
        if not isinstance(norm_config, dict):
            norm_config = yaml.safe_load(open(norm_config, "r"))
        return cls(checkpoint_path, params, norm_config, device=device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _smiles_to_mol_batch(self, smiles_list: list):
        mols = [Chem.MolFromSmiles(s) for s in smiles_list]
        entries = []
        for smile, mol in zip(smiles_list, mols):
            entry = {MoleculeFeature.SMILE_KEY: smile}
            for name, feat in self._mol_features.get_entry(smile, mol, {}):
                entry[name] = feat
            entries.append(entry)
        return self._mol_features.collate(entries)

    @torch.inference_mode()
    def _compute_and_inject_dreams(self, spectra: list, spec_ids: list):
        """Run DreaMS on matchms spectra and inject embeddings into the lookup table."""
        from dreams.utils.data import SpectrumPreprocessor
        from dreams.utils.dformats import DataFormatA

        spec_preproc = SpectrumPreprocessor(
            dformat=DataFormatA(), n_highest_peaks=self._dreams_backbone.n_highest_peaks
        )

        processed = []
        for spec in spectra:
            raw = np.stack([spec.peaks.mz, spec.peaks.intensities])
            prec_mz = float(spec.metadata.get("precursor_mz", 0.0))
            processed.append(spec_preproc(raw, prec_mz=prec_mz, high_form=False))

        batch_tensor = torch.tensor(
            np.stack(processed), dtype=self._dreams_backbone.model.dtype
        ).to(self._dreams_backbone.model.device)

        embeddings = self._dreams_backbone.model(batch_tensor).cpu().numpy()

        for spec_id, emb in zip(spec_ids, embeddings):
            self._dreams_enc.spec_id_to_emb[spec_id] = emb

    # ------------------------------------------------------------------
    # Public inference
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def predict(self, query_spectrum, ref_spectrum, ref_smiles: str) -> np.ndarray:
        """Predict per-atom MCS membership probabilities for one spectrum pair.

        Parameters
        ----------
        query_spectrum : matchms.Spectrum
        ref_spectrum : matchms.Spectrum
        ref_smiles : str
            SMILES of the reference molecule.

        Returns
        -------
        np.ndarray, shape ``(n_atoms,)``
        """
        return self.predict_batch([query_spectrum], [ref_spectrum], [ref_smiles])[0]

    @torch.inference_mode()
    def predict_batch(
        self,
        query_spectra: list,
        ref_spectra: list,
        ref_smiles_list: list,
    ) -> list:
        """Predict MCS node labels for a batch of spectrum pairs.

        Returns
        -------
        list of np.ndarray, one ``(n_atoms,)`` array per pair.
        """
        query_ids = [str(uuid.uuid4()) for _ in query_spectra]
        ref_ids = [str(uuid.uuid4()) for _ in ref_spectra]

        self._compute_and_inject_dreams(query_spectra + ref_spectra, query_ids + ref_ids)

        batch = MCSBatch(
            ref_mol_batch=self._smiles_to_mol_batch(ref_smiles_list),
            ref_spec_batch=SpectraBatch(ref_ids),
            query_spec_batch=SpectraBatch(query_ids),
        )
        batch.set_device(self.device)

        preds = self._model(batch, rep_dict={}).flatten().cpu().numpy()

        for sid in query_ids + ref_ids:
            self._dreams_enc.spec_id_to_emb.pop(sid, None)

        num_nodes = batch.ref_mol_batch.dgl_batch.batch_num_nodes().cpu().numpy()
        results, start = [], 0
        for n in num_nodes:
            results.append(preds[start : start + n])
            start += n
        return results


if __name__ == "__main__":
    from matchms import Spectrum

    def make_spectrum(mz, intensities, precursor_mz):
        return Spectrum(
            mz=np.array(mz, dtype=float),
            intensities=np.array(intensities, dtype=float),
            metadata={"precursor_mz": precursor_mz},
        )

    query = make_spectrum([100.0, 150.0, 200.0, 250.0], [0.8, 1.0, 0.4, 0.6], 250.0)
    reference = make_spectrum([120.0, 180.0, 250.0], [0.5, 1.0, 0.9], 250.0)
    ref_smiles = "O=C(OCC)c1ccc(OCC)cc1"

    predictor = MCSPredictor.from_yaml(
        checkpoint_path="ori_results/ms2deepscore_dreams_hparams/ms2deepscore_dreams_dropout=0.1_gnn_channels=32_32_32_32_32_graph_proj_dim=128_lr=0.001_mlp_dims=32_32_l2=0.0/best_model.pt",
        yaml_path="ori_results/ms2deepscore_dreams_hparams/ms2deepscore_dreams_dropout=0.1_gnn_channels=32_32_32_32_32_graph_proj_dim=128_lr=0.001_mlp_dims=32_32_l2=0.0/params.yaml",
        norm_config="ori_data/ms2deepscore/norm_config.yaml",
    )

    node_probs = predictor.predict(query, reference, ref_smiles)
    print(f"Reference SMILES : {ref_smiles}")
    print(f"Atoms            : {len(node_probs)}")
    print(f"Node probabilities: {node_probs.round(3)}")
    top_atom = int(node_probs.argmax())
    print(f"Highest-scoring atom index: {top_atom}  (p={node_probs[top_atom]:.3f})")
