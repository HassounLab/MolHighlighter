import json
import typing as T
from collections import defaultdict
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
import flare.utils.data as data_utils
import massspecgym.utils as utils
import matchms
from massspecgym.data.datasets import MassSpecDataset
from massspecgym.data.transforms import MolTransform, MolToInChIKey, SpecTransform
from massspecgym.models.base import Stage
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data.dataloader import default_collate
from torch.utils.data.dataset import Dataset


class JESTR1_MassSpecDataset(MassSpecDataset):
    """Same as MassSpecDataset; keeps `spectra_view` for API compatibility."""

    def __init__(self, spectra_view: str, **kwargs):
        super().__init__(**kwargs)
        self.spectra_view = spectra_view


class MassSpecDataset_PeakFormulas(JESTR1_MassSpecDataset):
    def __init__(
        self,
        spectra_view: str,
        spec_transform: T.Optional[T.Union[SpecTransform, T.Dict[str, SpecTransform]]],
        mol_transform: T.Optional[T.Union[MolTransform, T.Dict[str, MolTransform]]],
        pth: T.Optional[Path],
        subformula_dir_pth: str,
        return_mol_freq: bool = False,
        return_identifier: bool = True,
        dtype: T.Type = torch.float32,
        formula_source: str = "default",
        stage: Stage = Stage.TRAIN,
        get_emb_all = False
    ):
        self.pth = pth
        self.spec_transform = spec_transform
        self.mol_transform = mol_transform
        self.return_mol_freq = return_mol_freq
        self.spectra_view = spectra_view
        self.formula_source = formula_source
        self.subformula_dir_pth = subformula_dir_pth

        if isinstance(self.pth, str):
            self.pth = Path(self.pth)

        print("Data path: ", self.pth)
        self.metadata = pd.read_csv(self.pth, sep="\t")

        smiles = np.unique(self.metadata.smiles)
        smiles = [smile for smile in smiles if '.' not in smile]

        self.metadata = self.metadata[self.metadata.smiles.isin(smiles)]
        if get_emb_all:
            self.metadata['fold'] = 'test'
        

        id_to_spec = self._load_id_to_spec(stage)

        self.metadata = self.metadata[self.metadata["identifier"].isin(id_to_spec)]

        formula_df = (
            pd.DataFrame.from_dict(id_to_spec, orient="index")
            .reset_index()
            .rename(columns={"index": "identifier"})
        )
        self.metadata = self.metadata.merge(formula_df, on="identifier")

        matchMS_preparer = data_utils.PrepMatchMS(spectra_view=spectra_view)
        self.spectra = self.metadata.apply(matchMS_preparer.prepare, axis=1)

        if self.return_mol_freq:
            if "inchikey" not in self.metadata.columns:
                self.metadata["inchikey"] = self.metadata["smiles"].apply(utils.smiles_to_inchi_key)
            self.metadata["mol_freq"] = self.metadata.groupby("inchikey")["inchikey"].transform("count")

        self.return_identifier = return_identifier
        self.dtype = dtype

    def __getitem__(self, i, transform_spec: bool = True, transform_mol: bool = True):

        item = super().__getitem__(i, transform_spec, transform_mol=False)
        mol = item["mol"]

            

        if transform_mol:
            if isinstance(self.mol_transform, dict):
                for key, transform in self.mol_transform.items():
                    item[key] = transform(mol) if transform is not None else mol
            else:
                item["mol"] = self.mol_transform(mol)
        else:
            item["mol"] = mol

        return item

    def _load_id_to_spec(self, stage):
        all_spec_ids = self.metadata["identifier"].tolist()
        self.subformulaLoader = data_utils.Subformula_Loader(
            spectra_view=self.spectra_view,
            dir_path=self.subformula_dir_pth,
            formula_source=self.formula_source,
        )

        form_list = self.metadata["formula"].tolist()
        prec_mz_list = self.metadata["precursor_mz"].tolist()
        id_to_spec = self.subformulaLoader(all_spec_ids, form_list, prec_mz_list)

        tmp_ids = [spec_id for spec_id in all_spec_ids if spec_id not in id_to_spec]

        tmp_df = self.metadata[self.metadata["identifier"].isin(tmp_ids)].copy()
        tmp_df["spec"] = tmp_df.apply(lambda row: data_utils.make_tmp_subformula_spectra(row), axis=1)
        id_to_spec.update(dict(zip(tmp_df["identifier"].tolist(), tmp_df["spec"].tolist())))

        return id_to_spec


class ContrastiveDataset(Dataset):
    def __init__(self, spec_mol_data):
        super().__init__()

        indices = spec_mol_data.indices
        self.spec_mol_data = spec_mol_data
        self.smiles_to_specmol_ids = spec_mol_data.dataset.metadata.loc[indices].groupby("smiles").indices
        self.smiles_to_spec_couter = defaultdict(int)
        self.smiles_list = list(self.smiles_to_specmol_ids.keys())

    def __len__(self) -> int:
        return len(self.smiles_list)

    def __getitem__(self, i: int) -> dict:
        mol = self.smiles_list[i]

        specmol_ids = self.smiles_to_specmol_ids[mol]
        counter = self.smiles_to_spec_couter[mol]
        specmol_id = specmol_ids[counter % len(specmol_ids)]

        item = self.spec_mol_data.__getitem__(specmol_id)
        self.smiles_to_spec_couter[mol] = counter + 1
        return item

    @staticmethod
    def collate_fn(
        batch: T.Iterable[dict],
        spec_enc: str,
        spectra_view: str,
        stage=None,
        batch_mol: bool = True,
    ) -> dict:
        mol_key = "cand" if stage == Stage.TEST else "mol"
        non_standard_collate = ["mol", "cand", "aug_cands"]
        require_pad = False
        if "Formula" in spectra_view or "Tokens" in spectra_view:
            require_pad = True
            padding_value = -5 if spec_enc in ("Transformer_Formula", "Formula_BinnedSpec", "Transformer_MzInt") else 0
            non_standard_collate.append(spectra_view)
        else:
            non_standard_collate.remove("aug_cands")

        collated_batch = {}
        for k in batch[0].keys():
            if k not in non_standard_collate:
                try:
                    collated_batch[k] = default_collate([item[k] for item in batch])
                except Exception:
                    print(f"Error in collating key {k}")
                    raise

        if batch_mol:
            batch_mol_list = []
            batch_mol_nodes = []

            for item in batch:
                batch_mol_list.append(item[mol_key])
                batch_mol_nodes.append(item[mol_key].num_nodes())

            collated_batch[mol_key] = dgl.batch(batch_mol_list)
            collated_batch["mol_n_nodes"] = batch_mol_nodes

        if require_pad:
            peaks = []
            n_peaks = []
            for item in batch:

                peaks.append(item[spectra_view])
                n_peaks.append(len(item[spectra_view]))
            collated_batch[spectra_view] = pad_sequence(peaks, batch_first=True, padding_value=padding_value)
            collated_batch["n_peaks"] = n_peaks

        return collated_batch


class ExpandedRetrievalDataset:
    """Test-time retrieval over a fixed candidate pool per spectrum/formula."""

    def __init__(
        self,
        use_formulas: bool = True,
        mol_label_transform: MolTransform = MolToInChIKey(),
        candidates_pth: T.Optional[T.Union[Path, str]] = None,
        formula_to_smiles_pth: T.Optional[T.Union[Path, str]] = None,
        external_test: bool = False,
        **kwargs,
    ):
        self.external_test = external_test

        self.instance = (
            MassSpecDataset_PeakFormulas(**kwargs, return_mol_freq=False, stage=Stage.TEST)
            if use_formulas
            else JESTR1_MassSpecDataset(**kwargs, return_mol_freq=False)
        )

        self.candidates_pth = candidates_pth
        self.formula_to_smiles_pth = formula_to_smiles_pth
        self.mol_label_transform = mol_label_transform

        candidate_source_pth = self.formula_to_smiles_pth if self.formula_to_smiles_pth else self.candidates_pth
        if not candidate_source_pth:
            raise ValueError("One of candidates_pth or formula_to_smiles_pth must be provided.")

        with open(candidate_source_pth, "r") as file:
            candidates = json.load(file)

        self.candidates = {}
        for s, cand in candidates.items():
            clean_cands = []
            for c in cand:
                try:
                    if "." not in c:
                        clean_cands.append(c)
                except Exception:
                    print(f"Error in processing candidate {c} for smiles {s}")
            self.candidates[s] = clean_cands

        self.spec_cand = []

        if "smiles" not in self.metadata.columns:
            if not isinstance(self.metadata.iloc[0]["identifier"], str):
                self.metadata["smiles"] = self.metadata["identifier"].apply(str)
            else:
                self.metadata["smiles"] = self.metadata["identifier"]

        if self.formula_to_smiles_pth:
            if "formula" not in self.metadata.columns:
                raise ValueError("formula_to_smiles_pth was provided, but dataset has no 'formula' column.")
            self.metadata["candidate_key"] = self.metadata["formula"].astype(str)
        else:
            self.metadata["candidate_key"] = self.metadata["smiles"].astype(str)

        self.metadata = self.metadata[self.metadata["candidate_key"].isin(self.candidates.keys())]

        if "fold" in self.metadata.columns:
            test_metadata = self.metadata[self.metadata["fold"] == "test"]
        else:
            test_metadata = self.metadata

        self.spec_id_to_index = dict(zip(self.metadata["identifier"], self.metadata.index))

        for _, row in test_metadata.iterrows():
            spec_id = row["identifier"]
            candidate_key = row["candidate_key"]
            cands = self.candidates[candidate_key]

            if self.external_test:
                labels = [False for _ in cands]
            else:
                target_smiles = row["smiles"]
                labels = [c == target_smiles for c in cands]
            if len(cands) == 0:
                print(f"Skipping {spec_id}; empty candidate set")
                continue

            self.spec_cand.extend([(self.spec_id_to_index[spec_id], cands[j], k) for j, k in enumerate(labels)])

    def __getattr__(self, name):
        return self.instance.__getattribute__(name)

    def __len__(self):
        return len(self.spec_cand)

    def __getitem__(self, i):
        spec_i = self.spec_cand[i][0]
        cand_smiles = self.spec_cand[i][1]
        label = self.spec_cand[i][2]

        item = self.instance.__getitem__(spec_i, transform_mol=False)
        item["cand"] = self.mol_transform(cand_smiles)
        item["cand_smiles"] = cand_smiles
        item["label"] = label

        return item
