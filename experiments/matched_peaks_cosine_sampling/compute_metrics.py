#!/usr/bin/env python3
"""RSS for the joint matched-peak and modified-cosine sample.

Tanimoto values already stored on the pair table are kept. Two hundred pairs
are recomputed and must match within 1e-8. Modified cosine, matched-peak
counts, and peak counts are recomputed for every pair. RSS is
|MCS| / |reference atoms|, with spectrum 1 as the reference.

Example::

    python compute_metrics.py
    python compute_metrics.py --workers 32 --timeout 10
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_PAIRS = Path("/data/molhighlighter_yan/data/matched_peaks_cosine_sampling/pairs.tsv")
SPECTRA_PATH = Path("/data/molhighlighter_yan/data/ms2deepscore/data.tsv")
SAMPLER_PATH = Path("/data/molhighlighter_yan/data/matched_peaks_cosine_sampling/sample_joint_pairs.py")
COSINE_METRICS_PATH = Path(
    "/data/molhighlighter_yan/experiments/spectra_first_sampling/compute_metrics.py"
)
CACHE_DIR = EXPERIMENT_DIR / "cache"
FP_SIZE = 4096
SEED_CACHES = (
    Path("/data/molhighlighter_yan/experiments/tanimoto_cosine_sampling/cache/mcs_by_smiles_pair.sqlite"),
    Path("/data/molhighlighter_yan/experiments/spectra_first_sampling/cache/mcs_by_smiles_pair.sqlite"),
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    # Workers unpickle functions by module name. Register before exec so a
    # forked pool can import this module.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_tanimoto(pairs: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    n_check = min(200, len(pairs))
    chosen = rng.choice(len(pairs), size=n_check, replace=False)
    subset = pairs.iloc[chosen]
    generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=FP_SIZE)
    fingerprints = {}
    for smile in pd.unique(pd.concat([subset["smiles_1"], subset["smiles_2"]], ignore_index=True)):
        smile = str(smile)
        mol = Chem.MolFromSmiles(smile)
        fingerprints[smile] = None if mol is None else generator.GetFingerprint(mol)
    gaps = []
    for smile_1, smile_2, stored in zip(
        subset["smiles_1"].astype(str),
        subset["smiles_2"].astype(str),
        subset["tanimoto"].to_numpy(dtype=np.float64),
    ):
        fp_1 = fingerprints[smile_1]
        fp_2 = fingerprints[smile_2]
        if fp_1 is None or fp_2 is None or not np.isfinite(stored):
            raise RuntimeError("Tanimoto check found an unparsed SMILES or a non-finite stored value.")
        gaps.append(abs(float(DataStructs.TanimotoSimilarity(fp_1, fp_2)) - float(stored)))
    gap = max(gaps) if gaps else 0.0
    print(f"Recomputed Tanimoto max |delta| on {len(gaps)} pairs = {gap:.3e}", flush=True)
    if gap > 1e-8:
        raise RuntimeError("Stored Tanimoto does not match RDKit.")


def check_cosine_matches_and_peaks(pairs: pd.DataFrame, sampler, workers: int) -> None:
    meta = sampler.load_spectra(SPECTRA_PATH)
    ref = pairs["spectrum_1_row"].to_numpy(dtype=np.int32)
    query = pairs["spectrum_2_row"].to_numpy(dtype=np.int32)
    peak_gap_1 = int(np.max(np.abs(meta["n_peaks"][ref] - pairs["n_peaks_1"].to_numpy())))
    peak_gap_2 = int(np.max(np.abs(meta["n_peaks"][query] - pairs["n_peaks_2"].to_numpy())))
    peak_gap = max(peak_gap_1, peak_gap_2)
    print(f"Maximum |parsed peak count - stored peak count| = {peak_gap}", flush=True)
    indexes = np.column_stack((ref, query))
    started = time.perf_counter()
    # Threads share the peak arrays. The numba score releases the GIL, and a
    # process pool cannot pickle this function after the sampler is loaded by path.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        splits = [part for part in np.array_split(indexes, workers) if len(part)]
        scored = list(pool.map(sampler._score_batch, splits))
    scores = np.concatenate([item[0] for item in scored])
    matches = np.concatenate([item[1] for item in scored])
    stored = pairs["modified_cosine"].to_numpy(dtype=np.float64)
    stored_matches = pairs["n_matched"].to_numpy(dtype=np.int32)
    gap = float(np.max(np.abs(scores - stored))) if len(scores) else 0.0
    match_gap = int(np.max(np.abs(matches - stored_matches))) if len(matches) else 0
    print(
        f"Recomputed cosine max |delta| on {len(scores):,} pairs = {gap:.3e} "
        f"in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    print(f"Recomputed matched-peak max |delta| = {match_gap}", flush=True)
    sampler.MZ = []
    sampler.INTEN = []
    sampler.PREC = np.empty(0, dtype=np.float64)
    del meta
    if peak_gap != 0 or gap > 1e-5 or match_gap != 0:
        raise RuntimeError("Recomputed cosine, matched-peak counts, or peak counts do not match the pair table.")


def seed_mcs_cache(connection: sqlite3.Connection, base) -> None:
    """Copy MCS rows from earlier caches. Those files are opened read-only."""
    existing = base.stored_pairs(connection)
    inserted = 0
    for path in SEED_CACHES:
        if not path.is_file():
            print(f"Skipping missing MCS seed {path}", flush=True)
            continue
        source = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        rows = []
        query = (
            "SELECT smiles_a, smiles_b, smarts, num_atoms, num_bonds, canceled, error FROM mcs"
        )
        for record in source.execute(query):
            key = (record[0], record[1])
            if key in existing:
                continue
            rows.append(record)
            existing.add(key)
        source.close()
        if rows:
            base.write_batch(connection, rows)
            inserted += len(rows)
        print(f"Seeded {len(rows):,} MCS rows from {path}", flush=True)
    print(f"MCS cache now holds {len(existing):,} rows after seeding {inserted:,}", flush=True)


def directed_inchi(frame: pd.DataFrame) -> np.ndarray:
    inchi = np.empty((len(frame), 2), dtype="U14")
    inchi[:, 0] = frame["inchikey14_1"].astype(str).to_numpy()
    inchi[:, 1] = frame["inchikey14_2"].astype(str).to_numpy()
    if inchi.dtype != np.dtype("U14"):
        raise RuntimeError(f"inchi_pairs dtype is {inchi.dtype}")
    # A few source InChIKey fields are shorter than 14 characters. U14 stores
    # them without padding them into a different key. Longer values would be truncated.
    lengths = np.char.str_len(inchi)
    if np.any(lengths > 14):
        raise RuntimeError("An InChIKey connectivity block is longer than 14 characters.")
    return inchi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.timeout <= 0 or args.workers < 1:
        parser.error("--timeout and --workers must be positive")
    return args


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass
    if not args.pairs.is_file():
        raise FileNotFoundError(args.pairs)
    pairs = pd.read_csv(args.pairs, sep="\t", low_memory=False)
    required = {
        "smiles_1",
        "smiles_2",
        "inchikey14_1",
        "inchikey14_2",
        "modified_cosine",
        "n_matched",
        "tanimoto",
        "pair_id",
        "spectrum_1_row",
        "spectrum_2_row",
        "n_peaks_1",
        "n_peaks_2",
        "precursor_mz_1",
        "precursor_mz_2",
    }
    missing = required - set(pairs.columns)
    if missing:
        raise KeyError(f"pair table is missing {sorted(missing)}")
    print(f"Loaded {len(pairs):,} spectrum pairs from {args.pairs}", flush=True)
    check_tanimoto(pairs)
    sampler = load_module(SAMPLER_PATH, "matched_peaks_sample_joint_pairs")
    check_cosine_matches_and_peaks(pairs, sampler, args.workers)

    base = load_module(COSINE_METRICS_PATH, "spectra_first_compute_metrics")
    unique_pairs = []
    seen = set()
    for smile_1, smile_2 in zip(pairs["smiles_1"].astype(str), pairs["smiles_2"].astype(str)):
        key = base.unordered_pair(smile_1, smile_2)
        if key in seen or not key[0] or not key[1]:
            continue
        seen.add(key)
        unique_pairs.append(key)

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    connection = base.connect(cache_dir / "mcs_by_smiles_pair.sqlite")
    seed_mcs_cache(connection, base)
    started = time.perf_counter()
    base.score_mcs(unique_pairs, connection, args.timeout, args.workers)
    mcs = base.load_mcs(connection)
    print(f"MCS table has {len(mcs):,} unordered SMILES pairs", flush=True)

    mol_cache: dict = {}
    smarts_cache: dict = {}
    rss = np.empty(len(pairs), dtype=np.float64)
    n_reference_atoms = np.empty(len(pairs), dtype=np.int32)
    mcs_atoms = np.empty(len(pairs), dtype=np.int32)
    canceled = np.zeros(len(pairs), dtype=bool)
    errors: list[str] = []
    for i, row in enumerate(pairs.itertuples(index=False)):
        record = mcs.get(base.unordered_pair(str(row.smiles_1), str(row.smiles_2)))
        if record is None:
            rss[i] = np.nan
            n_reference_atoms[i] = 0
            mcs_atoms[i] = 0
            errors.append("missing_mcs")
            continue
        canceled[i] = bool(record["canceled"])
        mcs_atoms[i] = int(record["num_atoms"])
        rss_value, n_atoms, error = base.reference_rss(str(row.smiles_1), record, mol_cache, smarts_cache)
        rss[i] = rss_value
        n_reference_atoms[i] = n_atoms
        errors.append(error)
        if (i + 1) % 20000 == 0:
            print(f"  scored {i + 1:,} / {len(pairs):,} directed pairs", flush=True)

    metrics = pairs.copy()
    metrics["rss"] = rss
    metrics["n_reference_atoms"] = n_reference_atoms
    metrics["mcs_num_atoms"] = mcs_atoms
    metrics["mcs_canceled"] = canceled
    metrics["error"] = errors
    cosine = metrics["modified_cosine"].to_numpy(dtype=np.float64)
    tanimoto = metrics["tanimoto"].to_numpy(dtype=np.float64)
    kept = (
        metrics["error"].eq("")
        & np.isfinite(tanimoto)
        & np.isfinite(cosine)
        & np.isfinite(metrics["rss"].to_numpy(dtype=np.float64))
    )
    print(
        f"Kept {int(kept.sum()):,} / {len(metrics):,} pairs ({int((~kept).sum()):,} dropped)",
        flush=True,
    )

    tsv_path = cache_dir / "pair_metrics.tsv"
    pkl_path = cache_dir / "pair_metrics.pkl"
    metrics.to_csv(tsv_path, sep="\t", index=False)
    kept_frame = metrics.loc[kept]
    inchi_pairs = directed_inchi(kept_frame)
    payload = {
        "cosine": kept_frame["modified_cosine"].to_numpy(dtype=np.float64),
        "tanimoto": kept_frame["tanimoto"].to_numpy(dtype=np.float64),
        "rss": kept_frame["rss"].to_numpy(dtype=np.float64),
        "n_matched": kept_frame["n_matched"].to_numpy(dtype=np.int32),
        "inchi_pairs": inchi_pairs,
        "pair_id": kept_frame["pair_id"].astype(str).to_numpy(),
        "n_input_pairs": int(len(metrics)),
        "n_kept": int(kept.sum()),
        "n_dropped": int((~kept).sum()),
        "n_mcs_canceled": int(metrics["mcs_canceled"].sum()),
        "fingerprint": "rdkit_binary",
        "fingerprint_nbits": FP_SIZE,
        "rss_definition": "|MCS| / |reference atoms|",
        "reference": "spectrum_1",
        "mcs_timeout_seconds": int(args.timeout),
        "elapsed_seconds": time.perf_counter() - started,
    }
    if payload["inchi_pairs"].dtype != np.dtype("U14"):
        raise RuntimeError(f"inchi_pairs dtype is {payload['inchi_pairs'].dtype}")
    with pkl_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    summary = {
        "n_input_pairs": payload["n_input_pairs"],
        "n_kept": payload["n_kept"],
        "n_dropped": payload["n_dropped"],
        "n_mcs_canceled": payload["n_mcs_canceled"],
        "fingerprint": payload["fingerprint"],
        "fingerprint_nbits": payload["fingerprint_nbits"],
        "rss_definition": payload["rss_definition"],
        "reference": payload["reference"],
        "mcs_timeout_seconds": payload["mcs_timeout_seconds"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "metrics_tsv": str(tsv_path),
        "metrics_pkl": str(pkl_path),
        "error_counts": metrics.loc[~kept, "error"].value_counts().to_dict(),
    }
    (cache_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {tsv_path}", flush=True)
    print(f"Wrote {pkl_path}", flush=True)
    for name in ("tanimoto", "rss", "cosine"):
        values = payload[name]
        if len(values) == 0:
            print(f"{name:10s}  empty", flush=True)
            continue
        print(
            f"{name:10s}  min={values.min():.4f}  max={values.max():.4f}  mean={values.mean():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
