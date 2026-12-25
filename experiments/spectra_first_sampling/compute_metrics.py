#!/usr/bin/env python3
"""Tanimoto similarity and RSS for the modified-cosine sample.

Tanimoto similarity is the RDKit binary fingerprint Tanimoto (4,096 bits),
the fingerprint used for the RSS figures. RSS is |MCS| / |reference atoms|.
The reference is spectrum 1 of each sampled pair. The maximum common
substructure uses element comparison, exact bond order, ring-to-ring
matching, and complete rings only.

Example::

    python compute_metrics.py
    python compute_metrics.py --workers 32 --timeout 10
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_PAIRS = Path("/data/molhighlighter_yan/data/spectra_first_sampling/pairs.tsv")
CACHE_DIR = EXPERIMENT_DIR / "cache"
SQLITE_NAME = "mcs_by_smiles_pair.sqlite"
METRICS_TSV = "pair_metrics.tsv"
METRICS_PKL = "pair_metrics.pkl"
SUMMARY_NAME = "metrics_summary.json"

FP_SIZE = 4096


def unordered_pair(smiles_a: str, smiles_b: str) -> tuple[str, str]:
    if smiles_a <= smiles_b:
        return smiles_a, smiles_b
    return smiles_b, smiles_a


def find_mcs(smiles_a: str, smiles_b: str, timeout: int) -> dict:
    """MCS record for one unordered SMILES pair."""
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        which = "a" if mol_a is None else "b"
        return {
            "smarts": "",
            "num_atoms": 0,
            "num_bonds": 0,
            "canceled": False,
            "error": f"unparsed_smiles_{which}",
        }
    try:
        result = rdFMCS.FindMCS(
            [mol_a, mol_b],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=int(timeout),
        )
    except Exception as exc:
        return {
            "smarts": "",
            "num_atoms": 0,
            "num_bonds": 0,
            "canceled": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "smarts": result.smartsString or "",
        "num_atoms": int(result.numAtoms),
        "num_bonds": int(result.numBonds),
        "canceled": bool(result.canceled),
        "error": "",
    }


def _worker(task: tuple[str, str, int]) -> tuple[str, str, dict]:
    smiles_a, smiles_b, timeout = task
    return smiles_a, smiles_b, find_mcs(smiles_a, smiles_b, timeout)


def _init_worker() -> None:
    RDLogger.DisableLog("rdApp.*")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS mcs (
            smiles_a TEXT NOT NULL,
            smiles_b TEXT NOT NULL,
            smarts TEXT NOT NULL,
            num_atoms INTEGER NOT NULL,
            num_bonds INTEGER NOT NULL,
            canceled INTEGER NOT NULL,
            error TEXT NOT NULL,
            PRIMARY KEY (smiles_a, smiles_b)
        )
        """
    )
    connection.commit()
    return connection


def stored_pairs(connection: sqlite3.Connection) -> set[tuple[str, str]]:
    return {
        (smiles_a, smiles_b)
        for smiles_a, smiles_b in connection.execute("SELECT smiles_a, smiles_b FROM mcs")
    }


def write_batch(connection: sqlite3.Connection, rows: list[tuple]) -> None:
    connection.executemany(
        """
        INSERT OR REPLACE INTO mcs (
            smiles_a, smiles_b, smarts, num_atoms, num_bonds, canceled, error
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.commit()


def score_mcs(pairs: list[tuple[str, str]], connection: sqlite3.Connection, timeout: int, workers: int) -> None:
    done = stored_pairs(connection)
    pending = [pair for pair in pairs if pair not in done]
    print(
        f"MCS pairs={len(pairs):,}  already_stored={len(pairs) - len(pending):,}  "
        f"pending={len(pending):,}  workers={workers}  timeout={timeout}s",
        flush=True,
    )
    if not pending:
        return
    started = time.perf_counter()
    scored = 0
    batch: list[tuple] = []
    tasks = ((smiles_a, smiles_b, timeout) for smiles_a, smiles_b in pending)
    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        for smiles_a, smiles_b, record in pool.imap_unordered(_worker, tasks, chunksize=4):
            batch.append(
                (
                    smiles_a,
                    smiles_b,
                    record["smarts"],
                    record["num_atoms"],
                    record["num_bonds"],
                    int(record["canceled"]),
                    record["error"],
                )
            )
            scored += 1
            if len(batch) >= 500:
                write_batch(connection, batch)
                batch.clear()
                elapsed = time.perf_counter() - started
                rate = scored / elapsed if elapsed else 0.0
                remaining = (len(pending) - scored) / rate if rate else 0.0
                print(
                    f"  stored {scored:,}/{len(pending):,}  {rate:.1f} pairs/s  "
                    f"eta {remaining / 60:.1f} min",
                    flush=True,
                )
    if batch:
        write_batch(connection, batch)


def load_mcs(connection: sqlite3.Connection) -> dict[tuple[str, str], dict]:
    mapping = {}
    query = "SELECT smiles_a, smiles_b, smarts, num_atoms, num_bonds, canceled, error FROM mcs"
    for smiles_a, smiles_b, smarts, num_atoms, num_bonds, canceled, error in connection.execute(query):
        mapping[(smiles_a, smiles_b)] = {
            "smarts": smarts,
            "num_atoms": int(num_atoms),
            "num_bonds": int(num_bonds),
            "canceled": bool(canceled),
            "error": error,
        }
    return mapping


def fingerprint_tanimoto(smiles: list[str]) -> dict[str, object]:
    """One RDKit fingerprint per SMILES. Unparsed structures map to None."""
    generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=FP_SIZE)
    fingerprints = {}
    for smile in smiles:
        if smile in fingerprints:
            continue
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            fingerprints[smile] = None
            continue
        fingerprints[smile] = generator.GetFingerprint(mol)
    return fingerprints


def reference_rss(smiles_ref: str, record: dict, mol_cache: dict, smarts_cache: dict) -> tuple[float, int, str]:
    """RSS of one directed pair. Returns (rss, n_reference_atoms, error)."""
    if record["error"]:
        return np.nan, 0, record["error"]
    if not record["smarts"]:
        return np.nan, 0, "empty_smarts"
    mol = mol_cache.get(smiles_ref)
    if mol is None and smiles_ref not in mol_cache:
        mol = Chem.MolFromSmiles(smiles_ref)
        mol_cache[smiles_ref] = mol
    else:
        mol = mol_cache[smiles_ref]
    if mol is None:
        return np.nan, 0, "unparsed_reference"
    n_atoms = int(mol.GetNumAtoms())
    if n_atoms == 0:
        return np.nan, 0, "no_reference_atoms"
    pattern = smarts_cache.get(record["smarts"])
    if pattern is None and record["smarts"] not in smarts_cache:
        pattern = Chem.MolFromSmarts(record["smarts"])
        smarts_cache[record["smarts"]] = pattern
    else:
        pattern = smarts_cache[record["smarts"]]
    if pattern is None:
        return np.nan, n_atoms, "unparsed_smarts"
    match = mol.GetSubstructMatch(pattern)
    if not match:
        return np.nan, n_atoms, "smarts_not_in_reference"
    return len(match) / n_atoms, n_atoms, ""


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
    required = {"smiles_1", "smiles_2", "inchikey14_1", "inchikey14_2", "modified_cosine", "pair_id"}
    missing = required - set(pairs.columns)
    if missing:
        raise KeyError(f"pair table is missing {sorted(missing)}")
    print(f"Loaded {len(pairs):,} spectrum pairs from {args.pairs}", flush=True)

    unique_pairs = []
    seen = set()
    for smiles_1, smiles_2 in zip(pairs["smiles_1"].astype(str), pairs["smiles_2"].astype(str)):
        key = unordered_pair(smiles_1, smiles_2)
        if key in seen or not key[0] or not key[1]:
            continue
        seen.add(key)
        unique_pairs.append(key)

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    connection = connect(cache_dir / SQLITE_NAME)
    started = time.perf_counter()
    score_mcs(unique_pairs, connection, args.timeout, args.workers)
    mcs = load_mcs(connection)
    print(f"MCS table has {len(mcs):,} unordered SMILES pairs", flush=True)

    smiles = pd.unique(pd.concat([pairs["smiles_1"], pairs["smiles_2"]], ignore_index=True).astype(str))
    print(f"Fingerprints for {len(smiles):,} SMILES", flush=True)
    fingerprints = fingerprint_tanimoto([str(smile) for smile in smiles])

    mol_cache: dict = {}
    smarts_cache: dict = {}
    tanimoto = np.empty(len(pairs), dtype=np.float64)
    rss = np.empty(len(pairs), dtype=np.float64)
    n_reference_atoms = np.empty(len(pairs), dtype=np.int32)
    mcs_atoms = np.empty(len(pairs), dtype=np.int32)
    canceled = np.zeros(len(pairs), dtype=bool)
    errors: list[str] = []
    for i, row in enumerate(pairs.itertuples(index=False)):
        smile_ref = str(row.smiles_1)
        smile_query = str(row.smiles_2)
        fp_ref = fingerprints.get(smile_ref)
        fp_query = fingerprints.get(smile_query)
        if fp_ref is None or fp_query is None:
            tanimoto[i] = np.nan
        else:
            tanimoto[i] = float(DataStructs.TanimotoSimilarity(fp_ref, fp_query))
        record = mcs.get(unordered_pair(smile_ref, smile_query))
        if record is None:
            rss[i] = np.nan
            n_reference_atoms[i] = 0
            mcs_atoms[i] = 0
            errors.append("missing_mcs")
            continue
        canceled[i] = bool(record["canceled"])
        mcs_atoms[i] = int(record["num_atoms"])
        rss_value, n_atoms, error = reference_rss(smile_ref, record, mol_cache, smarts_cache)
        rss[i] = rss_value
        n_reference_atoms[i] = n_atoms
        errors.append(error)
        if (i + 1) % 5000 == 0:
            print(f"  scored {i + 1:,} / {len(pairs):,} directed pairs", flush=True)

    metrics = pairs.copy()
    metrics["tanimoto"] = tanimoto
    metrics["rss"] = rss
    metrics["n_reference_atoms"] = n_reference_atoms
    metrics["mcs_num_atoms"] = mcs_atoms
    metrics["mcs_canceled"] = canceled
    metrics["error"] = errors
    kept = metrics["error"].eq("") & np.isfinite(metrics["tanimoto"]) & np.isfinite(metrics["rss"])
    print(
        f"Kept {int(kept.sum()):,} / {len(metrics):,} pairs "
        f"({int((~kept).sum()):,} dropped)",
        flush=True,
    )

    tsv_path = cache_dir / METRICS_TSV
    pkl_path = cache_dir / METRICS_PKL
    metrics.to_csv(tsv_path, sep="\t", index=False)
    kept_frame = metrics.loc[kept]
    payload = {
        "cosine": kept_frame["modified_cosine"].to_numpy(dtype=np.float64),
        "tanimoto": kept_frame["tanimoto"].to_numpy(dtype=np.float64),
        "rss": kept_frame["rss"].to_numpy(dtype=np.float64),
        "inchi_pairs": np.column_stack(
            [
                kept_frame["inchikey14_1"].astype(str).to_numpy(),
                kept_frame["inchikey14_2"].astype(str).to_numpy(),
            ]
        ),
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
    with pkl_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    summary = {
        key: payload[key]
        for key in (
            "n_input_pairs",
            "n_kept",
            "n_dropped",
            "n_mcs_canceled",
            "fingerprint",
            "fingerprint_nbits",
            "rss_definition",
            "reference",
            "mcs_timeout_seconds",
            "elapsed_seconds",
        )
    }
    summary["metrics_tsv"] = str(tsv_path)
    summary["metrics_pkl"] = str(pkl_path)
    summary["error_counts"] = metrics.loc[~kept, "error"].value_counts().to_dict()
    (cache_dir / SUMMARY_NAME).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {tsv_path}", flush=True)
    print(f"Wrote {pkl_path}", flush=True)
    for name in ("tanimoto", "rss", "cosine"):
        values = payload[name]
        print(
            f"{name:10s}  min={values.min():.4f}  max={values.max():.4f}  mean={values.mean():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
