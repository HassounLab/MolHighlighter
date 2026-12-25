#!/usr/bin/env python3
"""Sample spectrum pairs evenly across modified cosine similarity.

The MS2DeepScore pair generator balances molecule pairs across Tanimoto
bins, separately for each train, validation, and test split. This script
balances spectrum pairs across modified cosine instead, and it keeps every
fold in one pool. The pairs are not used to train a model, so a split is
not needed.

A pair is two spectra whose 14-character InChIKey connectivity blocks
differ. Modified cosine is the greedy score used for the RSS figures:
tolerance 0.1 Da, intensity power 1, mz power 0, no noise filter, and
precursor peaks retained (pre-1.0 matchms ``ModifiedCosine`` defaults).

Bins are the ten intervals [0.0, 0.1), ..., [0.8, 0.9), [0.9, 1.0]. Each
bin keeps the same number of spectrum pairs. A molecule pair is assigned
to the bin of its first accepted spectrum pair, and later spectrum pairs
of that molecule pair are kept only when they fall in that same bin.

Example::

    python sample_modified_cosine_pairs.py
    python sample_modified_cosine_pairs.py --pairs-per-bin 2000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

SOURCE_SPECTRA = Path("/data/molhighlighter_yan/data/ms2deepscore/data.tsv")
OUTPUT_DIR = Path(__file__).resolve().parent
PAIRS_NAME = "pairs.tsv"
SUMMARY_NAME = "sampling_summary.json"

TOLERANCE = 0.1
N_BINS = 10
BIN_EDGES = np.linspace(0.0, 1.0, N_BINS + 1)

# Filled in the parent before the workers are forked. Workers inherit them.
MZ: list[np.ndarray] = []
INTEN: list[np.ndarray] = []
PREC: np.ndarray = np.empty(0, dtype=np.float64)


@njit(cache=False, nogil=True)
def _count_matches(mz1, mz2, tol, shift):
    n = 0
    lowest = 0
    n2 = mz2.shape[0]
    for i in range(mz1.shape[0]):
        mz = mz1[i]
        lo = mz - tol
        hi = mz + tol
        for j in range(lowest, n2):
            mz2s = mz2[j] + shift
            if mz2s > hi:
                break
            if mz2s < lo:
                lowest = j + 1
            else:
                n += 1
    return n


@njit(cache=False, nogil=True)
def _fill_matches(mz1, i1, mz2, i2, tol, shift, idx1, idx2, prod, offset):
    lowest = 0
    n2 = mz2.shape[0]
    k = offset
    for i in range(mz1.shape[0]):
        mz = mz1[i]
        lo = mz - tol
        hi = mz + tol
        inten1 = i1[i]
        for j in range(lowest, n2):
            mz2s = mz2[j] + shift
            if mz2s > hi:
                break
            if mz2s < lo:
                lowest = j + 1
            else:
                idx1[k] = i
                idx2[k] = j
                prod[k] = inten1 * i2[j]
                k += 1
    return k


@njit(cache=False, nogil=True)
def modified_cosine(mz1, i1, mz2, i2, prec1, prec2, tol):
    """Greedy modified cosine used by pre-1.0 matchms ModifiedCosine."""
    n1 = mz1.shape[0]
    n2 = mz2.shape[0]
    if n1 == 0 or n2 == 0:
        return 0.0
    norm1 = 0.0
    for i in range(n1):
        norm1 += i1[i] * i1[i]
    norm2 = 0.0
    for i in range(n2):
        norm2 += i2[i] * i2[i]
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    shift = prec1 - prec2
    total = _count_matches(mz1, mz2, tol, 0.0) + _count_matches(mz1, mz2, tol, shift)
    if total == 0:
        return 0.0
    idx1 = np.empty(total, dtype=np.int32)
    idx2 = np.empty(total, dtype=np.int32)
    prod = np.empty(total, dtype=np.float64)
    filled = _fill_matches(mz1, i1, mz2, i2, tol, 0.0, idx1, idx2, prod, 0)
    _fill_matches(mz1, i1, mz2, i2, tol, shift, idx1, idx2, prod, filled)
    order = np.argsort(prod)[::-1]
    used1 = np.zeros(n1, dtype=np.uint8)
    used2 = np.zeros(n2, dtype=np.uint8)
    score = 0.0
    for t in range(total):
        p = order[t]
        a = idx1[p]
        b = idx2[p]
        if used1[a] == 0 and used2[b] == 0:
            used1[a] = 1
            used2[b] = 1
            score += prod[p]
    return score / np.sqrt(norm1 * norm2)


def _score_batch(index_pairs: np.ndarray) -> np.ndarray:
    """Score reference→query pairs. ``index_pairs`` has shape (n, 2)."""
    scores = np.empty(index_pairs.shape[0], dtype=np.float64)
    for k in range(index_pairs.shape[0]):
        i = int(index_pairs[k, 0])
        j = int(index_pairs[k, 1])
        scores[k] = modified_cosine(
            MZ[i], INTEN[i], MZ[j], INTEN[j], PREC[i], PREC[j], TOLERANCE
        )
    return scores


def cosine_bin(score: float) -> int:
    """Left-closed bins of width 0.1. The top bin includes 1."""
    if score >= 1.0:
        return N_BINS - 1
    if score < 0.0:
        return 0
    return int(score * N_BINS)


def bin_label(bin_id: int) -> str:
    right = "]" if bin_id == N_BINS - 1 else ")"
    return f"[{bin_id / N_BINS:.1f}, {(bin_id + 1) / N_BINS:.1f}{right}"


def load_spectra(path: Path) -> dict:
    """Load peak arrays and the columns needed to write the pair table."""
    global MZ, INTEN, PREC
    print(f"Loading spectra from {path}", flush=True)
    started = time.perf_counter()
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=[
            "identifier",
            "mzs",
            "intensities",
            "smiles",
            "inchikey",
            "precursor_mz",
            "fold",
        ],
        low_memory=False,
    )
    n = len(frame)
    mz_list: list[np.ndarray] = []
    inten_list: list[np.ndarray] = []
    n_peaks = np.empty(n, dtype=np.int32)
    identifiers = frame["identifier"].astype(str).to_numpy()
    smiles = frame["smiles"].astype(str).to_numpy()
    folds = frame["fold"].astype(str).to_numpy()
    inchikey14 = frame["inchikey"].astype(str).str.slice(0, 14).to_numpy()
    precursor = frame["precursor_mz"].to_numpy(dtype=np.float64, copy=True)
    for i, row in enumerate(frame.itertuples(index=False)):
        mz = np.fromstring(row.mzs, sep=",", dtype=np.float64)
        inten = np.fromstring(row.intensities, sep=",", dtype=np.float64)
        if mz.size:
            order = np.argsort(mz, kind="mergesort")
            mz = np.ascontiguousarray(mz[order])
            inten = np.ascontiguousarray(inten[order])
        else:
            mz = np.empty(0, dtype=np.float64)
            inten = np.empty(0, dtype=np.float64)
        mz_list.append(mz)
        inten_list.append(inten)
        n_peaks[i] = mz.size
        if (i + 1) % 50000 == 0:
            print(f"  parsed {i + 1:,} / {n:,} spectra", flush=True)
    MZ = mz_list
    INTEN = inten_list
    PREC = precursor
    # Compile before forking so each worker does not compile again.
    modified_cosine(
        np.array([50.0, 100.0]),
        np.array([0.2, 1.0]),
        np.array([50.05, 120.0]),
        np.array([0.4, 0.5]),
        200.0,
        180.0,
        TOLERANCE,
    )
    print(
        f"Loaded {n:,} spectra in {time.perf_counter() - started:.1f}s "
        f"({pd.Series(inchikey14).nunique():,} molecules)",
        flush=True,
    )
    return {
        "identifier": identifiers,
        "smiles": smiles,
        "fold": folds,
        "inchikey14": inchikey14,
        "n_peaks": n_peaks,
        "precursor_mz": precursor,
    }


def draw_candidates(rng: np.random.Generator, n_draw: int, n_spectra: int, ik_codes: np.ndarray):
    """Random distinct spectra of different molecules, in a random direction."""
    left = rng.integers(0, n_spectra, size=n_draw, dtype=np.int32)
    right = rng.integers(0, n_spectra, size=n_draw, dtype=np.int32)
    swap = rng.random(n_draw) < 0.5
    ref = np.where(swap, right, left).astype(np.int32, copy=False)
    query = np.where(swap, left, right).astype(np.int32, copy=False)
    keep = (ref != query) & (ik_codes[ref] != ik_codes[query])
    return np.column_stack((ref[keep], query[keep]))


def sample_extra_pairs(
    rng: np.random.Generator,
    ref_specs: np.ndarray,
    query_specs: np.ndarray,
    ref: int,
    query: int,
    n_draw: int,
) -> np.ndarray:
    """Other spectrum pairs of the same two molecules, excluding the seed pair.

    The reference molecule stays the reference, matching the seed pair's direction.
    """
    if n_draw < 1 or (ref_specs.size == 1 and query_specs.size == 1):
        return np.empty((0, 2), dtype=np.int32)
    left = rng.choice(ref_specs, size=n_draw, replace=True)
    right = rng.choice(query_specs, size=n_draw, replace=True)
    seed_lo = min(ref, query)
    seed_hi = max(ref, query)
    is_seed = (np.minimum(left, right) == seed_lo) & (np.maximum(left, right) == seed_hi)
    keep = ~is_seed & (left != right)
    if not np.any(keep):
        return np.empty((0, 2), dtype=np.int32)
    pairs = np.column_stack((left[keep], right[keep])).astype(np.int32, copy=False)
    # Deduplicate by the two spectrum indexes. Indexes stay below 2**31.
    keys = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.int64) * np.int64(2**31) + np.maximum(
        pairs[:, 0], pairs[:, 1]
    )
    _, unique_idx = np.unique(keys, return_index=True)
    return pairs[np.sort(unique_idx)]


def accept_pair(record: dict, accepted: list[dict], bin_counts: np.ndarray) -> None:
    accepted.append(record)
    bin_counts[record["cosine_bin"]] += 1


def run_sampling(args: argparse.Namespace, meta: dict) -> tuple[list[dict], dict]:
    n_spectra = len(meta["identifier"])
    ik_codes, _uniques = pd.factorize(meta["inchikey14"], sort=False)
    ik_codes = np.asarray(ik_codes, dtype=np.int32)
    spectra_by_molecule: dict[int, np.ndarray] = defaultdict(list)
    for index, code in enumerate(ik_codes.tolist()):
        spectra_by_molecule[code].append(index)
    spectra_by_molecule = {code: np.asarray(rows, dtype=np.int32) for code, rows in spectra_by_molecule.items()}

    rng = np.random.default_rng(args.seed)
    quota = int(args.pairs_per_bin)
    bin_counts = np.zeros(N_BINS, dtype=np.int64)
    molecule_bin: dict[tuple[int, int], int] = {}
    molecule_count: dict[tuple[int, int], int] = {}
    seen_spectra: set[tuple[int, int]] = set()
    accepted: list[dict] = []
    n_evaluated = 0
    n_rejected_cap = 0
    n_rejected_other_bin = 0
    started = time.perf_counter()

    def try_accept(ref: int, query: int, score: float, from_extra: bool) -> bool:
        nonlocal n_rejected_cap, n_rejected_other_bin
        score = float(score)
        if not np.isfinite(score):
            return False
        score = min(max(score, 0.0), 1.0)
        bin_id = cosine_bin(score)
        if bin_counts[bin_id] >= quota:
            return False
        spec_key = (ref, query) if ref < query else (query, ref)
        if spec_key in seen_spectra:
            return False
        mol_key = (int(ik_codes[ref]), int(ik_codes[query]))
        if mol_key[0] > mol_key[1]:
            mol_key = (mol_key[1], mol_key[0])
        assigned = molecule_bin.get(mol_key)
        if assigned is not None and assigned != bin_id:
            n_rejected_other_bin += 1
            return False
        if molecule_count.get(mol_key, 0) >= args.max_per_molecule_pair:
            n_rejected_cap += 1
            return False
        seen_spectra.add(spec_key)
        molecule_bin[mol_key] = bin_id
        molecule_count[mol_key] = molecule_count.get(mol_key, 0) + 1
        accept_pair(
            {
                "ref": int(ref),
                "query": int(query),
                "modified_cosine": score,
                "cosine_bin": int(bin_id),
                "from_extra": from_extra,
            },
            accepted,
            bin_counts,
        )
        return True

    workers = max(1, int(args.workers))
    print(
        f"Sampling {quota:,} spectrum pairs in each of {N_BINS} modified-cosine bins "
        f"with {workers} workers",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while int(bin_counts.min()) < quota and n_evaluated < args.max_evaluations:
            candidates = draw_candidates(rng, args.batch_size, n_spectra, ik_codes)
            if candidates.size == 0:
                continue
            splits = np.array_split(candidates, workers)
            splits = [part for part in splits if len(part)]
            scored_parts = list(pool.map(_score_batch, splits))
            scores = np.concatenate(scored_parts)
            n_evaluated += int(scores.size)
            order = rng.permutation(scores.size)
            for position in order:
                ref = int(candidates[position, 0])
                query = int(candidates[position, 1])
                if not try_accept(ref, query, scores[position], from_extra=False):
                    continue
                ref_code = int(ik_codes[ref])
                query_code = int(ik_codes[query])
                mol_key = (ref_code, query_code) if ref_code < query_code else (query_code, ref_code)
                if molecule_count.get(mol_key, 0) >= args.max_per_molecule_pair:
                    continue
                extras = sample_extra_pairs(
                    rng,
                    spectra_by_molecule[ref_code],
                    spectra_by_molecule[query_code],
                    ref,
                    query,
                    args.extra_draws,
                )
                if len(extras) == 0:
                    continue
                extra_scores = _score_batch(extras)
                extra_order = rng.permutation(len(extras))
                for extra_position in extra_order:
                    try_accept(
                        int(extras[extra_position, 0]),
                        int(extras[extra_position, 1]),
                        extra_scores[extra_position],
                        from_extra=True,
                    )
            elapsed = time.perf_counter() - started
            print(
                f"  evaluated {n_evaluated:,}  kept {len(accepted):,}  "
                f"bins {bin_counts.tolist()}  {n_evaluated / elapsed:,.0f} scores/s",
                flush=True,
            )
            if int(bin_counts.min()) >= quota:
                break

    elapsed = time.perf_counter() - started
    summary = {
        "source_spectra": str(args.input.resolve()),
        "n_spectra": int(n_spectra),
        "n_molecules": int(pd.Series(meta["inchikey14"]).nunique()),
        "pairs_per_bin": quota,
        "n_bins": N_BINS,
        "bin_edges": BIN_EDGES.tolist(),
        "bin_labels": [bin_label(i) for i in range(N_BINS)],
        "bin_counts": bin_counts.astype(int).tolist(),
        "n_spectrum_pairs": len(accepted),
        "n_molecule_pairs": len(molecule_bin),
        "n_evaluated": int(n_evaluated),
        "n_rejected_molecule_cap": int(n_rejected_cap),
        "n_rejected_other_bin": int(n_rejected_other_bin),
        "n_from_extra_spectra": int(sum(row["from_extra"] for row in accepted)),
        "max_per_molecule_pair": int(args.max_per_molecule_pair),
        "max_evaluations": int(args.max_evaluations),
        "random_seed": int(args.seed),
        "workers": workers,
        "elapsed_seconds": elapsed,
        "stopped_reason": "bins_full" if int(bin_counts.min()) >= quota else "max_evaluations",
        "unfilled_bins": [bin_label(i) for i, count in enumerate(bin_counts) if count < quota],
        "modified_cosine": {
            "method": "greedy pre-1.0 matchms ModifiedCosine",
            "tolerance_da": TOLERANCE,
            "mz_power": 0,
            "intensity_power": 1,
            "noise_filter": False,
            "precursor_peaks": "retained",
            "same_inchikey_pairs": False,
            "folds": "all folds pooled; no train/validation/test split",
        },
    }
    return accepted, summary


def write_pairs(accepted: list[dict], meta: dict, path: Path) -> None:
    rows = []
    for pair_index, item in enumerate(accepted):
        ref = item["ref"]
        query = item["query"]
        rows.append(
            {
                "pair_id": f"pair_{pair_index:08d}",
                "spectrum_1_id": meta["identifier"][ref],
                "spectrum_2_id": meta["identifier"][query],
                "spectrum_1_row": ref,
                "spectrum_2_row": query,
                "inchikey14_1": meta["inchikey14"][ref],
                "inchikey14_2": meta["inchikey14"][query],
                "smiles_1": meta["smiles"][ref],
                "smiles_2": meta["smiles"][query],
                "precursor_mz_1": meta["precursor_mz"][ref],
                "precursor_mz_2": meta["precursor_mz"][query],
                "n_peaks_1": int(meta["n_peaks"][ref]),
                "n_peaks_2": int(meta["n_peaks"][query]),
                "fold_1": meta["fold"][ref],
                "fold_2": meta["fold"][query],
                "modified_cosine": item["modified_cosine"],
                "cosine_bin": item["cosine_bin"],
                "cosine_bin_label": bin_label(item["cosine_bin"]),
            }
        )
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)
    print(f"Wrote {len(frame):,} spectrum pairs to {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE_SPECTRA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--pairs-per-bin", type=int, default=2000)
    parser.add_argument(
        "--max-per-molecule-pair",
        type=int,
        default=4,
        help="Maximum spectrum pairs kept for one unordered molecule pair.",
    )
    parser.add_argument(
        "--extra-draws",
        type=int,
        default=12,
        help="Extra spectrum pairs tried after a molecule pair is first accepted.",
    )
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--max-evaluations", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.pairs_per_bin < 1:
        parser.error("--pairs-per-bin must be positive")
    if args.max_per_molecule_pair < 1:
        parser.error("--max-per-molecule-pair must be positive")
    if args.batch_size < 1 or args.max_evaluations < 1 or args.workers < 1:
        parser.error("--batch-size, --max-evaluations, and --workers must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass
    meta = load_spectra(args.input.resolve())
    accepted, summary = run_sampling(args, meta)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir / PAIRS_NAME
    summary_path = output_dir / SUMMARY_NAME
    write_pairs(accepted, meta, pairs_path)
    summary["pairs_tsv"] = str(pairs_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {summary_path}", flush=True)
    print(
        f"Stopped because {summary['stopped_reason']}. "
        f"Bin counts: {summary['bin_counts']}",
        flush=True,
    )
    if summary["unfilled_bins"]:
        print(f"Unfilled bins: {summary['unfilled_bins']}", flush=True)


if __name__ == "__main__":
    main()
