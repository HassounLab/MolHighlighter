#!/usr/bin/env python3
"""Sample spectrum pairs on a joint matched-peak and modified-cosine grid.

Each cell is one matched-peak bin and one modified-cosine bin. Matched-peak
bins are 1-2, 3-5, 6-10, 11-20, and 21+. Cosine bins are the ten intervals
[0.0, 0.1), ..., [0.8, 0.9), [0.9, 1.0]. A cell keeps at most
``--pairs-per-cell`` spectrum pairs, and an unordered molecule pair keeps at
most ``--max-per-molecule-pair`` spectrum pairs in that cell. Folds stay in
one pool. Pairs with zero greedy matches are rejected.

Modified cosine is the greedy pre-1.0 matchms score: tolerance 0.1 Da,
mz power 0, intensity power 1, no noise filter, precursor peaks retained.
``n_matched`` is the one-to-one match count from that same alignment.
Tanimoto is stored on each accepted pair and is used only to propose
candidates.

Example::

    python sample_joint_pairs.py
    python sample_joint_pairs.py --pairs-per-cell 10000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

SOURCE_SPECTRA = Path("/data/molhighlighter_yan/data/ms2deepscore/data.tsv")
OUTPUT_DIR = Path("/data/molhighlighter_yan/data/matched_peaks_cosine_sampling")
COSINE_ONLY_PAIRS = Path("/data/molhighlighter_yan/data/spectra_first_sampling/pairs.tsv")
COSINE_ONLY_COLUMNS = Path(
    "/data/molhighlighter_yan/experiments/spectra_first_sampling/cache/pair_distribution_columns.tsv"
)
COSINE_ONLY_METRICS = Path(
    "/data/molhighlighter_yan/experiments/spectra_first_sampling/cache/pair_metrics.tsv"
)
PAIRS_NAME = "pairs.tsv"
SUMMARY_NAME = "sampling_summary.json"

TOLERANCE = 0.1
N_COSINE_BINS = 10
N_TANIMOTO_BINS = 10
FP_SIZE = 4096
FP_WORDS = FP_SIZE // 64
PARTNERS_PER_BIN = 40
STAGE1_BATCH = 20_000
STAGE2_DRAWS = 8

MATCHED_LABELS = ("1-2", "3-5", "6-10", "11-20", "21+")
MATCHED_LO = np.array([1, 3, 6, 11, 21], dtype=np.int32)
MATCHED_HI = np.array([3, 6, 11, 21, -1], dtype=np.int32)
N_MATCHED_BINS = len(MATCHED_LABELS)

# Filled in the parent before workers are forked.
MZ: list[np.ndarray] = []
INTEN: list[np.ndarray] = []
PREC: np.ndarray = np.empty(0, dtype=np.float64)
PACKED: np.ndarray = np.empty((0, FP_WORDS), dtype=np.uint64)
ONBITS: np.ndarray = np.empty(0, dtype=np.int32)

_STATE: dict = {}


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
def modified_cosine_and_matches(mz1, i1, mz2, i2, prec1, prec2, tol):
    """Greedy modified cosine and the one-to-one match count."""
    n1 = mz1.shape[0]
    n2 = mz2.shape[0]
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    norm1 = 0.0
    for i in range(n1):
        norm1 += i1[i] * i1[i]
    norm2 = 0.0
    for i in range(n2):
        norm2 += i2[i] * i2[i]
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0, 0
    shift = prec1 - prec2
    total = _count_matches(mz1, mz2, tol, 0.0) + _count_matches(mz1, mz2, tol, shift)
    if total == 0:
        return 0.0, 0
    idx1 = np.empty(total, dtype=np.int32)
    idx2 = np.empty(total, dtype=np.int32)
    prod = np.empty(total, dtype=np.float64)
    filled = _fill_matches(mz1, i1, mz2, i2, tol, 0.0, idx1, idx2, prod, 0)
    _fill_matches(mz1, i1, mz2, i2, tol, shift, idx1, idx2, prod, filled)
    order = np.argsort(prod)[::-1]
    used1 = np.zeros(n1, dtype=np.uint8)
    used2 = np.zeros(n2, dtype=np.uint8)
    score = 0.0
    n_matched = 0
    for t in range(total):
        p = order[t]
        a = idx1[p]
        b = idx2[p]
        if used1[a] == 0 and used2[b] == 0:
            used1[a] = 1
            used2[b] = 1
            score += prod[p]
            n_matched += 1
    return score / np.sqrt(norm1 * norm2), n_matched


def _score_batch(index_pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score reference→query pairs. ``index_pairs`` has shape (n, 2)."""
    n = index_pairs.shape[0]
    scores = np.empty(n, dtype=np.float64)
    matches = np.empty(n, dtype=np.int32)
    for k in range(n):
        i = int(index_pairs[k, 0])
        j = int(index_pairs[k, 1])
        scores[k], matches[k] = modified_cosine_and_matches(
            MZ[i], INTEN[i], MZ[j], INTEN[j], PREC[i], PREC[j], TOLERANCE
        )
    return scores, matches


def _partner_block(bounds: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    """Keep up to 40 partner indexes in each Tanimoto bin for a slice of molecules."""
    start, end = bounds
    block = end - start
    partner_idx = np.full((block, N_TANIMOTO_BINS, PARTNERS_PER_BIN), -1, dtype=np.int32)
    partner_n = np.zeros((block, N_TANIMOTO_BINS), dtype=np.int16)
    n_mol = PACKED.shape[0]
    chunk = 256
    for offset in range(0, block, chunk):
        c0 = start + offset
        c1 = min(start + offset + chunk, end)
        queries = PACKED[c0:c1]
        q_counts = ONBITS[c0:c1]
        b = c1 - c0
        inter = np.zeros((b, n_mol), dtype=np.uint16)
        for word in range(FP_WORDS):
            bits = np.bitwise_and(queries[:, word, None], PACKED[None, :, word])
            inter += np.bitwise_count(bits).astype(np.uint16)
        union = q_counts.astype(np.int32)[:, None] + ONBITS.astype(np.int32)[None, :]
        union -= inter.astype(np.int32)
        score = np.zeros((b, n_mol), dtype=np.float64)
        positive = union > 0
        score[positive] = inter[positive] / union[positive]
        bins = np.where(
            score >= 1.0, N_TANIMOTO_BINS - 1, np.floor(score * N_TANIMOTO_BINS).astype(np.int32)
        )
        np.clip(bins, 0, N_TANIMOTO_BINS - 1, out=bins)
        rows = np.arange(b)
        bins[rows, c0 + rows] = -1
        for i in range(b):
            row_bins = bins[i]
            for tbin in range(N_TANIMOTO_BINS):
                partners = np.flatnonzero(row_bins == tbin)
                if partners.size == 0:
                    continue
                take = partners[:PARTNERS_PER_BIN]
                partner_n[offset + i, tbin] = np.int16(take.size)
                partner_idx[offset + i, tbin, : take.size] = take
    return start, partner_idx, partner_n


def cosine_bin_label(bin_id: int) -> str:
    right = "]" if bin_id == N_COSINE_BINS - 1 else ")"
    return f"[{bin_id / N_COSINE_BINS:.1f}, {(bin_id + 1) / N_COSINE_BINS:.1f}{right}"


def tanimoto_bin_label(bin_id: int) -> str:
    right = "]" if bin_id == N_TANIMOTO_BINS - 1 else ")"
    return f"[{bin_id / N_TANIMOTO_BINS:.1f}, {(bin_id + 1) / N_TANIMOTO_BINS:.1f}{right}"


def clip_unit(score: float) -> float:
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return float(score)


def cosine_bin_index(score: float) -> int:
    """Left-closed bins of width 0.1. The top bin includes 1."""
    if score >= 1.0:
        return N_COSINE_BINS - 1
    if score < 0.0:
        return 0
    return int(score * N_COSINE_BINS)


def tanimoto_bin_index(score: float) -> int:
    if score >= 1.0:
        return N_TANIMOTO_BINS - 1
    if score < 0.0:
        return 0
    return int(score * N_TANIMOTO_BINS)


def matched_bin_index(n_matched: int) -> int:
    if n_matched < 1:
        return -1
    if n_matched <= 2:
        return 0
    if n_matched <= 5:
        return 1
    if n_matched <= 10:
        return 2
    if n_matched <= 20:
        return 3
    return 4


def spectrum_key(left: int, right: int, n_spectra: int) -> int:
    if left > right:
        left, right = right, left
    return left * n_spectra + right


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
    modified_cosine_and_matches(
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


def verify_stored_cosine(n_check: int = 200) -> None:
    """Replay a prefix of the cosine-only sample. That file is not modified."""
    if not COSINE_ONLY_PAIRS.is_file():
        print("Skipping cosine-only replay; pairs file is absent", flush=True)
        return
    frame = pd.read_csv(COSINE_ONLY_PAIRS, sep="\t", nrows=n_check)
    indexes = np.column_stack(
        [frame["spectrum_1_row"].to_numpy(), frame["spectrum_2_row"].to_numpy()]
    ).astype(np.int32, copy=False)
    scores, matches = _score_batch(indexes)
    stored = frame["modified_cosine"].to_numpy(dtype=np.float64)
    gap = float(np.max(np.abs(scores - stored)))
    print(f"Cosine-only replay max |delta| on {len(frame)} pairs = {gap:.3e}", flush=True)
    if gap > 1e-8:
        raise RuntimeError("Modified cosine does not match the cosine-only sample.")
    if COSINE_ONLY_COLUMNS.is_file():
        columns = pd.read_csv(COSINE_ONLY_COLUMNS, sep="\t")
        merged = frame[["pair_id"]].merge(columns[["pair_id", "n_matched"]], on="pair_id", how="left")
        if merged["n_matched"].isna().any():
            raise RuntimeError("Cosine-only match-count cache is missing a replayed pair.")
        cached = merged["n_matched"].to_numpy(dtype=np.int32)
        if not np.array_equal(matches, cached):
            raise RuntimeError("Replayed matched-peak counts do not match the cosine-only cache.")
        print(f"Cosine-only matched-peak replay matched {len(frame)} pairs", flush=True)
    scores_again, matches_again = _score_batch(indexes)
    if not np.array_equal(matches, matches_again) or float(np.max(np.abs(scores - scores_again))) > 0:
        raise RuntimeError("A fresh matched-peak count did not reproduce the first replay.")


def build_fingerprints(smiles: np.ndarray, ik_codes: np.ndarray):
    """One fingerprint per SMILES, plus a packed matrix of representative molecules."""
    global PACKED, ONBITS
    print("Building RDKit fingerprints", flush=True)
    started = time.perf_counter()
    generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=FP_SIZE)
    unique_smiles, smile_codes = np.unique(smiles, return_inverse=True)
    fingerprints: list = []
    for index, smile in enumerate(unique_smiles.tolist()):
        mol = Chem.MolFromSmiles(smile)
        fingerprints.append(None if mol is None else generator.GetFingerprint(mol))
        if (index + 1) % 10000 == 0:
            print(f"  fingerprinted {index + 1:,} / {len(unique_smiles):,} SMILES", flush=True)
    smile_codes = np.asarray(smile_codes, dtype=np.int32)

    counts = (
        pd.DataFrame({"code": ik_codes, "smiles": smiles})
        .groupby(["code", "smiles"], sort=False)
        .size()
        .reset_index(name="n")
    )
    counts = counts.sort_values(["code", "n", "smiles"], ascending=[True, False, True])
    representatives = counts.drop_duplicates("code", keep="first")
    n_mol = int(ik_codes.max()) + 1
    rep_smiles = np.empty(n_mol, dtype=object)
    rep_smiles[representatives["code"].to_numpy()] = representatives["smiles"].to_numpy()
    smile_index = {smile: index for index, smile in enumerate(unique_smiles.tolist())}

    packed = np.zeros((n_mol, FP_WORDS), dtype=np.uint64)
    onbits = np.zeros(n_mol, dtype=np.int32)
    for code, smile in enumerate(rep_smiles.tolist()):
        fp = fingerprints[smile_index[smile]]
        if fp is None:
            continue
        bits = np.zeros((FP_SIZE,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, bits)
        packed[code] = np.ascontiguousarray(np.packbits(bits).view(np.uint64))
        onbits[code] = int(fp.GetNumOnBits())
    recounted = np.bitwise_count(packed).sum(axis=1).astype(np.int32)
    if not np.array_equal(recounted, onbits):
        raise RuntimeError("Packed fingerprint popcounts do not match RDKit.")
    PACKED = packed
    ONBITS = onbits
    print(
        f"Fingerprints for {len(unique_smiles):,} SMILES and {n_mol:,} representatives "
        f"in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    verify_stored_tanimoto(fingerprints, unique_smiles)
    verify_packed_tanimoto(fingerprints, smile_index, rep_smiles, onbits)
    return fingerprints, smile_codes, rep_smiles


def verify_stored_tanimoto(fingerprints: list, unique_smiles: np.ndarray, n_check: int = 200) -> None:
    if not COSINE_ONLY_METRICS.is_file():
        print("Skipping stored Tanimoto check; metrics file is absent", flush=True)
        return
    frame = pd.read_csv(
        COSINE_ONLY_METRICS,
        sep="\t",
        usecols=["smiles_1", "smiles_2", "tanimoto"],
        nrows=n_check,
    )
    index = {smile: i for i, smile in enumerate(unique_smiles.tolist())}
    gaps = []
    for smile_1, smile_2, stored in zip(
        frame["smiles_1"].astype(str),
        frame["smiles_2"].astype(str),
        frame["tanimoto"].to_numpy(dtype=np.float64),
    ):
        fp_1 = fingerprints[index[smile_1]]
        fp_2 = fingerprints[index[smile_2]]
        if fp_1 is None or fp_2 is None or not np.isfinite(stored):
            raise RuntimeError("Stored Tanimoto check contains an unparsed SMILES.")
        gaps.append(abs(float(DataStructs.TanimotoSimilarity(fp_1, fp_2)) - float(stored)))
    gap = max(gaps)
    print(f"Stored Tanimoto max |delta| on {len(gaps)} pairs = {gap:.3e}", flush=True)
    if gap > 1e-8:
        raise RuntimeError("RDKit Tanimoto does not match the cosine-only metrics.")


def verify_packed_tanimoto(fingerprints: list, smile_index: dict, rep_smiles: np.ndarray, onbits: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    n_mol = len(rep_smiles)
    gaps = []
    for _ in range(100):
        left = int(rng.integers(0, n_mol))
        right = int(rng.integers(0, n_mol))
        fp_1 = fingerprints[smile_index[rep_smiles[left]]]
        fp_2 = fingerprints[smile_index[rep_smiles[right]]]
        if fp_1 is None or fp_2 is None:
            continue
        expected = float(DataStructs.TanimotoSimilarity(fp_1, fp_2))
        inter = int(np.bitwise_count(PACKED[left] & PACKED[right]).sum())
        union = int(onbits[left]) + int(onbits[right]) - inter
        packed_score = 0.0 if union <= 0 else inter / union
        gaps.append(abs(packed_score - expected))
    if not gaps:
        return
    gap = max(gaps)
    print(f"Packed Tanimoto max |delta| on {len(gaps)} representative pairs = {gap:.3e}", flush=True)
    if gap > 1e-12:
        raise RuntimeError("Packed popcount Tanimoto does not match RDKit.")


def build_partner_lists(pool: ProcessPoolExecutor, workers: int) -> list[np.ndarray]:
    n_mol = PACKED.shape[0]
    print(
        f"Searching fingerprint partners for {n_mol:,} molecules with {workers} workers",
        flush=True,
    )
    started = time.perf_counter()
    edges = np.linspace(0, n_mol, workers + 1, dtype=int)
    bounds = [(int(edges[i]), int(edges[i + 1])) for i in range(workers) if edges[i + 1] > edges[i]]
    partner_idx = np.full((n_mol, N_TANIMOTO_BINS, PARTNERS_PER_BIN), -1, dtype=np.int32)
    partner_n = np.zeros((n_mol, N_TANIMOTO_BINS), dtype=np.int16)
    futures = [pool.submit(_partner_block, item) for item in bounds]
    for future in as_completed(futures):
        start, idx, counts = future.result()
        partner_idx[start : start + len(idx)] = idx
        partner_n[start : start + len(counts)] = counts
        print(f"  partners through molecule {start + len(idx):,}", flush=True)
    lists = []
    for tbin in range(N_TANIMOTO_BINS):
        seen: set[int] = set()
        lefts = []
        rights = []
        for mol in range(n_mol):
            n_keep = int(partner_n[mol, tbin])
            for slot in range(n_keep):
                other = int(partner_idx[mol, tbin, slot])
                if other < 0 or other == mol:
                    continue
                lo, hi = (mol, other) if mol < other else (other, mol)
                key = lo * n_mol + hi
                if key in seen:
                    continue
                seen.add(key)
                lefts.append(lo)
                rights.append(hi)
        if lefts:
            pairs = np.column_stack([lefts, rights]).astype(np.int32, copy=False)
        else:
            pairs = np.empty((0, 2), dtype=np.int32)
        lists.append(pairs)
        print(f"  tanimoto bin {tbin} has {len(pairs):,} molecule pairs", flush=True)
    print(f"Partner lists built in {time.perf_counter() - started:.1f}s", flush=True)
    return lists


def draw_candidates(rng: np.random.Generator, n_draw: int, n_spectra: int, ik_codes: np.ndarray):
    """Random distinct spectra of different molecules, in a random direction."""
    left = rng.integers(0, n_spectra, size=n_draw, dtype=np.int32)
    right = rng.integers(0, n_spectra, size=n_draw, dtype=np.int32)
    swap = rng.random(n_draw) < 0.5
    ref = np.where(swap, right, left).astype(np.int32, copy=False)
    query = np.where(swap, left, right).astype(np.int32, copy=False)
    keep = (ref != query) & (ik_codes[ref] != ik_codes[query])
    return np.column_stack((ref[keep], query[keep]))


def score_pairs(
    pool: ProcessPoolExecutor, pairs: np.ndarray, workers: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(pairs) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    splits = [part for part in np.array_split(pairs, workers) if len(part)]
    scored = list(pool.map(_score_batch, splits))
    scores = np.concatenate([item[0] for item in scored])
    matches = np.concatenate([item[1] for item in scored])
    return scores, matches


class JointSampler:
    def __init__(
        self,
        args: argparse.Namespace,
        meta: dict,
        fingerprints: list,
        smile_codes: np.ndarray,
        ik_codes: np.ndarray,
    ):
        self.args = args
        self.meta = meta
        self.fingerprints = fingerprints
        self.smile_codes = smile_codes
        self.n_spectra = len(meta["identifier"])
        self.ik_codes = np.asarray(ik_codes, dtype=np.int32)
        self.n_mol = int(self.ik_codes.max()) + 1
        spectra: list[list[int]] = [[] for _ in range(self.n_mol)]
        for index, code in enumerate(self.ik_codes.tolist()):
            spectra[code].append(index)
        self.spectra = [np.asarray(rows, dtype=np.int32) for rows in spectra]
        self.n_peaks = np.asarray(meta["n_peaks"], dtype=np.int32)
        self.rng = np.random.default_rng(args.seed)
        self.quota = int(args.pairs_per_cell)
        self.max_per = int(args.max_per_molecule_pair)
        self.counts = np.zeros((N_MATCHED_BINS, N_COSINE_BINS), dtype=np.int64)
        self.blocked = np.zeros((N_MATCHED_BINS, N_COSINE_BINS), dtype=bool)
        capacity = self.quota * N_MATCHED_BINS * N_COSINE_BINS
        self.ref = np.empty(capacity, dtype=np.int32)
        self.query = np.empty(capacity, dtype=np.int32)
        self.cosine = np.empty(capacity, dtype=np.float64)
        self.n_matched = np.empty(capacity, dtype=np.int32)
        self.tanimoto = np.empty(capacity, dtype=np.float64)
        self.n_accepted = 0
        self.seen: set[int] = set()
        self.scored: set[int] = set()
        self.mol_counts: dict[tuple[int, int, int], int] = defaultdict(int)
        self.mol_pairs: set[tuple[int, int]] = set()
        self.pending: list[list[list[tuple[int, int, float, int, float]]]] = [
            [[] for _ in range(N_COSINE_BINS)] for _ in range(N_MATCHED_BINS)
        ]
        self.no_new = np.zeros((N_MATCHED_BINS, N_COSINE_BINS), dtype=bool)
        self.n_evaluated = 0
        self.stage1_evaluated = 0
        self.stage2_evaluated = 0
        self.stage1_reason = ""
        self.stage2_reason = ""
        self.stopped_reason = ""
        self.shortages: list[dict] = []
        self.partner_counts = [0] * N_TANIMOTO_BINS
        self.started = time.perf_counter()

    def pair_tanimoto(self, ref: int, query: int) -> float:
        fp_ref = self.fingerprints[int(self.smile_codes[ref])]
        fp_query = self.fingerprints[int(self.smile_codes[query])]
        if fp_ref is None or fp_query is None:
            return float("nan")
        return float(DataStructs.TanimotoSimilarity(fp_ref, fp_query))

    def try_accept(
        self, ref: int, query: int, cosine: float, n_matched: int, tanimoto: float
    ) -> bool:
        if not np.isfinite(cosine) or not np.isfinite(tanimoto):
            return False
        n_matched = int(n_matched)
        mbin = matched_bin_index(n_matched)
        if mbin < 0:
            return False
        cosine = clip_unit(float(cosine))
        tanimoto = clip_unit(float(tanimoto))
        cbin = cosine_bin_index(cosine)
        if self.counts[mbin, cbin] >= self.quota:
            return False
        key = spectrum_key(ref, query, self.n_spectra)
        if key in self.seen:
            return False
        mol_left = int(self.ik_codes[ref])
        mol_right = int(self.ik_codes[query])
        if mol_left == mol_right:
            return False
        if mol_left > mol_right:
            mol_left, mol_right = mol_right, mol_left
        cell = mbin * N_COSINE_BINS + cbin
        cap_key = (mol_left, mol_right, cell)
        if self.mol_counts[cap_key] >= self.max_per:
            return False
        slot = self.n_accepted
        if slot >= len(self.ref):
            return False
        self.seen.add(key)
        self.mol_counts[cap_key] += 1
        self.mol_pairs.add((mol_left, mol_right))
        self.ref[slot] = ref
        self.query[slot] = query
        self.cosine[slot] = cosine
        self.n_matched[slot] = n_matched
        self.tanimoto[slot] = tanimoto
        self.counts[mbin, cbin] += 1
        self.n_accepted += 1
        return True

    def low_match_row_full(self) -> bool:
        return bool(np.all(self.counts[0] >= self.quota))

    def stage1(self, pool: ProcessPoolExecutor) -> None:
        limit = int(self.args.stage1_evaluations)
        batch_size = int(self.args.stage1_batch_size)
        min_accepts = int(self.args.stage1_min_accepts)
        self.started = time.perf_counter()
        print(
            f"Stage 1: random pairs until matched-peak bin 1-2 is full "
            f"and a batch adds fewer than {min_accepts} accepts, or {limit:,} evaluations",
            flush=True,
        )
        while self.stage1_evaluated < limit and int(self.counts.min()) < self.quota:
            remaining = limit - self.stage1_evaluated
            target = min(batch_size, remaining)
            parts = []
            got = 0
            while got < target:
                drawn = draw_candidates(self.rng, target, self.n_spectra, self.ik_codes)
                if len(drawn) == 0:
                    continue
                parts.append(drawn)
                got += len(drawn)
            candidates = np.concatenate(parts)[:target]
            was_low_full = self.low_match_row_full()
            scores, matches = score_pairs(pool, candidates, self.args.workers)
            self.stage1_evaluated += int(scores.size)
            self.n_evaluated += int(scores.size)
            accepts = 0
            order = self.rng.permutation(scores.size)
            for position in order:
                ref = int(candidates[position, 0])
                query = int(candidates[position, 1])
                self.scored.add(spectrum_key(ref, query, self.n_spectra))
                tanimoto = self.pair_tanimoto(ref, query)
                if self.try_accept(
                    ref, query, float(scores[position]), int(matches[position]), tanimoto
                ):
                    accepts += 1
            elapsed = time.perf_counter() - self.started
            rate = self.n_evaluated / elapsed if elapsed else 0.0
            print(
                f"  stage 1 evaluated {self.stage1_evaluated:,}  kept {self.n_accepted:,}  "
                f"batch accepts {accepts:,}  {rate:,.0f} scores/s",
                flush=True,
            )
            print(f"    counts\n{self.counts}", flush=True)
            self.write_summary("running")
            low_full = self.low_match_row_full()
            if int(self.counts.min()) >= self.quota:
                self.stage1_reason = "grid_full"
                break
            if was_low_full and low_full and accepts < min_accepts:
                self.stage1_reason = "low_match_bin_full_and_accepts_dropped"
                break
        if not self.stage1_reason:
            self.stage1_reason = "max_stage1_evaluations"
        print(f"Stage 1 stopped: {self.stage1_reason}", flush=True)

    def choose_cell(self) -> tuple[int, int] | None:
        best = -1
        options: list[tuple[int, int]] = []
        for mbin in range(N_MATCHED_BINS):
            for cbin in range(N_COSINE_BINS):
                deficit = self.quota - int(self.counts[mbin, cbin])
                if deficit <= 0:
                    continue
                if self.no_new[mbin, cbin] and not self.pending[mbin][cbin]:
                    continue
                if deficit > best:
                    best = deficit
                    options = [(mbin, cbin)]
                elif deficit == best:
                    options.append((mbin, cbin))
        if not options:
            return None
        return options[int(self.rng.integers(0, len(options)))]

    def drain(self, mbin: int, cbin: int) -> int:
        waiting = self.pending[mbin][cbin]
        self.pending[mbin][cbin] = []
        accepted = 0
        for ref, query, cosine, n_matched, tanimoto in waiting:
            if self.counts[mbin, cbin] >= self.quota:
                break
            if self.try_accept(ref, query, cosine, n_matched, tanimoto):
                accepted += 1
        return accepted

    def _remember(self, left: int, right: int, local: set[int]) -> tuple[int, int] | None:
        key = spectrum_key(left, right, self.n_spectra)
        if key in self.scored or key in self.seen or key in local:
            return None
        local.add(key)
        if float(self.rng.random()) < 0.5:
            return left, right
        return right, left

    def draw_spectra(
        self, mol_a: int, mol_b: int, min_peaks: int
    ) -> tuple[list[tuple[int, int]], bool]:
        """Return up to 8 spectrum pairs and whether the molecule pair was fully searched."""
        specs_a = self.spectra[mol_a]
        specs_b = self.spectra[mol_b]
        n_a = int(specs_a.size)
        n_b = int(specs_b.size)
        if n_a == 0 or n_b == 0:
            return [], True
        peaks_a = self.n_peaks[specs_a] >= min_peaks
        peaks_b = self.n_peaks[specs_b] >= min_peaks
        if not bool(np.any(peaks_a)) or not bool(np.any(peaks_b)):
            return [], True
        specs_a = specs_a[peaks_a]
        specs_b = specs_b[peaks_b]
        n_a = int(specs_a.size)
        n_b = int(specs_b.size)
        chosen: list[tuple[int, int]] = []
        local: set[int] = set()
        total = n_a * n_b
        if total <= STAGE2_DRAWS * 8:
            pairs = [(int(specs_a[i]), int(specs_b[j])) for i in range(n_a) for j in range(n_b)]
            self.rng.shuffle(pairs)
            for left, right in pairs:
                directed = self._remember(left, right, local)
                if directed is None:
                    continue
                chosen.append(directed)
                if len(chosen) >= STAGE2_DRAWS:
                    break
            unused = 0
            for left, right in pairs:
                key = spectrum_key(left, right, self.n_spectra)
                if key not in self.scored and key not in self.seen:
                    unused += 1
            return chosen, unused == 0
        tries = 0
        while len(chosen) < STAGE2_DRAWS and tries < STAGE2_DRAWS * 40:
            tries += 1
            left = int(specs_a[int(self.rng.integers(0, n_a))])
            right = int(specs_b[int(self.rng.integers(0, n_b))])
            directed = self._remember(left, right, local)
            if directed is None:
                continue
            chosen.append(directed)
        return chosen, False

    def _take_pair(
        self,
        slot: int,
        pairs: np.ndarray,
        alive: np.ndarray,
        cell: int,
        min_peaks: int,
        chosen: list[tuple[int, int]],
    ) -> None:
        if not alive[slot]:
            return
        mol_a = int(pairs[slot, 0])
        mol_b = int(pairs[slot, 1])
        if self.mol_counts.get((mol_a, mol_b, cell), 0) >= self.max_per:
            return
        drawn, exhausted = self.draw_spectra(mol_a, mol_b, min_peaks)
        if exhausted and not drawn:
            alive[slot] = False
            return
        for left, right in drawn:
            self.scored.add(spectrum_key(left, right, self.n_spectra))
        chosen.extend(drawn)

    def propose(
        self,
        mbin: int,
        cbin: int,
        batch: int,
        partner_lists: list[np.ndarray],
        alive: list[np.ndarray],
    ) -> np.ndarray:
        cell = mbin * N_COSINE_BINS + cbin
        min_peaks = int(MATCHED_LO[mbin])
        order = list(range(N_TANIMOTO_BINS - 1, -1, -1)) if mbin >= 3 else list(range(N_TANIMOTO_BINS))
        chosen: list[tuple[int, int]] = []
        for tbin in order:
            pairs = partner_lists[tbin]
            n_pairs = len(pairs)
            if n_pairs == 0:
                continue
            before = len(chosen)
            visits = 0
            visit_limit = min(n_pairs, max(batch, 1))
            while len(chosen) < batch and visits < visit_limit:
                visits += 1
                slot = int(self.rng.integers(0, n_pairs))
                self._take_pair(slot, pairs, alive[tbin], cell, min_peaks, chosen)
            if len(chosen) == before:
                for slot in range(n_pairs):
                    self._take_pair(slot, pairs, alive[tbin], cell, min_peaks, chosen)
                    if len(chosen) >= batch:
                        break
            if len(chosen) >= batch:
                break
        if not chosen:
            return np.empty((0, 2), dtype=np.int32)
        if len(chosen) > batch:
            for left, right in chosen[batch:]:
                self.scored.discard(spectrum_key(left, right, self.n_spectra))
            chosen = chosen[:batch]
        return np.asarray(chosen, dtype=np.int32)

    def consider(
        self,
        ref: int,
        query: int,
        cosine: float,
        n_matched: int,
        target_mbin: int,
        target_cbin: int,
    ) -> None:
        if not np.isfinite(cosine):
            return
        n_matched = int(n_matched)
        mbin = matched_bin_index(n_matched)
        if mbin < 0:
            return
        tanimoto = self.pair_tanimoto(ref, query)
        if not np.isfinite(tanimoto):
            return
        cosine = clip_unit(float(cosine))
        tanimoto = clip_unit(float(tanimoto))
        cbin = cosine_bin_index(cosine)
        if self.counts[mbin, cbin] >= self.quota:
            return
        record = (int(ref), int(query), cosine, n_matched, tanimoto)
        if mbin == target_mbin and cbin == target_cbin:
            self.try_accept(*record)
            return
        self.pending[mbin][cbin].append(record)

    def flush_pending(self) -> None:
        """Accept cached scores into short cells once proposing has stopped."""
        order: list[tuple[int, int, int]] = []
        for mbin in range(N_MATCHED_BINS):
            for cbin in range(N_COSINE_BINS):
                if self.pending[mbin][cbin] and self.counts[mbin, cbin] < self.quota:
                    order.append((self.quota - int(self.counts[mbin, cbin]), mbin, cbin))
        order.sort(reverse=True)
        for _deficit, mbin, cbin in order:
            accepted = self.drain(mbin, cbin)
            if accepted:
                print(
                    f"  flushed {accepted:,} cached pairs into cell ({mbin}, {cbin})",
                    flush=True,
                )

    def record_shortages(self) -> None:
        self.shortages = []
        needed = math.ceil(self.quota / self.max_per)
        n_pairs = int(sum(self.partner_counts))
        for mbin in range(N_MATCHED_BINS):
            for cbin in range(N_COSINE_BINS):
                if int(self.counts[mbin, cbin]) >= self.quota:
                    continue
                self.shortages.append(
                    {
                        "matched_bin": int(mbin),
                        "cosine_bin": int(cbin),
                        "matched_bin_label": MATCHED_LABELS[mbin],
                        "cosine_bin_label": cosine_bin_label(cbin),
                        "n_molecule_pairs": n_pairs,
                        "pairs_needed_for_quota": int(needed),
                        "accepted": int(self.counts[mbin, cbin]),
                        "quota": self.quota,
                        "capacity_at_cap": int(n_pairs * self.max_per),
                        "stopped_proposing": bool(self.no_new[mbin, cbin]),
                    }
                )

    def stage2(self, pool: ProcessPoolExecutor, partner_lists: list[np.ndarray]) -> None:
        limit = int(self.args.max_evaluations)
        alive = [np.ones(len(pairs), dtype=bool) for pairs in partner_lists]
        self.partner_counts = [int(len(pairs)) for pairs in partner_lists]
        print(
            f"Stage 2: fingerprint partners while any cell is short "
            f"and evaluations remain under {limit:,}",
            flush=True,
        )
        needed = math.ceil(self.quota / self.max_per)
        n_pairs = int(sum(self.partner_counts))
        if n_pairs < needed:
            print(
                f"  partner lists have {n_pairs:,} molecule pairs; "
                f"a full cell needs {needed:,}",
                flush=True,
            )
        while self.n_evaluated < limit and int(self.counts.min()) < self.quota:
            choice = self.choose_cell()
            if choice is None:
                self.stage2_reason = (
                    "grid_full" if int(self.counts.min()) >= self.quota else "no_proposals_left"
                )
                break
            mbin, cbin = choice
            drained = self.drain(mbin, cbin)
            if self.counts[mbin, cbin] >= self.quota:
                continue
            if self.no_new[mbin, cbin]:
                continue
            remaining = limit - self.n_evaluated
            batch = min(int(self.args.stage2_batch_size), remaining)
            proposals = self.propose(mbin, cbin, batch, partner_lists, alive)
            if len(proposals) == 0:
                self.no_new[mbin, cbin] = True
                print(
                    f"  no further spectrum pairs for matched bin {MATCHED_LABELS[mbin]}, "
                    f"cosine bin {cbin} at {int(self.counts[mbin, cbin]):,} / {self.quota:,}",
                    flush=True,
                )
                continue
            before = self.n_accepted
            scores, matches = score_pairs(pool, proposals, self.args.workers)
            self.stage2_evaluated += int(scores.size)
            self.n_evaluated += int(scores.size)
            order = self.rng.permutation(scores.size)
            for position in order:
                self.consider(
                    int(proposals[position, 0]),
                    int(proposals[position, 1]),
                    float(scores[position]),
                    int(matches[position]),
                    mbin,
                    cbin,
                )
            elapsed = time.perf_counter() - self.started
            rate = self.n_evaluated / elapsed if elapsed else 0.0
            print(
                f"  stage 2 target ({MATCHED_LABELS[mbin]}, {cbin})  drained {drained:,}  "
                f"scored {len(scores):,}  new accepts {self.n_accepted - before:,}  "
                f"kept {self.n_accepted:,}  evaluated {self.n_evaluated:,}  {rate:,.0f} scores/s",
                flush=True,
            )
            print(f"    counts\n{self.counts}", flush=True)
            self.write_summary("running")
        self.flush_pending()
        self.record_shortages()
        if not self.stage2_reason:
            if int(self.counts.min()) >= self.quota:
                self.stage2_reason = "grid_full"
            elif self.n_evaluated >= limit:
                self.stage2_reason = "max_evaluations"
            else:
                self.stage2_reason = "no_open_cells"
        print(f"Stage 2 stopped: {self.stage2_reason}", flush=True)

    def summary_dict(self, reason: str) -> dict:
        unfilled = []
        for mbin in range(N_MATCHED_BINS):
            for cbin in range(N_COSINE_BINS):
                count = int(self.counts[mbin, cbin])
                if count < self.quota:
                    unfilled.append(
                        {
                            "matched_bin": mbin,
                            "cosine_bin": cbin,
                            "matched_bin_label": MATCHED_LABELS[mbin],
                            "cosine_bin_label": cosine_bin_label(cbin),
                            "count": count,
                            "quota": self.quota,
                        }
                    )
        if int(self.counts.min()) >= self.quota:
            stopped = "grid_full"
        elif reason == "running":
            stopped = "running"
        elif self.n_evaluated >= int(self.args.max_evaluations):
            stopped = "max_evaluations"
        else:
            stopped = reason or self.stage2_reason or self.stage1_reason
        return {
            "source_spectra": str(self.args.input.resolve()),
            "n_spectra": int(self.n_spectra),
            "n_molecules": int(self.n_mol),
            "pairs_per_cell": self.quota,
            "n_matched_bins": N_MATCHED_BINS,
            "n_cosine_bins": N_COSINE_BINS,
            "matched_bin_labels": list(MATCHED_LABELS),
            "matched_bin_edges": [
                {
                    "label": MATCHED_LABELS[i],
                    "lo": int(MATCHED_LO[i]),
                    "hi": None if int(MATCHED_HI[i]) < 0 else int(MATCHED_HI[i]),
                }
                for i in range(N_MATCHED_BINS)
            ],
            "cosine_bin_edges": [i / N_COSINE_BINS for i in range(N_COSINE_BINS + 1)],
            "cosine_bin_labels": [cosine_bin_label(i) for i in range(N_COSINE_BINS)],
            "count_matrix": self.counts.astype(int).tolist(),
            "unfilled_cells": unfilled,
            "n_spectrum_pairs": int(self.n_accepted),
            "n_molecule_pairs": int(len(self.mol_pairs)),
            "evaluations_stage1": int(self.stage1_evaluated),
            "evaluations_stage2": int(self.stage2_evaluated),
            "n_evaluated": int(self.n_evaluated),
            "max_per_molecule_pair_per_cell": self.max_per,
            "quota": self.quota,
            "random_seed": int(self.args.seed),
            "workers": int(self.args.workers),
            "stage1_stopped_reason": self.stage1_reason,
            "stage2_stopped_reason": self.stage2_reason,
            "stopped_reason": stopped,
            "shortages": self.shortages,
            "partner_molecule_pairs_per_tanimoto_bin": self.partner_counts,
            "elapsed_seconds": time.perf_counter() - self.started,
            "modified_cosine": {
                "method": "greedy pre-1.0 matchms ModifiedCosine",
                "tolerance_da": TOLERANCE,
                "mz_power": 0,
                "intensity_power": 1,
                "noise_filter": False,
                "precursor_peaks": "retained",
                "same_inchikey_pairs": False,
                "folds": "all folds pooled; no train/validation/test split",
                "binning": "bin = 9 if score >= 1 else 0 if score < 0 else int(score * 10)",
            },
            "matched_peaks": {
                "definition": "greedy one-to-one match count from the modified-cosine alignment",
                "zero_matches": "rejected",
                "bins": list(MATCHED_LABELS),
            },
            "fingerprint": {
                "type": "rdkit_binary",
                "generator": "rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=4096)",
                "tanimoto": "DataStructs.TanimotoSimilarity",
                "representative_smiles": (
                    "most frequent SMILES per InChIKey-14; lexicographically smallest tie break"
                ),
                "accepted_pair_tanimoto": "Tanimoto of the two spectrum SMILES",
                "partners_per_tanimoto_bin": PARTNERS_PER_BIN,
                "partner_use": "representative fingerprints propose molecule pairs only",
            },
            "caps": {
                "per_cell": self.quota,
                "per_molecule_pair_per_cell": self.max_per,
                "unused_quota_is_not_reassigned": True,
            },
        }

    def write_summary(self, reason: str) -> None:
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = self.summary_dict(reason)
        payload["pairs_tsv"] = str((output_dir / PAIRS_NAME).resolve())
        path = output_dir / SUMMARY_NAME
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(path)

    def write_pairs(self) -> None:
        n = self.n_accepted
        meta = self.meta
        ref = self.ref[:n]
        query = self.query[:n]
        cosine = self.cosine[:n]
        n_matched = self.n_matched[:n]
        tanimoto = self.tanimoto[:n]
        cbin = np.array([cosine_bin_index(float(score)) for score in cosine], dtype=np.int16)
        mbin = np.array([matched_bin_index(int(count)) for count in n_matched], dtype=np.int16)
        tbin = np.array([tanimoto_bin_index(float(score)) for score in tanimoto], dtype=np.int16)
        if n and (
            int(np.max(np.abs(cosine - np.clip(cosine, 0.0, 1.0)))) != 0
            or np.any(cbin < 0)
            or np.any(mbin < 0)
            or np.any(n_matched < 1)
        ):
            raise RuntimeError("Stored scores fall outside the sampling bins.")
        for score, bin_id, kind, indexer in (
            (cosine, cbin, "cosine", cosine_bin_index),
            (tanimoto, tbin, "tanimoto", tanimoto_bin_index),
        ):
            if n == 0:
                break
            expected = np.array([indexer(float(value)) for value in score], dtype=np.int16)
            if not np.array_equal(expected, bin_id):
                raise RuntimeError(f"{kind} bins do not match stored scores.")
        if n:
            expected_m = np.array([matched_bin_index(int(value)) for value in n_matched], dtype=np.int16)
            if not np.array_equal(expected_m, mbin):
                raise RuntimeError("matched-peak bins do not match stored counts.")
        frame = pd.DataFrame(
            {
                "pair_id": [f"pair_{i:08d}" for i in range(n)],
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
                "n_peaks_1": meta["n_peaks"][ref],
                "n_peaks_2": meta["n_peaks"][query],
                "fold_1": meta["fold"][ref],
                "fold_2": meta["fold"][query],
                "modified_cosine": cosine,
                "cosine_bin": cbin,
                "cosine_bin_label": [cosine_bin_label(int(bin_id)) for bin_id in cbin],
                "n_matched": n_matched,
                "matched_bin": mbin,
                "matched_bin_label": [MATCHED_LABELS[int(bin_id)] for bin_id in mbin],
                "tanimoto": tanimoto,
                "tanimoto_bin": tbin,
                "tanimoto_bin_label": [tanimoto_bin_label(int(bin_id)) for bin_id in tbin],
            }
        )
        if n:
            cosine_ok = [
                cosine_bin_label(cosine_bin_index(clip_unit(float(score)))) == label
                for score, label in zip(frame["modified_cosine"], frame["cosine_bin_label"])
            ]
            tanimoto_ok = [
                tanimoto_bin_label(tanimoto_bin_index(clip_unit(float(score)))) == label
                for score, label in zip(frame["tanimoto"], frame["tanimoto_bin_label"])
            ]
            matched_ok = [
                MATCHED_LABELS[matched_bin_index(int(count))] == label
                for count, label in zip(frame["n_matched"], frame["matched_bin_label"])
            ]
            if not all(cosine_ok) or not all(tanimoto_ok) or not all(matched_ok):
                raise RuntimeError("A kept row has a score outside its bin label.")
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / PAIRS_NAME
        temporary = path.with_suffix(".tsv.tmp")
        frame.to_csv(temporary, sep="\t", index=False)
        temporary.replace(path)
        print(f"Wrote {len(frame):,} spectrum pairs to {path}", flush=True)

    def write_outputs(self, reason: str) -> None:
        self.write_pairs()
        self.write_summary(reason)
        summary_path = Path(self.args.output_dir) / SUMMARY_NAME
        print(f"Wrote {summary_path}", flush=True)
        print(f"Stopped because {self.summary_dict(reason)['stopped_reason']}.", flush=True)
        print(f"Count matrix:\n{self.counts}", flush=True)


def _handle_signal(signum, _frame):
    sampler = _STATE.get("sampler")
    print(f"Received signal {signum}; writing the partial grid", flush=True)
    if sampler is not None:
        sampler.stage2_reason = sampler.stage2_reason or f"signal_{signum}"
        sampler.write_outputs(f"signal_{signum}")
    raise SystemExit(128 + int(signum))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE_SPECTRA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--pairs-per-cell", type=int, default=10000)
    parser.add_argument("--max-per-molecule-pair", type=int, default=4)
    parser.add_argument("--stage1-batch-size", type=int, default=STAGE1_BATCH)
    parser.add_argument("--stage1-min-accepts", type=int, default=50)
    parser.add_argument("--stage1-evaluations", type=int, default=5_000_000)
    parser.add_argument("--stage2-batch-size", type=int, default=8000)
    parser.add_argument("--max-evaluations", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.pairs_per_cell < 1 or args.max_per_molecule_pair < 1:
        parser.error("quotas must be positive")
    if args.stage1_evaluations < 1 or args.max_evaluations < args.stage1_evaluations:
        parser.error("evaluation budgets must be positive and stage 1 cannot exceed the total")
    if min(args.stage1_batch_size, args.stage2_batch_size, args.workers, args.stage1_min_accepts) < 1:
        parser.error("batch sizes, workers, and the stage-1 accept threshold must be positive")
    forbidden = (
        Path("/data/molhighlighter_yan/data/spectra_first_sampling").resolve(),
        Path("/data/molhighlighter_yan/experiments/spectra_first_sampling").resolve(),
        Path("/data/molhighlighter_yan/data/tanimoto_cosine_sampling").resolve(),
        Path("/data/molhighlighter_yan/experiments/tanimoto_cosine_sampling").resolve(),
    )
    resolved = args.output_dir.resolve()
    for blocked in forbidden:
        if resolved == blocked or blocked in resolved.parents:
            parser.error("refusing to write into an earlier sample directory")
    return args


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    RDLogger.DisableLog("rdApp.*")
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    meta = load_spectra(args.input.resolve())
    verify_stored_cosine()
    ik_codes = np.asarray(pd.factorize(meta["inchikey14"], sort=False)[0], dtype=np.int32)
    fingerprints, smile_codes, _rep_smiles = build_fingerprints(meta["smiles"], ik_codes)
    sampler = JointSampler(args, meta, fingerprints, smile_codes, ik_codes)
    _STATE["sampler"] = sampler
    try:
        import multiprocessing as mp

        try:
            mp.set_start_method("fork")
        except RuntimeError:
            pass
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            partner_lists = build_partner_lists(pool, args.workers)
            sampler.stage1(pool)
            if int(sampler.counts.min()) < sampler.quota and sampler.n_evaluated < args.max_evaluations:
                sampler.stage2(pool, partner_lists)
            else:
                sampler.stage2_reason = "not_needed"
        if int(sampler.counts.min()) >= sampler.quota:
            reason = "grid_full"
        elif sampler.n_evaluated >= args.max_evaluations:
            reason = "max_evaluations"
        else:
            reason = sampler.stage2_reason or sampler.stage1_reason
        sampler.write_outputs(reason)
    except BaseException:
        if sampler.n_accepted:
            sampler.write_outputs(sampler.stage2_reason or "error")
        raise


if __name__ == "__main__":
    main()
