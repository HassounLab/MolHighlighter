"""Internal MS2DeepScore-style molecule pair sampling.

This module ports the pair-selection core of ms2deepscore's
``train_new_model/inchikey_pair_selection.py`` (the logic behind
``create_spectrum_pair_generator``) so it can run inside this project without
the ``matchms``/``chemap`` dependencies. The only piece that depended on
``chemap`` was the dense Tanimoto similarity kernel, which is reimplemented here
with RDKit fingerprints + numpy.

Two public entry points are provided:

- :func:`sample_training_pairs` -- MS2DeepScore balanced sampling of ``N`` pairs
  where any two molecules in the dataset may be paired. Used to build the
  training pairs.
- :func:`cross_fold_nearest_neighbors` -- for each molecule, the top-``k``
  molecules of highest Tanimoto similarity drawn only from a *different* fold.
  Used to build validation/test (query -> nearest reference) pairs.

Fingerprints are RDKit binary fingerprints (``Chem.RDKFingerprint``) at
2048 bits, matching MS2DeepScore's ``rdkit_binary`` default.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import tqdm

from rdkit import Chem
from rdkit import DataStructs


# ---------------------------------------------------------------------------
# Fingerprints + Tanimoto (RDKit / numpy replacement for the chemap kernel)
# ---------------------------------------------------------------------------

def _default_bins() -> np.ndarray:
    """MS2DeepScore default: ten equal-width bins spanning (0, 1]."""
    #return np.array([(x / 10, x / 10 + 0.1) for x in range(10)], dtype=np.float32)

    return np.array(
            [
                (0.8, 0.9),
                (0.7, 0.8),
                (0.9, 1.0),
                (0.6, 0.7),
                (0.5, 0.6),
                (0.4, 0.5),
                (0.3, 0.4),
                (0.2, 0.3),
                (0.1, 0.2),
                (-0.01, 0.1),
            ]
        )


def compute_fingerprints(smiles_list: List[str], nbits: int = 4096, use_tqdm=True):
    """Compute RDKit binary fingerprints for a list of SMILES.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings. Entries that cannot be parsed by RDKit are dropped.
    nbits : int
        Fingerprint length (default 2048, MS2DeepScore's ``rdkit_binary`` size).

    Returns
    -------
    fingerprints : numpy.ndarray of bool, shape (n_valid, nbits)
        Bit matrix of the valid molecules.
    valid_smiles : list of str
        The subset of ``smiles_list`` (order preserved) that parsed successfully
        and aligns row-for-row with ``fingerprints``.
    """
    rows = []
    valid_smiles = []

    if use_tqdm:
        enum = tqdm.tqdm(smiles_list, desc="Computing fingerprints")
    else:
        enum = smiles_list
    
    for smile in enum: #tqdm.tqdm(smiles_list, desc="Computing fingerprints"):
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            continue
        fp = Chem.RDKFingerprint(mol, fpSize=nbits)
        arr = np.zeros((nbits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        rows.append(arr.astype(bool))
        valid_smiles.append(smile)

    if len(rows) == 0:
        return np.zeros((0, nbits), dtype=bool), []
    return np.vstack(rows), valid_smiles


def _tanimoto_rows(fingerprints_bool: np.ndarray, row_idx: np.ndarray,
                   popcounts: np.ndarray) -> np.ndarray:
    """Tanimoto similarity of a block of rows against all fingerprints.

    Uses an integer matrix product for the intersection (``|a & b|``) and
    pre-computed per-fingerprint popcounts for the union, which is far faster
    than looping bit vectors.

    Parameters
    ----------
    fingerprints_bool : numpy.ndarray of bool, shape (n, nbits)
        All fingerprints.
    row_idx : numpy.ndarray of int
        Indices of the block of "query" rows to score against everything.
    popcounts : numpy.ndarray of int, shape (n,)
        Per-fingerprint bit counts (``fingerprints_bool.sum(axis=1)``).

    Returns
    -------
    scores : numpy.ndarray of float32, shape (len(row_idx), n)
        Tanimoto similarity of each block row to every fingerprint.
    """
    fps_int = fingerprints_bool.astype(np.int32)
    block = fps_int[row_idx]                     # (b, nbits)
    intersection = block @ fps_int.T             # (b, n)
    union = popcounts[row_idx][:, None] + popcounts[None, :] - intersection
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = np.where(union > 0, intersection / union, 0.0)
    return scores.astype(np.float32)


def compute_tanimoto_similarity_per_bin(
    fingerprints_bool: np.ndarray,
    max_pairs_per_bin: int,
    selection_bins: np.ndarray,
    include_diagonal: bool = False,
    block_size: int = 512,
):
    """Port of ms2deepscore's ``compute_tanimoto_similarity_per_bin`` (dense).

    For every fingerprint and every Tanimoto bin, collect up to
    ``max_pairs_per_bin`` randomly chosen partner indices whose Tanimoto score
    falls in that bin. Mirrors the reference implementation's output layout so
    the ported selection functions can consume it unchanged.

    Returns
    -------
    selected_pairs_per_bin : numpy.ndarray of int32, shape (num_bins, n, max_pairs_per_bin)
        Partner indices per (bin, fingerprint); ``-1`` marks an empty slot.
    selected_scores_per_bin : numpy.ndarray of float32, same shape
        The Tanimoto score for each stored partner.
    """
    size = fingerprints_bool.shape[0]
    num_bins = len(selection_bins)
    popcounts = fingerprints_bool.sum(axis=1).astype(np.int32)

    selected_pairs_per_bin = -1 * np.ones((num_bins, size, max_pairs_per_bin), dtype=np.int32)
    selected_scores_per_bin = np.zeros((num_bins, size, max_pairs_per_bin), dtype=np.float32)

    for start in tqdm.tqdm(range(0, size, block_size),
                           desc="Tanimoto similarity per bin"):
        stop = min(start + block_size, size)
        block_idx = np.arange(start, stop)
        scores_block = _tanimoto_rows(fingerprints_bool, block_idx, popcounts)

        for local_i, idx_fingerprint_i in enumerate(block_idx):
            tanimoto_scores = scores_block[local_i]
            for bin_number in range(num_bins):
                low, high = selection_bins[bin_number]
                indices = np.nonzero((tanimoto_scores > low) & (tanimoto_scores <= high))[0]

                if not include_diagonal:
                    indices = indices[indices != idx_fingerprint_i]

                np.random.shuffle(indices)
                indices = indices[:max_pairs_per_bin]
                num_indices = len(indices)

                selected_pairs_per_bin[bin_number, idx_fingerprint_i, :num_indices] = indices
                selected_scores_per_bin[bin_number, idx_fingerprint_i, :num_indices] = tanimoto_scores[indices]

    return selected_pairs_per_bin, selected_scores_per_bin


# ---------------------------------------------------------------------------
# Balanced pair selection (ported ~verbatim from ms2deepscore, numpy/heapq only)
# ---------------------------------------------------------------------------

@dataclass
class SamplingSettings:
    """Subset of ``SettingsMS2Deepscore`` needed for pair selection."""
    fingerprint_nbits: int = 4096
    max_pairs_per_bin: int = 300
    max_pair_resampling: int = 10000000
    max_inchikey_sampling: int = 110
    include_diagonal: bool = True
    same_prob_bins: np.ndarray = field(default_factory=_default_bins)
    # Set by ``sample_training_pairs`` from the requested pair budget.
    average_inchikey_sampling_count: float = 100


def determine_nr_of_pairs_per_bin(settings: SamplingSettings, nr_of_inchikeys: int) -> int:
    """Target number of pairs per bin (ms2deepscore)."""
    average_inchikey_sampling_per_bin = settings.average_inchikey_sampling_count / len(settings.same_prob_bins)
    nr_of_inchikeys_sampled_per_bin = average_inchikey_sampling_per_bin * nr_of_inchikeys
    aimed_nr_of_pairs_per_bin = int(nr_of_inchikeys_sampled_per_bin / 2)
    return aimed_nr_of_pairs_per_bin


def select_balanced_pairs(available_pairs_for_bin_matrix: np.ndarray,
                          inchikey_counts: np.ndarray,
                          required_number_of_pairs: int,
                          max_resampling: int,
                          max_inchikey_count: int):
    """Ported from ms2deepscore. Greedy, count-balanced pair selection per bin.

    Unlike the upstream version this does not raise when a bin runs out of
    candidate pairs (common on small subsets); it simply stops early and
    returns what it has. This keeps preprocessing robust while preserving the
    balancing behavior when pairs are plentiful.
    """
    num_inchikeys = available_pairs_for_bin_matrix.shape[0]

    pair_frequency = np.zeros_like(available_pairs_for_bin_matrix, dtype=int)

    invalid_mask = (available_pairs_for_bin_matrix == -1)
    pair_frequency[invalid_mask] = max_resampling * 2  # never select these

    available_inchikey_indexes = [(inchikey_counts[i], i) for i in range(num_inchikeys)
                                  if not np.all(pair_frequency[i] >= max_resampling)]
    heapq.heapify(available_inchikey_indexes)

    nr_of_pairs_selected = 0

    with tqdm.tqdm(total=required_number_of_pairs,
                   desc="Balanced sampling of pairs (per bin)") as progress_bar:
        while nr_of_pairs_selected < required_number_of_pairs:
            if not available_inchikey_indexes:
                break  # not enough pairs available in this bin -- stop early

            _, inchikey_with_lowest_count = heapq.heappop(available_inchikey_indexes)

            if inchikey_counts[inchikey_with_lowest_count] > max_inchikey_count:
                break

            pair_freq_row = pair_frequency[inchikey_with_lowest_count]
            available_pairs_row = available_pairs_for_bin_matrix[inchikey_with_lowest_count]
            second_inchikey_counts = inchikey_counts[available_pairs_row]

            valid_inchikeys_mask = second_inchikey_counts < max_inchikey_count
            valid_pairs_mask = pair_freq_row < max_resampling

            if not np.any(valid_pairs_mask & valid_inchikeys_mask):
                continue  # no valid pairs left for this inchikey

            min_pair_freq = np.min(pair_freq_row[valid_pairs_mask & valid_inchikeys_mask])
            min_freq_mask = pair_freq_row == min_pair_freq

            min_inchikey_count_idx = np.argmin(second_inchikey_counts[min_freq_mask])
            second_inchikey_with_lowest_count = available_pairs_row[min_freq_mask][min_inchikey_count_idx]

            pair_indices = np.where(available_pairs_row == second_inchikey_with_lowest_count)[0]
            pair_frequency[inchikey_with_lowest_count, pair_indices] += 1

            if second_inchikey_with_lowest_count != inchikey_with_lowest_count:
                reverse_pairs_row = available_pairs_for_bin_matrix[second_inchikey_with_lowest_count]
                reverse_pair_indices = np.where(reverse_pairs_row == inchikey_with_lowest_count)[0]
                pair_frequency[second_inchikey_with_lowest_count, reverse_pair_indices] += 1

            inchikey_counts[inchikey_with_lowest_count] += 1
            inchikey_counts[second_inchikey_with_lowest_count] += 1

            nr_of_pairs_selected += 1
            progress_bar.update(1)

            if np.any(pair_frequency[inchikey_with_lowest_count] < max_resampling):
                heapq.heappush(available_inchikey_indexes,
                               (inchikey_counts[inchikey_with_lowest_count], inchikey_with_lowest_count))

    return pair_frequency, inchikey_counts


def balanced_selection_of_pairs_per_bin(available_pairs_per_bin_matrix: np.ndarray,
                                        settings: SamplingSettings) -> np.ndarray:
    """Ported from ms2deepscore. Balance pair selection across all bins."""
    inchikey_count = np.zeros(available_pairs_per_bin_matrix.shape[1])
    nr_of_pairs_per_bin = determine_nr_of_pairs_per_bin(settings, nr_of_inchikeys=len(inchikey_count))

    pair_frequency_matrixes = []
    for pairs_in_bin in available_pairs_per_bin_matrix:
        pair_frequencies, inchikey_count = select_balanced_pairs(
            pairs_in_bin,
            inchikey_count,
            nr_of_pairs_per_bin,
            settings.max_pair_resampling,
            settings.max_inchikey_sampling)
        pair_frequency_matrixes.append(pair_frequencies)

    pair_frequency_matrixes = np.array(pair_frequency_matrixes)
    pair_frequency_matrixes[pair_frequency_matrixes == 2 * settings.max_pair_resampling] = 0
    return pair_frequency_matrixes


def convert_to_selected_pairs_list(pair_frequency_matrixes: np.ndarray,
                                   available_pairs_per_bin_matrix: np.ndarray,
                                   scores_matrix: np.ndarray,
                                   identifiers: List[str]):
    """Ported from ms2deepscore. Matrix encoding -> ``[(id1, id2, score)]`` per bin."""
    selected_pairs_per_bin = []
    for bin_id, bin_pair_frequency_matrix in enumerate(tqdm.tqdm(pair_frequency_matrixes,
                                                                 desc="Collecting selected pairs")):
        selected_pairs = []
        for inchikey1_index, pair_frequency_row in enumerate(bin_pair_frequency_matrix):
            for column_index, pair_frequency in enumerate(pair_frequency_row):
                if pair_frequency > 0:
                    inchikey2_index = available_pairs_per_bin_matrix[bin_id][inchikey1_index][column_index]
                    score = scores_matrix[bin_id][inchikey1_index][column_index]
                    if inchikey1_index < inchikey2_index:
                        selected_pairs.extend(
                            [(identifiers[inchikey1_index], identifiers[inchikey2_index], score)] * pair_frequency)
                    else:
                        selected_pairs.extend(
                            [(identifiers[inchikey2_index], identifiers[inchikey1_index], score)] * pair_frequency)
                    # drop the mirror entry so a pair is not emitted twice
                    position_of_first = available_pairs_per_bin_matrix[bin_id][inchikey2_index] == inchikey1_index
                    bin_pair_frequency_matrix[inchikey2_index][position_of_first] = 0
        selected_pairs_per_bin.append(selected_pairs)
    return selected_pairs_per_bin


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def sample_training_pairs(smiles_list: List[str],
                          target_pairs: int = 100_000,
                          settings: Optional[SamplingSettings] = None,
                          seed: int = 0) -> List[tuple]:
    """MS2DeepScore-style sampling of ``target_pairs`` molecule pairs.

    Any two molecules in ``smiles_list`` may be paired; selection is balanced
    across Tanimoto-similarity bins and roughly balanced per molecule, following
    ms2deepscore's ``create_spectrum_pair_generator``.

    Parameters
    ----------
    smiles_list : list of str
        All candidate molecule SMILES (duplicates are collapsed).
    target_pairs : int
        Total number of pairs to sample across all bins.
    settings : SamplingSettings, optional
        Sampling hyper-parameters; sensible MS2DeepScore-like defaults are used
        when omitted. ``average_inchikey_sampling_count`` is overwritten from
        ``target_pairs``.
    seed : int
        Seed for the pair shuffling inside the binning step.

    Returns
    -------
    pairs : list of tuple(str, str)
        Deduplicated ``(smile_a, smile_b)`` pairs, ``smile_a <= smile_b``.
    """
    settings = settings or SamplingSettings()
    np.random.seed(seed)

    unique_smiles = sorted(set(smiles_list))
    fingerprints, unique_smiles = compute_fingerprints(unique_smiles, settings.fingerprint_nbits)
    n = len(unique_smiles)
    if n < 2:
        return []

    # Choose the per-inchikey sampling rate so total pairs ~= target_pairs.
    # determine_nr_of_pairs_per_bin -> aimed = (avg/num_bins)*n/2 ; summed over
    # bins that is avg*n/2, so avg = 2*target/n.
    settings.average_inchikey_sampling_count = 2.0 * target_pairs / n

    available_pairs, scores = compute_tanimoto_similarity_per_bin(
        fingerprints, settings.max_pairs_per_bin, settings.same_prob_bins,
        include_diagonal=settings.include_diagonal)

    pair_frequency = balanced_selection_of_pairs_per_bin(available_pairs, settings)
    selected_per_bin = convert_to_selected_pairs_list(pair_frequency, available_pairs, scores, unique_smiles)

    pairs = set()
    for bin_pairs in selected_per_bin:
        for s1, s2, _score in bin_pairs:
            if s1 == s2:
                continue
            a, b = (s1, s2) if s1 <= s2 else (s2, s1)
            pairs.add((a, b))
    return list(pairs)


def cross_fold_nearest_neighbors(smiles_list: List[str],
                                 smile_to_fold: dict,
                                 k: int,
                                 nbits: int = 2048,
                                 block_size: int = 512) -> dict:
    """Top-``k`` highest-Tanimoto neighbors of each molecule, from other folds.

    For each query molecule, the ``k`` molecules of highest Tanimoto similarity
    that live in a *different* fold are returned. This is the "nearest annotated
    reference" candidate set for validation/test pairing; per-split filtering to
    the training folds happens downstream.

    Parameters
    ----------
    smiles_list : list of str
        All molecule SMILES.
    smile_to_fold : dict
        Maps SMILES -> integer fold id.
    k : int
        Number of nearest cross-fold neighbors to keep per molecule.
    nbits : int
        Fingerprint length.
    block_size : int
        Rows scored per matrix block (memory/speed trade-off).

    Returns
    -------
    neighbors : dict
        Maps ``query_smile -> [(ref_smile, ref_fold, tanimoto), ...]`` sorted by
        descending Tanimoto. Molecules whose SMILES fails to parse are skipped.
    """
    unique_smiles = sorted(set(smiles_list))
    fingerprints, unique_smiles = compute_fingerprints(unique_smiles, nbits)
    n = len(unique_smiles)
    if n < 2:
        return {}

    folds = np.array([smile_to_fold[s] for s in unique_smiles])
    popcounts = fingerprints.sum(axis=1).astype(np.int32)

    neighbors = {}
    for start in tqdm.tqdm(range(0, n, block_size), desc="Cross-fold nearest neighbors"):
        stop = min(start + block_size, n)
        block_idx = np.arange(start, stop)
        scores_block = _tanimoto_rows(fingerprints, block_idx, popcounts)

        for local_i, idx in enumerate(block_idx):
            scores = scores_block[local_i].copy()
            # Exclude self and same-fold candidates from consideration.
            scores[folds == folds[idx]] = -1.0
            scores[idx] = -1.0

            valid = np.nonzero(scores >= 0)[0]
            if len(valid) == 0:
                continue
            # Top-k by score (descending).
            if len(valid) > k:
                top = valid[np.argpartition(-scores[valid], k)[:k]]
            else:
                top = valid
            top = top[np.argsort(-scores[top])]

            neighbors[unique_smiles[idx]] = [
                (unique_smiles[j], int(folds[j]), float(scores[j])) for j in top
            ]
    return neighbors
