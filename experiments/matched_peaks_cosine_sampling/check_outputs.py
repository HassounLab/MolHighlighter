#!/usr/bin/env python3
"""Check the joint-sample deliverables named in the plan."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/molhighlighter_yan")
PAIRS = ROOT / "data/matched_peaks_cosine_sampling/pairs.tsv"
SUMMARY = ROOT / "data/matched_peaks_cosine_sampling/sampling_summary.json"
METRICS = ROOT / "experiments/matched_peaks_cosine_sampling/cache/pair_metrics.pkl"
COLUMNS = ROOT / "experiments/matched_peaks_cosine_sampling/cache/pair_distribution_columns.tsv"
NOTEBOOK = ROOT / "experiments/matched_peaks_cosine_sampling/pair_distributions.ipynb"
FIGURES = [
    ROOT / "experiments/matched_peaks_cosine_sampling/figures" / name
    for name in (
        "joint_cell_counts.pdf",
        "joint_matched_peaks_modified_cosine.pdf",
        "joint_matched_peaks_rss.pdf",
        "joint_tanimoto_modified_cosine.pdf",
        "joint_tanimoto_rss.pdf",
        "joint_rss_modified_cosine.pdf",
        "joint_stratification_colorbar.pdf",
    )
]
PROTECTED = (
    ROOT / "data/spectra_first_sampling",
    ROOT / "experiments/spectra_first_sampling",
    ROOT / "data/tanimoto_cosine_sampling",
    ROOT / "experiments/tanimoto_cosine_sampling",
)
MATCHED_LABELS = ("1-2", "3-5", "6-10", "11-20", "21+")


def cosine_bin_index(score: float) -> int:
    if score >= 1.0:
        return 9
    if score < 0.0:
        return 0
    return int(score * 10.0)


def cosine_bin_label(bin_id: int) -> str:
    right = "]" if bin_id == 9 else ")"
    return f"[{bin_id / 10:.1f}, {(bin_id + 1) / 10:.1f}{right}"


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


def main() -> None:
    if not PAIRS.is_file():
        raise SystemExit(f"missing {PAIRS}")
    summary = json.loads(SUMMARY.read_text())
    counts = np.asarray(summary["count_matrix"], dtype=np.int64)
    if counts.shape != (5, 10):
        raise SystemExit(f"count matrix shape is {counts.shape}")
    quota = int(summary["quota"])
    pairs = pd.read_csv(PAIRS, sep="\t")
    if len(pairs) != int(counts.sum()):
        raise SystemExit("pair count does not match the count matrix")
    if int((pairs["n_matched"] == 0).sum()):
        raise SystemExit("a kept row has zero matched peaks")
    cosine = pairs["modified_cosine"].to_numpy(dtype=np.float64)
    n_matched = pairs["n_matched"].to_numpy(dtype=np.int32)
    cosine_bins = np.array([cosine_bin_index(float(value)) for value in cosine], dtype=np.int16)
    matched_bins = np.array([matched_bin_index(int(value)) for value in n_matched], dtype=np.int16)
    if not np.array_equal(cosine_bins, pairs["cosine_bin"].to_numpy()):
        raise SystemExit("cosine bins do not match stored scores")
    if not np.array_equal(matched_bins, pairs["matched_bin"].to_numpy()):
        raise SystemExit("matched-peak bins do not match stored counts")
    cosine_labels = [cosine_bin_label(int(bin_id)) for bin_id in cosine_bins]
    matched_labels = [MATCHED_LABELS[int(bin_id)] for bin_id in matched_bins]
    if cosine_labels != pairs["cosine_bin_label"].astype(str).tolist():
        raise SystemExit("cosine bin labels do not match stored scores")
    if matched_labels != pairs["matched_bin_label"].astype(str).tolist():
        raise SystemExit("matched-peak bin labels do not match stored counts")
    if int(counts.max()) > quota:
        raise SystemExit("a cell exceeds the quota")
    listed = {(item["matched_bin"], item["cosine_bin"]) for item in summary["unfilled_cells"]}
    expected = {(m, c) for m in range(5) for c in range(10) if counts[m, c] < quota}
    if listed != expected:
        raise SystemExit("unfilled cell list does not match the count matrix")
    lo = pairs[["inchikey14_1", "inchikey14_2"]].min(axis=1)
    hi = pairs[["inchikey14_1", "inchikey14_2"]].max(axis=1)
    if np.any(lo.to_numpy() == hi.to_numpy()):
        raise SystemExit("a pair has two spectra from the same molecule")
    cap = (
        pairs.assign(lo=lo, hi=hi)
        .groupby(["lo", "hi", "matched_bin", "cosine_bin"], sort=False)
        .size()
        .max()
    )
    if int(cap) > int(summary["max_per_molecule_pair_per_cell"]):
        raise SystemExit("a molecule pair exceeds the per-cell cap")
    spec_lo = pairs[["spectrum_1_row", "spectrum_2_row"]].min(axis=1)
    spec_hi = pairs[["spectrum_1_row", "spectrum_2_row"]].max(axis=1)
    keys = spec_lo.astype(np.int64) * 10**12 + spec_hi.astype(np.int64)
    if keys.duplicated().any():
        raise SystemExit("an unordered spectrum pair was kept more than once")
    with METRICS.open("rb") as handle:
        payload = pickle.load(handle)
    inchi = np.asarray(payload["inchi_pairs"])
    if inchi.dtype != np.dtype("U14") or inchi.ndim != 2 or inchi.shape[1] != 2:
        raise SystemExit(f"inchi_pairs dtype/shape is {inchi.dtype} {inchi.shape}")
    for name in ("cosine", "tanimoto", "rss", "n_matched"):
        if not np.isfinite(np.asarray(payload[name], dtype=np.float64)).all():
            raise SystemExit(f"{name} has a non-finite value in the pickle")
    columns = pd.read_csv(COLUMNS, sep="\t")
    if not pairs["pair_id"].astype(str).equals(columns["pair_id"].astype(str)):
        raise SystemExit("distribution cache is not aligned with pairs.tsv")
    if not np.array_equal(
        columns["n_matched"].to_numpy(dtype=np.int32),
        pairs["n_matched"].to_numpy(dtype=np.int32),
    ):
        raise SystemExit("cached n_matched does not match pairs.tsv")
    for path in FIGURES:
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing figure {path}")
    notebook = json.loads(NOTEBOOK.read_text())
    executed = [
        cell
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and cell.get("execution_count")
    ]
    if len(executed) < 3:
        raise SystemExit("distribution notebook has no executed outputs")
    for path in PROTECTED:
        if not path.exists():
            raise SystemExit(f"protected path disappeared: {path}")
    print(
        f"Checked {len(pairs):,} pairs, {int((counts < quota).sum())} unfilled cells, "
        f"{payload['n_kept']:,} finite RSS rows."
    )


if __name__ == "__main__":
    main()
