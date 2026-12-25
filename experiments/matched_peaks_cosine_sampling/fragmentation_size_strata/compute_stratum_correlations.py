#!/usr/bin/env python3
"""Correlations within fragmentation and size strata of the matched-peak sample.

The row set, modified cosine, Tanimoto, RSS, and stratified bootstrap are the
ones already used for the joint figures. This script only groups those kept
pairs into the planned bins and calls the existing bootstrap inside each bin.

Example::

    python compute_stratum_correlations.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
EXPERIMENT_DIR = HERE.parent
COLUMNS_PATH = EXPERIMENT_DIR / "cache" / "pair_distribution_columns.tsv"
METRICS_PATH = EXPERIMENT_DIR / "cache" / "pair_metrics.tsv"
STYLE_PATH = Path("/data/molhighlighter_yan/experiments/spectra_first_sampling/make_figures.py")
ARRAY_PATH = HERE / "_kept_rows.npz"
TABLE_PATH = HERE / "strata_correlations.tsv"
SUMMARY_PATH = HERE / "strata_summary.json"
FIGURES_DIR = HERE / "figures"
FIGURE_PATH = FIGURES_DIR / "stratum_correlations.pdf"
ARIAL_PATH = Path("/h/yzhouc01/.local/share/fonts/Arial.ttf")

N_INPUT_EXPECTED = 500_000
N_KEPT_EXPECTED = 493_601
N_MOLECULE_PAIRS_EXPECTED = 385_433
N_WORKERS = 12

FEWER_THAN_THREE = "fewer than 3 directed molecule pairs"
ZERO_VARIANCE = "resampled variable has zero variance"

TABLE_COLUMNS = (
    "family",
    "stratum",
    "lo",
    "hi",
    "n_spectrum_pairs",
    "n_molecule_pairs",
    "comparison",
    "pearson_r",
    "spearman_rho",
    "n_boot",
    "seed",
    "skip_reason",
)

COMPARISONS = (
    ("cosine_tanimoto", "cosine", "tanimoto"),
    ("rss_tanimoto", "rss", "tanimoto"),
    ("cosine_rss", "cosine", "rss"),
)

FAMILIES = (
    {
        "family": "n_matched",
        "title": "Matched peaks",
        "assignment": "spectrum pair",
        "bins": (
            ("0", 0, 1),
            ("1-2", 1, 3),
            ("3-5", 3, 6),
            ("6-10", 6, 11),
            ("11-20", 11, 21),
            ("21-50", 21, 51),
            (">=51", 51, None),
        ),
    },
    {
        "family": "n_peaks_smaller",
        "title": "Smaller peak count",
        "assignment": "spectrum pair",
        "bins": (
            ("1-5", 1, 6),
            ("6-10", 6, 11),
            ("11-20", 11, 21),
            ("21-40", 21, 41),
            ("41-80", 41, 81),
            (">=81", 81, None),
        ),
    },
    {
        "family": "n_heavy_smaller",
        "title": "Smaller heavy-atom count",
        "assignment": "directed molecule pair",
        "bins": (
            ("1-10", 1, 11),
            ("11-20", 11, 21),
            ("21-30", 21, 31),
            ("31-40", 31, 41),
            ("41-50", 41, 51),
            (">=51", 51, None),
        ),
    },
)

_STYLE = None
_ARRAYS = None


class _PrefixStream:
    def __init__(self, prefix: str, stream):
        self.prefix = prefix
        self.stream = stream
        self.pending = ""

    def write(self, text: str) -> int:
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.stream.write(f"{self.prefix}{line}\n")
        self.stream.flush()
        return len(text)

    def flush(self) -> None:
        if self.pending:
            self.stream.write(f"{self.prefix}{self.pending}")
            self.pending = ""
        self.stream.flush()


def load_style():
    spec = importlib.util.spec_from_file_location("spectra_first_figures", STYLE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(STYLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.N_BOOT != 20_000 or module.BOOT_SEED != 0:
        raise RuntimeError(
            f"Stratified bootstrap settings are n={module.N_BOOT}, seed={module.BOOT_SEED}; "
            "this run requires 20000 resamples and seed 0."
        )
    if module.resolve_arial_font() != ARIAL_PATH:
        raise RuntimeError(f"Arial resolved to {module.resolve_arial_font()}, expected {ARIAL_PATH}")
    return module


def load_kept() -> tuple[pd.DataFrame, dict]:
    columns = pd.read_csv(
        COLUMNS_PATH,
        sep="\t",
        usecols=["pair_id", "n_matched", "n_peaks_smaller", "n_heavy_smaller"],
    )
    metrics = pd.read_csv(
        METRICS_PATH,
        sep="\t",
        usecols=[
            "pair_id",
            "modified_cosine",
            "tanimoto",
            "rss",
            "error",
            "inchikey14_1",
            "inchikey14_2",
        ],
        low_memory=False,
    )
    if len(columns) != len(metrics):
        raise RuntimeError(f"Cache lengths differ: {len(columns):,} columns and {len(metrics):,} metrics")
    frame = columns.merge(metrics, on="pair_id", how="inner", validate="one_to_one")
    if len(frame) != N_INPUT_EXPECTED:
        raise RuntimeError(f"Joined {len(frame):,} pairs, expected {N_INPUT_EXPECTED:,}")
    error = frame["error"].fillna("")
    kept_mask = (
        error.eq("")
        & np.isfinite(frame["tanimoto"].to_numpy(dtype=np.float64))
        & np.isfinite(frame["modified_cosine"].to_numpy(dtype=np.float64))
        & np.isfinite(frame["rss"].to_numpy(dtype=np.float64))
    )
    dropped = error.loc[~kept_mask]
    dropped_counts = {str(name): int(count) for name, count in dropped.value_counts().items()}
    n_kept = int(kept_mask.sum())
    if n_kept != N_KEPT_EXPECTED:
        raise RuntimeError(f"Kept {n_kept:,} pairs, expected {N_KEPT_EXPECTED:,}")
    if dropped_counts != {"empty_smarts": N_INPUT_EXPECTED - N_KEPT_EXPECTED}:
        raise RuntimeError(f"Dropped rows are not all empty_smarts: {dropped_counts}")
    kept = frame.loc[kept_mask].reset_index(drop=True)
    info = {
        "n_input_pairs": int(len(frame)),
        "n_joined_pairs": int(len(frame)),
        "n_kept": n_kept,
        "n_dropped": int((~kept_mask).sum()),
        "dropped_error_counts": dropped_counts,
    }
    return kept, info


def directed_inchi(frame: pd.DataFrame) -> np.ndarray:
    inchi = np.empty((len(frame), 2), dtype="U14")
    inchi[:, 0] = frame["inchikey14_1"].astype(str).to_numpy()
    inchi[:, 1] = frame["inchikey14_2"].astype(str).to_numpy()
    if inchi.dtype != np.dtype("U14"):
        raise RuntimeError(f"inchi_pairs dtype is {inchi.dtype}, expected U14")
    lengths = np.char.str_len(inchi)
    if np.any(lengths > 14):
        raise RuntimeError("An InChIKey connectivity block is longer than 14 characters.")
    return inchi


def check_heavy_atom_constant(frame: pd.DataFrame) -> int:
    nunique = frame.groupby(["inchikey14_1", "inchikey14_2"], sort=False)["n_heavy_smaller"].nunique(
        dropna=False
    )
    n_directed = int(nunique.shape[0])
    varying = nunique[nunique > 1]
    if len(varying):
        examples = varying.head(8)
        print(
            f"n_heavy_smaller takes more than one value inside {len(varying):,} directed molecule pairs.",
            flush=True,
        )
        print(examples.to_string(), flush=True)
        raise SystemExit(1)
    if n_directed != N_MOLECULE_PAIRS_EXPECTED:
        raise RuntimeError(
            f"Kept rows contain {n_directed:,} directed molecule pairs, expected {N_MOLECULE_PAIRS_EXPECTED:,}"
        )
    return n_directed


def bin_ids(values: np.ndarray, bins) -> np.ndarray:
    index = np.full(values.shape, -1, dtype=np.int16)
    for slot, (_label, lo, hi) in enumerate(bins):
        if hi is None:
            mask = values >= lo
        else:
            mask = (values >= lo) & (values < hi)
        if np.any(index[mask] >= 0):
            raise RuntimeError("Bin edges overlap")
        index[mask] = slot
    missing = int(np.sum(index < 0))
    if missing:
        raise RuntimeError(f"{missing:,} kept pairs fall outside the planned bins")
    return index


def save_arrays(frame: pd.DataFrame, inchi: np.ndarray) -> None:
    np.savez(
        ARRAY_PATH,
        cosine=frame["modified_cosine"].to_numpy(dtype=np.float64),
        tanimoto=frame["tanimoto"].to_numpy(dtype=np.float64),
        rss=frame["rss"].to_numpy(dtype=np.float64),
        inchi=inchi,
    )


def _ensure_worker_state():
    global _STYLE, _ARRAYS
    if _STYLE is None:
        _STYLE = load_style()
    if _ARRAYS is None:
        loaded = np.load(ARRAY_PATH, allow_pickle=False)
        _ARRAYS = {
            "cosine": loaded["cosine"],
            "tanimoto": loaded["tanimoto"],
            "rss": loaded["rss"],
            "inchi": loaded["inchi"],
        }
        if _ARRAYS["inchi"].dtype != np.dtype("U14"):
            raise RuntimeError(f"Saved inchi dtype is {_ARRAYS['inchi'].dtype}")


def _init_worker() -> None:
    _ensure_worker_state()


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return format(float(value), ".17g")
    return str(value)


def _row(task, comparison: str, stat, skip_reason: str) -> dict:
    computed = skip_reason == ""
    return {
        "family": task["family"],
        "stratum": task["stratum"],
        "lo": task["lo"],
        "hi": task["hi"],
        "n_spectrum_pairs": task["n_spectrum_pairs"],
        "n_molecule_pairs": task["n_molecule_pairs"],
        "comparison": comparison,
        "pearson_r": None if stat is None else stat["r"],
        "spearman_rho": None if stat is None else stat["rho"],
        "n_boot": int(_STYLE.N_BOOT) if computed else None,
        "seed": int(_STYLE.BOOT_SEED) if computed else None,
        "skip_reason": skip_reason,
    }


def _compute(task) -> dict:
    _ensure_worker_state()
    style = _STYLE
    indices = task["indices"]
    inchi = _ARRAYS["inchi"][indices]
    groups = style.molecule_pair_groups(inchi)
    n_molecule_pairs = len(groups)
    task = dict(task)
    task["n_spectrum_pairs"] = int(len(indices))
    task["n_molecule_pairs"] = int(n_molecule_pairs)
    if n_molecule_pairs < 3:
        rows = [_row(task, name, None, FEWER_THAN_THREE) for name, _x, _y in COMPARISONS]
        return {"family": task["family"], "stratum": task["stratum"], "rows": rows, "seconds": 0.0}

    columns = {name: _ARRAYS[name][indices] for name in ("cosine", "tanimoto", "rss")}
    usable = []
    skipped = {}
    for name, x_name, y_name in COMPARISONS:
        if np.ptp(columns[x_name]) == 0.0 or np.ptp(columns[y_name]) == 0.0:
            skipped[name] = ZERO_VARIANCE
        else:
            usable.append((name, columns[x_name], columns[y_name]))

    stats = {}
    started = time.perf_counter()
    if usable:
        batch = 200 if n_molecule_pairs > 100_000 else 500
        print(
            f"groups={n_molecule_pairs:,}  spectrum_pairs={len(indices):,}  "
            f"batch={batch}  comparisons={len(usable)}",
            flush=True,
        )
        fitted = style.stratified_pearson_and_line(
            [(x, y) for _name, x, y in usable],
            groups,
            n_boot=style.N_BOOT,
            seed=style.BOOT_SEED,
            batch=batch,
        )
        for (name, _x, _y), stat in zip(usable, fitted):
            if np.isfinite(stat["r"]) and np.isfinite(stat["rho"]):
                stats[name] = stat
            else:
                skipped[name] = ZERO_VARIANCE
    seconds = time.perf_counter() - started
    rows = []
    for name, _x_name, _y_name in COMPARISONS:
        if name in stats:
            rows.append(_row(task, name, stats[name], ""))
        else:
            rows.append(_row(task, name, None, skipped[name]))
    return {"family": task["family"], "stratum": task["stratum"], "rows": rows, "seconds": seconds}


def _worker(task) -> dict:
    prefix = f"{task['family']} {task['stratum']}: "
    old = sys.stdout
    sys.stdout = _PrefixStream(prefix, old)
    try:
        return _compute(task)
    finally:
        sys.stdout.flush()
        sys.stdout = old


def write_table(done: dict) -> None:
    lines = ["\t".join(TABLE_COLUMNS)]
    for family in FAMILIES:
        for label, _lo, _hi in family["bins"]:
            rows = done.get((family["family"], label))
            if rows is None:
                continue
            for row in rows:
                lines.append("\t".join(_cell(row[column]) for column in TABLE_COLUMNS))
    payload = "\n".join(lines) + "\n"
    temporary = TABLE_PATH.with_suffix(".tsv.tmp")
    temporary.write_text(payload)
    temporary.replace(TABLE_PATH)


def load_finished() -> dict:
    if not TABLE_PATH.is_file():
        return {}
    frame = pd.read_csv(TABLE_PATH, sep="\t", dtype=str, keep_default_na=False)
    if list(frame.columns) != list(TABLE_COLUMNS):
        raise RuntimeError(f"Existing table columns are {list(frame.columns)}")
    done = {}
    expected = [name for name, _x, _y in COMPARISONS]
    for (family, stratum), group in frame.groupby(["family", "stratum"], sort=False):
        if list(group["comparison"]) != expected:
            continue
        rows = []
        for record in group.to_dict("records"):
            rows.append(
                {
                    "family": record["family"],
                    "stratum": record["stratum"],
                    "lo": int(record["lo"]),
                    "hi": None if record["hi"] == "" else int(record["hi"]),
                    "n_spectrum_pairs": int(record["n_spectrum_pairs"]),
                    "n_molecule_pairs": int(record["n_molecule_pairs"]),
                    "comparison": record["comparison"],
                    "pearson_r": None if record["pearson_r"] == "" else float(record["pearson_r"]),
                    "spearman_rho": None if record["spearman_rho"] == "" else float(record["spearman_rho"]),
                    "n_boot": None if record["n_boot"] == "" else int(record["n_boot"]),
                    "seed": None if record["seed"] == "" else int(record["seed"]),
                    "skip_reason": record["skip_reason"],
                }
            )
        done[(family, stratum)] = rows
    return done


def build_tasks(frame: pd.DataFrame, done: dict) -> list[dict]:
    tasks = []
    for family in FAMILIES:
        values = frame[family["family"]].to_numpy(dtype=np.float64)
        indexes = bin_ids(values, family["bins"])
        for slot, (label, lo, hi) in enumerate(family["bins"]):
            if (family["family"], label) in done:
                continue
            selected = np.flatnonzero(indexes == slot).astype(np.int32, copy=False)
            tasks.append(
                {
                    "family": family["family"],
                    "stratum": label,
                    "lo": lo,
                    "hi": hi,
                    "indices": selected,
                    "n_spectrum_pairs": int(len(selected)),
                    "n_molecule_pairs": None,
                }
            )
    tasks.sort(key=lambda task: len(task["indices"]), reverse=True)
    return tasks


def validate_table(frame: pd.DataFrame) -> None:
    expected = []
    bins = {(family["family"], label): (lo, hi) for family in FAMILIES for label, lo, hi in family["bins"]}
    for family in FAMILIES:
        for label, _lo, _hi in family["bins"]:
            for name, _x, _y in COMPARISONS:
                expected.append((family["family"], label, name))
    got = list(zip(frame["family"], frame["stratum"], frame["comparison"]))
    if got != expected:
        raise RuntimeError("strata_correlations.tsv is missing a stratum or comparison")
    for record in frame.to_dict("records"):
        lo, hi = bins[(record["family"], record["stratum"])]
        if int(record["lo"]) != lo:
            raise RuntimeError(f"Unexpected lo for {record['family']} {record['stratum']}")
        recorded_hi = None if record["hi"] == "" else int(record["hi"])
        if recorded_hi != hi:
            raise RuntimeError(f"Unexpected hi for {record['family']} {record['stratum']}")
        computed = record["skip_reason"] == ""
        if computed:
            if record["n_boot"] != "20000" or record["seed"] != "0":
                raise RuntimeError(f"Computed row does not record 20000 resamples and seed 0: {record}")
            if record["pearson_r"] == "" or record["spearman_rho"] == "":
                raise RuntimeError(f"Computed row is missing a coefficient: {record}")
        else:
            if record["skip_reason"] not in (FEWER_THAN_THREE, ZERO_VARIANCE):
                raise RuntimeError(f"Unexpected skip reason: {record['skip_reason']}")
            if record["pearson_r"] != "" or record["spearman_rho"] != "" or record["n_boot"] != "" or record["seed"] != "":
                raise RuntimeError(f"Skipped row still has a coefficient: {record}")


def draw_figure(frame: pd.DataFrame, style) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.configure_style()
    colors = {
        "cosine_tanimoto": ("#0072B2", "-"),
        "rss_tanimoto": ("#D55E00", "--"),
        "cosine_rss": ("#009E73", "-."),
    }
    metrics = (("pearson_r", "Pearson r"), ("spearman_rho", "Spearman rho"))
    width = 10.6
    height = 5.6
    fig, axes = plt.subplots(2, 3, figsize=(width, height), sharex="col", sharey=True)
    for column, family in enumerate(FAMILIES):
        labels = [label for label, _lo, _hi in family["bins"]]
        positions = np.arange(len(labels), dtype=float)
        subset = frame.loc[frame["family"] == family["family"]]
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, column]
            for name, _x, _y in COMPARISONS:
                color, linestyle = colors[name]
                matched = subset.loc[subset["comparison"] == name].set_index("stratum")
                series = np.array(
                    [
                        np.nan if matched.at[label, metric] == "" else float(matched.at[label, metric])
                        for label in labels
                    ],
                    dtype=float,
                )
                ax.plot(
                    positions,
                    series,
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    markersize=3.2,
                    markerfacecolor=color,
                    markeredgewidth=0.0,
                    linewidth=1.0,
                    label=name,
                )
            ax.set_xlim(-0.35, len(labels) - 0.65)
            if row == 0:
                ax.set_title(family["title"], fontsize=style.AXIS_LABEL_SIZE, fontname=style.FONT_FAMILY, pad=4)
            if column == 0:
                ax.set_ylabel(ylabel, fontsize=style.AXIS_LABEL_SIZE, fontname=style.FONT_FAMILY, color="black")
            ax.set_xticks(positions)
            ax.set_xticklabels(labels)
            ax.tick_params(
                axis="both",
                which="major",
                direction=style.TICK_DIRECTION,
                length=style.TICK_LENGTH_PT,
                width=style.TICK_WIDTH_PT,
                labelsize=style.TICK_LABEL_SIZE,
                color="black",
                labelcolor="black",
            )
            ax.minorticks_off()
            ax.grid(False)
            ax.set_facecolor("white")
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(style.SPINE_WIDTH_PT)
                spine.set_color("black")
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontname(style.FONT_FAMILY)
                label.set_fontsize(style.TICK_LABEL_SIZE)
    for ax in axes[1, :]:
        for label in ax.get_xticklabels():
            label.set_rotation(40)
            label.set_ha("right")
            label.set_rotation_mode("anchor")
    finite = []
    for metric, _ylabel in metrics:
        for value in frame[metric]:
            if value != "":
                finite.append(float(value))
    if finite:
        low = min(finite)
        high = max(finite)
        pad = max((high - low) * 0.08, 0.02)
        axes[0, 0].set_ylim(low - pad, high + pad)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        frameon=False,
        fontsize=style.AXIS_LABEL_SIZE,
        handlelength=2.6,
        columnspacing=1.4,
    )
    fig.subplots_adjust(
        left=0.55 / width,
        right=1.0 - 0.12 / width,
        bottom=0.62 / height,
        top=1.0 - 0.48 / height,
        wspace=0.28 / 3.15,
        hspace=0.28 / 2.15,
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, format="pdf", dpi=style.FIGURE_DPI)
    plt.close(fig)
    if not FIGURE_PATH.is_file() or FIGURE_PATH.stat().st_size == 0:
        raise RuntimeError(f"Figure was not written: {FIGURE_PATH}")


def write_summary(info: dict, n_directed: int, elapsed: float | None) -> None:
    summary = {
        "inputs": {
            "pair_distribution_columns": str(COLUMNS_PATH),
            "pair_metrics": str(METRICS_PATH),
            "n_input_pairs": info["n_input_pairs"],
            "n_joined_pairs": info["n_joined_pairs"],
            "n_kept": info["n_kept"],
            "n_dropped": info["n_dropped"],
            "dropped_error_counts": info["dropped_error_counts"],
            "n_directed_molecule_pairs": n_directed,
        },
        "keep_rule": (
            "Keep a pair only when error is empty and Tanimoto, modified cosine, "
            "and RSS are all finite. The same pair set is used for every stratum."
        ),
        "n_heavy_smaller_check": {
            "constant_within_directed_molecule_pair": True,
            "n_directed_pairs_with_multiple_values": 0,
            "rule": (
                "Directed keys are (inchikey14_1, inchikey14_2) as stored. "
                "n_heavy_smaller does not vary inside a directed molecule pair, "
                "so each heavy-atom stratum contains whole directed molecule pairs."
            ),
        },
        "bins": {
            family["family"]: {
                "assignment": family["assignment"],
                "closed": "left",
                "open": "right",
                "top_bin": "no upper bound",
                "edges": [
                    {"label": label, "lo": lo, "hi": hi} for label, lo, hi in family["bins"]
                ],
            }
            for family in FAMILIES
        },
        "correlation_table": str(TABLE_PATH),
        "figure": str(FIGURE_PATH),
        "correlation": {
            "function": "experiments/spectra_first_sampling/make_figures.py:stratified_pearson_and_line",
            "n_boot": 20000,
            "seed": 0,
            "seed_restart": "each stratum",
            "resample": (
                "Each resample draws one spectrum pair from every directed molecule "
                "pair that has at least one kept spectrum pair in that stratum."
            ),
            "reported": "The mean Pearson r and the mean Spearman rho. Coefficients are not drawn on the axes.",
            "same_resampled_indexes": True,
            "comparisons": [
                {"name": "cosine_tanimoto", "pair": ["modified cosine", "Tanimoto"]},
                {"name": "rss_tanimoto", "pair": ["RSS", "Tanimoto"]},
                {"name": "cosine_rss", "pair": ["modified cosine", "RSS"]},
            ],
            "skip": (
                "If a stratum has fewer than 3 directed molecule pairs, or a resampled "
                "variable has zero variance, the coefficients are left blank and the reason is recorded."
            ),
        },
        "figure_layout": (
            "One column per family. Pearson r is the top row and Spearman rho is the bottom row. "
            "Each axes has one line per comparison, in stratum order. Blank coefficients are omitted."
        ),
        "elapsed_seconds": None if elapsed is None else elapsed,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    started = time.perf_counter()
    print("Loading cached pair columns and metrics", flush=True)
    kept, info = load_kept()
    print(
        f"Joined {info['n_joined_pairs']:,} pairs; kept {info['n_kept']:,}; "
        f"dropped {info['n_dropped']:,} ({info['dropped_error_counts']})",
        flush=True,
    )
    n_directed = check_heavy_atom_constant(kept)
    print(
        f"n_heavy_smaller is constant inside all {n_directed:,} directed molecule pairs",
        flush=True,
    )
    inchi = directed_inchi(kept)
    save_arrays(kept, inchi)
    done = load_finished()
    if done:
        print(f"Resuming with {len(done)} finished strata already in {TABLE_PATH.name}", flush=True)
    tasks = build_tasks(kept, done)
    write_summary(info, n_directed, None)
    del kept
    print(f"Strata to compute: {len(tasks)}", flush=True)
    if tasks:
        workers = min(N_WORKERS, len(tasks))
        print(f"Workers: {workers}", flush=True)
        context = get_context("spawn")
        with context.Pool(processes=workers, initializer=_init_worker) as pool:
            for result in pool.imap_unordered(_worker, tasks):
                done[(result["family"], result["stratum"])] = result["rows"]
                write_table(done)
                bits = []
                for row in result["rows"]:
                    if row["skip_reason"]:
                        bits.append(f"{row['comparison']} skipped ({row['skip_reason']})")
                    else:
                        bits.append(
                            f"{row['comparison']} r={row['pearson_r']:.4f} rho={row['spearman_rho']:.4f}"
                        )
                print(
                    f"Finished {result['family']} {result['stratum']}  "
                    f"{result['seconds']:.1f}s  " + "  ".join(bits),
                    flush=True,
                )
    write_table(done)
    table = pd.read_csv(TABLE_PATH, sep="\t", dtype=str, keep_default_na=False)
    validate_table(table)
    style = load_style()
    draw_figure(table, style)
    elapsed = time.perf_counter() - started
    write_summary(info, n_directed, elapsed)
    if ARRAY_PATH.exists():
        ARRAY_PATH.unlink()
    print(f"Wrote {TABLE_PATH}", flush=True)
    print(f"Wrote {SUMMARY_PATH}", flush=True)
    print(f"Wrote {FIGURE_PATH} ({FIGURE_PATH.stat().st_size:,} bytes)", flush=True)
    print(f"Elapsed {elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
