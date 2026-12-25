#!/usr/bin/env python3
"""Hexbin figures and the joint-cell count heatmap.

The similarity panels match the RSS comparison figures: each hex is the mean
molecule-pair stratification weight, and the line is the mean stratified
ordinary-least-squares fit. Pearson r and Spearman rho are printed and are
not drawn on the axes.

Example::

    python make_figures.py
"""

from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
PAIRS_PATH = Path("/data/molhighlighter_yan/data/matched_peaks_cosine_sampling/pairs.tsv")
SUMMARY_PATH = Path("/data/molhighlighter_yan/data/matched_peaks_cosine_sampling/sampling_summary.json")
METRICS_PATH = EXPERIMENT_DIR / "cache" / "pair_metrics.pkl"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
STYLE_PATH = Path("/data/molhighlighter_yan/experiments/spectra_first_sampling/make_figures.py")
MATCHED_LABELS = ("1-2", "3-5", "6-10", "11-20", "21+")

PANEL_SPECS = [
    {
        "letter": "a",
        "name": "matched_cosine",
        "file": "joint_matched_peaks_modified_cosine.pdf",
        "x": "n_matched",
        "y": "cosine",
        "xlabel": "Matched peaks",
        "ylabel": "Modified cosine similarity",
        "x_unit": True,
    },
    {
        "letter": "b",
        "name": "matched_rss",
        "file": "joint_matched_peaks_rss.pdf",
        "x": "n_matched",
        "y": "rss",
        "xlabel": "Matched peaks",
        "ylabel": "RSS",
        "x_unit": True,
    },
    {
        "letter": "c",
        "name": "tanimoto_cosine",
        "file": "joint_tanimoto_modified_cosine.pdf",
        "x": "tanimoto",
        "y": "cosine",
        "xlabel": "Tanimoto similarity",
        "ylabel": "Modified cosine similarity",
        "x_unit": False,
    },
    {
        "letter": "d",
        "name": "tanimoto_rss",
        "file": "joint_tanimoto_rss.pdf",
        "x": "tanimoto",
        "y": "rss",
        "xlabel": "Tanimoto similarity",
        "ylabel": "RSS",
        "x_unit": False,
    },
    {
        "letter": "e",
        "name": "rss_cosine",
        "file": "joint_rss_modified_cosine.pdf",
        "x": "rss",
        "y": "cosine",
        "xlabel": "RSS",
        "ylabel": "Modified cosine similarity",
        "x_unit": False,
    },
]


def load_style():
    spec = importlib.util.spec_from_file_location("spectra_first_figures", STYLE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(STYLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_figure(style, fig, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, format="pdf", dpi=style.FIGURE_DPI)
    plt.close(fig)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Figure was not written: {path}")
    print(f"Saved {path}", flush=True)
    return path


def load_counts() -> np.ndarray:
    summary = json.loads(SUMMARY_PATH.read_text())
    counts = np.asarray(summary["count_matrix"], dtype=np.int64)
    if counts.shape != (5, 10):
        raise RuntimeError(f"Expected a 5x10 count matrix, found {counts.shape}")
    pairs = pd.read_csv(PAIRS_PATH, sep="\t", usecols=["matched_bin", "cosine_bin"])
    table = np.zeros((5, 10), dtype=np.int64)
    grouped = pairs.groupby(["matched_bin", "cosine_bin"], sort=False).size()
    for (mbin, cbin), count in grouped.items():
        table[int(mbin), int(cbin)] = int(count)
    if not np.array_equal(table, counts):
        raise RuntimeError("sampling_summary.json counts do not match pairs.tsv")
    return counts


def draw_count_heatmap(style, counts: np.ndarray):
    fig, ax = plt.subplots(figsize=(style.PANEL_WIDTH_IN, style.PANEL_HEIGHT_IN))
    vmax = max(float(counts.max()), 1.0)
    ax.imshow(counts.T, origin="lower", cmap=style.CMAP, vmin=0.0, vmax=vmax, interpolation="nearest")
    midpoint = vmax / 2.0
    for mbin in range(5):
        for cbin in range(10):
            value = int(counts[mbin, cbin])
            color = "white" if value > midpoint else "black"
            ax.text(
                mbin,
                cbin,
                f"{value}",
                ha="center",
                va="center",
                fontsize=4.0,
                fontname=style.FONT_FAMILY,
                color=color,
            )
    style.style_axis(ax, "Matched-peak bin", "Modified cosine bin")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.5, 9.5)
    ax.set_xticks(range(5))
    ax.set_yticks(range(10))
    ax.set_xticklabels(list(MATCHED_LABELS))
    ax.set_yticklabels([f"{index / 10:.1f}" for index in range(10)])
    style.apply_tick_fonts(ax)
    style.apply_panel_layout(fig)
    return fig


def hexbin_limits(style, x, y, weights, extent):
    fig, ax = plt.subplots(figsize=(2, 2))
    collection = ax.hexbin(
        x,
        y,
        C=weights,
        reduce_C_function=np.mean,
        gridsize=style.HEX_GRIDSIZE,
        bins="log",
        cmap=style.CMAP,
        mincnt=1,
        linewidths=0.0,
        extent=extent,
    )
    vmin = float(collection.norm.vmin)
    vmax = float(collection.norm.vmax)
    plt.close(fig)
    return vmin, vmax


def draw_matched_panel(style, spec, columns, pair_weight, bootstrap, vmin, vmax, x_max: float):
    fig, ax = plt.subplots(figsize=(style.PANEL_WIDTH_IN, style.PANEL_HEIGHT_IN))
    extent = (0.0, float(x_max), 0.0, 1.0)
    ax.hexbin(
        columns[spec["x"]],
        columns[spec["y"]],
        C=pair_weight,
        reduce_C_function=np.mean,
        gridsize=style.HEX_GRIDSIZE,
        bins="log",
        cmap=style.CMAP,
        mincnt=1,
        linewidths=0.0,
        edgecolors="none",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
    )
    stat = bootstrap[spec["name"]]
    x_line = np.asarray([0.0, float(x_max)], dtype=float)
    ax.plot(
        x_line,
        stat["intercept"] + stat["slope"] * x_line,
        color=style.FIT_COLOR,
        linestyle="-",
        linewidth=style.FIT_LINE_WIDTH_PT,
        solid_capstyle="butt",
        zorder=3,
    )
    style.style_axis(ax, spec["xlabel"], spec["ylabel"])
    ax.set_xlim(0.0, float(x_max))
    ax.set_ylim(*style.AXIS_LIM)
    ax.set_yticks(list(style.SIMILARITY_TICKS))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(style.similarity_tick))
    style.apply_tick_fonts(ax)
    style.apply_panel_layout(fig)
    return fig


def main() -> None:
    style = load_style()
    style.configure_style()
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(METRICS_PATH)
    with METRICS_PATH.open("rb") as handle:
        metrics = pickle.load(handle)
    inchi_pairs = np.asarray(metrics["inchi_pairs"])
    if inchi_pairs.dtype != np.dtype("U14"):
        raise RuntimeError(f"inchi_pairs dtype is {inchi_pairs.dtype}, expected U14")
    columns = {
        "cosine": np.asarray(metrics["cosine"], dtype=np.float64),
        "tanimoto": np.asarray(metrics["tanimoto"], dtype=np.float64),
        "rss": np.asarray(metrics["rss"], dtype=np.float64),
        "n_matched": np.asarray(metrics["n_matched"], dtype=np.float64),
    }
    if not (
        np.isfinite(columns["cosine"]).all()
        and np.isfinite(columns["tanimoto"]).all()
        and np.isfinite(columns["rss"]).all()
        and np.isfinite(columns["n_matched"]).all()
    ):
        raise RuntimeError("pair_metrics.pkl contains a non-finite value.")
    x_max = float(np.quantile(columns["n_matched"], 0.99))
    n_above = int(np.sum(columns["n_matched"] > x_max))
    print(
        f"Matched-peak hexbin x-axis clipped at the 99th percentile {x_max:g}; "
        f"{n_above:,} kept pairs lie above the clip",
        flush=True,
    )
    weights = style.pair_weights(inchi_pairs)
    print(f"Spectrum pairs: {len(columns['rss']):,}")
    print(f"Molecule pairs: {len(np.unique(inchi_pairs, axis=0)):,}")
    print(
        f"Stratification weight  min={weights.min():.4f}  "
        f"max={weights.max():.4f}  mean={weights.mean():.4f}"
    )
    limits = []
    for spec in PANEL_SPECS:
        if spec["x_unit"]:
            limits.append(
                hexbin_limits(
                    style,
                    columns[spec["x"]],
                    columns[spec["y"]],
                    weights,
                    (0.0, x_max, 0.0, 1.0),
                )
            )
        else:
            limits.append(style.hexbin_weight_limits(columns[spec["x"]], columns[spec["y"]], weights))
    vmin = min(item[0] for item in limits)
    vmax = max(item[1] for item in limits)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise RuntimeError(f"Invalid shared weight scale: {vmin} to {vmax}")
    print(f"Shared weight scale  {vmin:.3e} to {vmax:.3e}")

    groups = style.molecule_pair_groups(inchi_pairs)
    batch = 200 if len(groups) > 100_000 else 500
    print(
        f"Computing stratified bootstrap (n={style.N_BOOT:,}, seed={style.BOOT_SEED}, "
        f"groups={len(groups):,}, batch={batch})"
    )
    series = [(columns[spec["x"]], columns[spec["y"]]) for spec in PANEL_SPECS]
    stats = style.stratified_pearson_and_line(series, groups, n_boot=style.N_BOOT, seed=style.BOOT_SEED, batch=batch)
    bootstrap = {spec["name"]: stat for spec, stat in zip(PANEL_SPECS, stats)}
    save_figure(style, draw_count_heatmap(style, load_counts()), "joint_cell_counts.pdf")
    for spec in PANEL_SPECS:
        stat = bootstrap[spec["name"]]
        print(
            f"Panel {spec['letter']}  Pearson r = {stat['r']:.4f}    "
            f"Spearman rho = {stat['rho']:.4f}    "
            f"({spec['xlabel']} vs {spec['ylabel']})"
        )
        print(f"Guide line: y = {stat['intercept']:.4f} + {stat['slope']:.4f} x")
        if spec["x_unit"]:
            figure = draw_matched_panel(style, spec, columns, weights, bootstrap, vmin, vmax, x_max)
        else:
            figure = style.draw_similarity_panel(spec, columns, weights, bootstrap, vmin, vmax)
        save_figure(style, figure, spec["file"])
    save_figure(style, style.draw_shared_colorbar(vmin, vmax), "joint_stratification_colorbar.pdf")
    print(f"Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
