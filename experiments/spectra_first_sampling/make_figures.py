#!/usr/bin/env python3
"""Hexbin figures for the modified-cosine sample.

The panels match the RSS comparison figures: each hex is the mean
molecule-pair stratification weight, and the line is the mean stratified
ordinary-least-squares fit. Pearson r and Spearman rho are printed and are
not drawn on the axes. There is no predicted-RSS panel because this sample
is not scored by a model.

Example::

    python make_figures.py
"""

from __future__ import annotations

import os
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from scipy.stats import rankdata

EXPERIMENT_DIR = Path(__file__).resolve().parent
METRICS_PATH = EXPERIMENT_DIR / "cache" / "pair_metrics.pkl"
FIGURES_DIR = EXPERIMENT_DIR / "figures"

N_BOOT = 20_000
BOOT_SEED = 0

PANEL_WIDTH_IN = 3.5
PANEL_HEIGHT_IN = 2.0
MARGIN_LEFT_IN = 0.50
MARGIN_RIGHT_IN = 0.14
MARGIN_BOTTOM_IN = 0.50
MARGIN_TOP_IN = 0.14
COLORBAR_WIDTH_IN = PANEL_WIDTH_IN
COLORBAR_BAR_IN = 0.14
COLORBAR_PAD_TOP_IN = 0.06
COLORBAR_PAD_BOTTOM_IN = 0.42
COLORBAR_HEIGHT_IN = COLORBAR_PAD_TOP_IN + COLORBAR_BAR_IN + COLORBAR_PAD_BOTTOM_IN

FIGURE_DPI = 300
FONT_FAMILY = "Arial"
FONT_SIZE = 7
AXIS_LABEL_SIZE = 7
TICK_LABEL_SIZE = 6
COLORBAR_LABEL_SIZE = 7
TICK_DIRECTION = "out"
TICK_LENGTH_PT = 2.5
TICK_WIDTH_PT = 0.6
SPINE_WIDTH_PT = 0.6
FIT_LINE_WIDTH_PT = 1.0
HEX_GRIDSIZE = 100
AXIS_LIM = (0.0, 1.0)
AXIS_EXTENT = (0.0, 1.0, 0.0, 1.0)
SIMILARITY_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
CMAP = "viridis"
FIT_COLOR = (0.80, 0.00, 0.00)
COLORBAR_TITLE = "mean stratification weight"

PANEL_SPECS = [
    {
        "letter": "a",
        "name": "tanimoto_cosine",
        "file": "spectra_first_tanimoto_modified_cosine.pdf",
        "x": "tanimoto",
        "y": "cosine",
        "xlabel": "Tanimoto similarity",
        "ylabel": "Modified cosine similarity",
    },
    {
        "letter": "b",
        "name": "tanimoto_rss",
        "file": "spectra_first_tanimoto_rss.pdf",
        "x": "tanimoto",
        "y": "rss",
        "xlabel": "Tanimoto similarity",
        "ylabel": "RSS",
    },
    {
        "letter": "c",
        "name": "rss_cosine",
        "file": "spectra_first_rss_modified_cosine.pdf",
        "x": "rss",
        "y": "cosine",
        "xlabel": "RSS",
        "ylabel": "Modified cosine similarity",
    },
]


def resolve_arial_font() -> Path:
    override = os.environ.get("ARIAL_FONT_PATH")
    candidates = []
    if override:
        candidates.append(Path(override))
    font_dir = Path.home() / ".local/share/fonts"
    candidates.extend(
        [
            font_dir / "Arial.ttf",
            Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
            Path("/usr/share/fonts/truetype/msttcorefonts/arial.ttf"),
            Path("/usr/share/fonts/TTF/arial.ttf"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Arial was not found. Set ARIAL_FONT_PATH to Arial.ttf.")


def configure_style() -> None:
    arial = resolve_arial_font()
    font_dir = arial.parent
    for face in ("Arial.ttf", "Arial-Italic.ttf", "Arial-Bold.ttf", "Arial-BoldItalic.ttf"):
        face_path = font_dir / face
        if face_path.is_file():
            font_manager.fontManager.addfont(str(face_path))
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.linewidth": SPINE_WIDTH_PT,
            "axes.unicode_minus": False,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "xtick.direction": TICK_DIRECTION,
            "ytick.direction": TICK_DIRECTION,
            "xtick.major.size": TICK_LENGTH_PT,
            "ytick.major.size": TICK_LENGTH_PT,
            "xtick.major.width": TICK_WIDTH_PT,
            "ytick.major.width": TICK_WIDTH_PT,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": FIGURE_DPI,
            "savefig.dpi": FIGURE_DPI,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": None,
            "axes.grid": False,
        }
    )
    print(f"Arial: {arial}")


def pair_weights(inchi_pairs: np.ndarray) -> np.ndarray:
    _unique, inverse, counts = np.unique(inchi_pairs, axis=0, return_inverse=True, return_counts=True)
    return (1.0 / counts)[inverse]


def molecule_pair_groups(inchi_pairs: np.ndarray):
    order = {}
    groups = []
    for index, pair in enumerate(map(tuple, inchi_pairs)):
        slot = order.get(pair)
        if slot is None:
            order[pair] = len(groups)
            groups.append([index])
        else:
            groups[slot].append(index)
    return [np.asarray(group, dtype=np.int32) for group in groups]


def _pack_groups(groups):
    by_size = defaultdict(list)
    for j, group in enumerate(groups):
        by_size[len(group)].append(j)
    packed = []
    for size, js in by_size.items():
        js_arr = np.asarray(js, dtype=np.int32)
        mat = np.stack([groups[j] for j in js]).astype(np.int32, copy=False)
        packed.append((js_arr, mat))
    return packed


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xr = rankdata(x, axis=1, method="average")
    yr = rankdata(y, axis=1, method="average")
    xr = xr - xr.mean(axis=1, keepdims=True)
    yr = yr - yr.mean(axis=1, keepdims=True)
    cov = np.sum(xr * yr, axis=1)
    sx = np.sum(xr * xr, axis=1)
    sy = np.sum(yr * yr, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return cov / np.sqrt(sx * sy)


def stratified_pearson_and_line(series, groups, n_boot: int, seed: int, batch: int = 500):
    """Mean Pearson r, Spearman rho, intercept, and slope over stratified resamples."""
    packed = _pack_groups(groups)
    n_groups = len(groups)
    rng = np.random.RandomState(seed)
    n_series = len(series)
    r_sum = np.zeros(n_series, dtype=np.float64)
    a_sum = np.zeros(n_series, dtype=np.float64)
    b_sum = np.zeros(n_series, dtype=np.float64)
    rho_sum = np.zeros(n_series, dtype=np.float64)
    n_valid = np.zeros(n_series, dtype=np.int64)
    n_rho = np.zeros(n_series, dtype=np.int64)
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        idx = np.empty((b, n_groups), dtype=np.int32)
        for js, mat in packed:
            n_j, size = mat.shape
            draw = rng.randint(0, size, size=(b, n_j))
            picked = np.take_along_axis(mat, draw.T, axis=1).T
            idx[:, js] = picked
        for k, (x, y) in enumerate(series):
            xb = x[idx]
            yb = y[idx]
            x_mean = xb.mean(axis=1, keepdims=True)
            y_mean = yb.mean(axis=1, keepdims=True)
            xc = xb - x_mean
            yc = yb - y_mean
            var = np.sum(xc * xc, axis=1)
            cov = np.sum(xc * yc, axis=1)
            sy2 = np.sum(yc * yc, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                slope = cov / var
                intercept = y_mean.ravel() - slope * x_mean.ravel()
                r = cov / np.sqrt(var * sy2)
            ok = np.isfinite(r) & np.isfinite(slope) & np.isfinite(intercept)
            r_sum[k] += np.sum(r[ok])
            a_sum[k] += np.sum(intercept[ok])
            b_sum[k] += np.sum(slope[ok])
            n_valid[k] += int(np.sum(ok))
            rho = _spearman_rho(xb, yb)
            ok_rho = np.isfinite(rho)
            rho_sum[k] += np.sum(rho[ok_rho])
            n_rho[k] += int(np.sum(ok_rho))
        done += b
        if done == b or done % 5000 == 0 or done == n_boot:
            print(f"  stratified resamples {done:,} / {n_boot:,}", flush=True)
    stats = []
    for k in range(n_series):
        stats.append(
            {
                "r": float(r_sum[k] / n_valid[k]),
                "rho": float(rho_sum[k] / n_rho[k]),
                "intercept": float(a_sum[k] / n_valid[k]),
                "slope": float(b_sum[k] / n_valid[k]),
            }
        )
    return stats


def hexbin_weight_limits(x, y, weights):
    fig, ax = plt.subplots(figsize=(2, 2))
    collection = ax.hexbin(
        x,
        y,
        C=weights,
        reduce_C_function=np.mean,
        gridsize=HEX_GRIDSIZE,
        bins="log",
        cmap=CMAP,
        mincnt=1,
        linewidths=0.0,
        extent=AXIS_EXTENT,
    )
    vmin = float(collection.norm.vmin)
    vmax = float(collection.norm.vmax)
    plt.close(fig)
    return vmin, vmax


def similarity_tick(value, _pos):
    if abs(value) < 1e-8 or abs(value - 1.0) < 1e-8:
        return f"{value:.0f}"
    return f"{value:.1f}"


def apply_tick_fonts(ax) -> None:
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(FONT_FAMILY)
        label.set_fontsize(TICK_LABEL_SIZE)


def style_axis(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE, fontname=FONT_FAMILY, color="black")
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, fontname=FONT_FAMILY, color="black")
    ax.tick_params(
        axis="both",
        which="major",
        direction=TICK_DIRECTION,
        length=TICK_LENGTH_PT,
        width=TICK_WIDTH_PT,
        labelsize=TICK_LABEL_SIZE,
        color="black",
        labelcolor="black",
    )
    ax.minorticks_off()
    ax.grid(False)
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(SPINE_WIDTH_PT)
        spine.set_color("black")
    apply_tick_fonts(ax)


def apply_panel_layout(fig) -> None:
    fig.subplots_adjust(
        left=MARGIN_LEFT_IN / PANEL_WIDTH_IN,
        right=1.0 - MARGIN_RIGHT_IN / PANEL_WIDTH_IN,
        bottom=MARGIN_BOTTOM_IN / PANEL_HEIGHT_IN,
        top=1.0 - MARGIN_TOP_IN / PANEL_HEIGHT_IN,
    )


def draw_similarity_panel(spec, columns, pair_weight, bootstrap, vmin, vmax):
    fig, ax = plt.subplots(figsize=(PANEL_WIDTH_IN, PANEL_HEIGHT_IN))
    ax.hexbin(
        columns[spec["x"]],
        columns[spec["y"]],
        C=pair_weight,
        reduce_C_function=np.mean,
        gridsize=HEX_GRIDSIZE,
        bins="log",
        cmap=CMAP,
        mincnt=1,
        linewidths=0.0,
        edgecolors="none",
        extent=AXIS_EXTENT,
        vmin=vmin,
        vmax=vmax,
    )
    stat = bootstrap[spec["name"]]
    x_line = np.asarray(AXIS_LIM, dtype=float)
    ax.plot(
        x_line,
        stat["intercept"] + stat["slope"] * x_line,
        color=FIT_COLOR,
        linestyle="-",
        linewidth=FIT_LINE_WIDTH_PT,
        solid_capstyle="butt",
        zorder=3,
    )
    style_axis(ax, spec["xlabel"], spec["ylabel"])
    ax.set_xlim(*AXIS_LIM)
    ax.set_ylim(*AXIS_LIM)
    ax.set_xticks(list(SIMILARITY_TICKS))
    ax.set_yticks(list(SIMILARITY_TICKS))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(similarity_tick))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(similarity_tick))
    apply_tick_fonts(ax)
    apply_panel_layout(fig)
    return fig


def colorbar_ticks(vmin: float, vmax: float) -> list[float]:
    """Ticks inside the shared weight scale.

    A scale that covers more than one decade uses powers of ten. A narrower
    scale uses the endpoints and their geometric midpoint, which is what this
    sample needs: weights are 1, 1/2, 1/3, or 1/4.
    """
    lo = int(np.floor(np.log10(vmin)))
    hi = int(np.ceil(np.log10(vmax)))
    if hi - lo > 1:
        ticks = [10.0 ** exponent for exponent in range(lo, hi + 1)]
        ticks = [tick for tick in ticks if vmin <= tick <= vmax * 1.001]
        if len(ticks) >= 2:
            return ticks
    return [float(vmin), float(np.sqrt(vmin * vmax)), float(vmax)]


def format_weight_tick(value, _pos) -> str:
    """Plain decimals above 0.01. Smaller weights use a power of ten."""
    if value >= 0.999:
        return "1"
    if value >= 0.01:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10**exponent
    if abs(mantissa - 1.0) < 0.01:
        return rf"$10^{{{exponent}}}$"
    return rf"${mantissa:.1f}\times10^{{{exponent}}}$"


def draw_shared_colorbar(vmin: float, vmax: float):
    fig = plt.figure(figsize=(COLORBAR_WIDTH_IN, COLORBAR_HEIGHT_IN))
    cax = fig.add_axes(
        (
            MARGIN_LEFT_IN / COLORBAR_WIDTH_IN,
            COLORBAR_PAD_BOTTOM_IN / COLORBAR_HEIGHT_IN,
            1.0 - (MARGIN_LEFT_IN + MARGIN_RIGHT_IN) / COLORBAR_WIDTH_IN,
            COLORBAR_BAR_IN / COLORBAR_HEIGHT_IN,
        )
    )
    mappable = ScalarMappable(norm=LogNorm(vmin=vmin, vmax=vmax), cmap=CMAP)
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.n_rasterize = 10**9
    cbar._draw_all()
    cbar.locator = mticker.FixedLocator(colorbar_ticks(vmin, vmax))
    cbar.formatter = mticker.FuncFormatter(format_weight_tick)
    cbar.update_ticks()
    cbar.minorticks_off()
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
    cbar.set_label(
        COLORBAR_TITLE,
        fontsize=COLORBAR_LABEL_SIZE,
        fontname=FONT_FAMILY,
        color="black",
        labelpad=4,
    )
    cbar.outline.set_linewidth(SPINE_WIDTH_PT)
    cbar.outline.set_edgecolor("black")
    cbar.ax.tick_params(
        axis="x",
        which="major",
        labelsize=TICK_LABEL_SIZE,
        length=TICK_LENGTH_PT,
        width=TICK_WIDTH_PT,
        direction=TICK_DIRECTION,
        color="black",
        labelcolor="black",
    )
    cbar.ax.minorticks_off()
    for label in cbar.ax.get_xticklabels():
        label.set_fontname(FONT_FAMILY)
        label.set_fontsize(TICK_LABEL_SIZE)
    cbar.ax.xaxis.label.set_fontname(FONT_FAMILY)
    cbar.ax.xaxis.label.set_fontsize(COLORBAR_LABEL_SIZE)
    cbar.ax.xaxis.label.set_color("black")
    return fig


def draw_cosine_bins(cosine: np.ndarray):
    """Counts per modified-cosine bin, to show that the sample covers [0, 1]."""
    fig, ax = plt.subplots(figsize=(PANEL_WIDTH_IN, PANEL_HEIGHT_IN))
    edges = np.linspace(0.0, 1.0, 11)
    counts, bin_edges = np.histogram(cosine, bins=edges)
    width = np.diff(bin_edges)
    centers = bin_edges[:-1] + width / 2
    ax.bar(centers, counts, width=width * 0.92, align="center", color=(0.20, 0.38, 0.58), linewidth=0)
    style_axis(ax, "Modified cosine similarity", "Number of spectrum pairs")
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks(list(SIMILARITY_TICKS))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(similarity_tick))
    ax.set_ylim(0, max(counts) * 1.08)
    apply_tick_fonts(ax)
    apply_panel_layout(fig)
    return fig


def save_figure(fig, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, format="pdf", dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"Saved {path}", flush=True)
    return path


def main() -> None:
    configure_style()
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(METRICS_PATH)
    with METRICS_PATH.open("rb") as handle:
        metrics = pickle.load(handle)
    columns = {
        "cosine": np.asarray(metrics["cosine"], dtype=np.float64),
        "tanimoto": np.asarray(metrics["tanimoto"], dtype=np.float64),
        "rss": np.asarray(metrics["rss"], dtype=np.float64),
    }
    inchi_pairs = np.asarray(metrics["inchi_pairs"], dtype="U14")
    weights = pair_weights(inchi_pairs)
    print(f"Spectrum pairs: {len(columns['rss']):,}")
    print(f"Molecule pairs: {len(np.unique(inchi_pairs, axis=0)):,}")
    print(
        f"Stratification weight  min={weights.min():.4f}  "
        f"max={weights.max():.4f}  mean={weights.mean():.4f}"
    )
    limits = [hexbin_weight_limits(columns[spec["x"]], columns[spec["y"]], weights) for spec in PANEL_SPECS]
    vmin = min(item[0] for item in limits)
    vmax = max(item[1] for item in limits)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise RuntimeError(f"Invalid shared weight scale: {vmin} to {vmax}")
    print(f"Shared weight scale  {vmin:.3e} to {vmax:.3e}")

    groups = molecule_pair_groups(inchi_pairs)
    print(f"Computing stratified bootstrap (n={N_BOOT:,}, seed={BOOT_SEED}, groups={len(groups):,})")
    series = [(columns[spec["x"]], columns[spec["y"]]) for spec in PANEL_SPECS]
    stats = stratified_pearson_and_line(series, groups, n_boot=N_BOOT, seed=BOOT_SEED)
    bootstrap = {spec["name"]: stat for spec, stat in zip(PANEL_SPECS, stats)}
    for spec in PANEL_SPECS:
        stat = bootstrap[spec["name"]]
        print(
            f"Panel {spec['letter']}  Pearson r = {stat['r']:.4f}    "
            f"Spearman rho = {stat['rho']:.4f}    "
            f"({spec['xlabel']} vs {spec['ylabel']})"
        )
        print(f"Guide line: y = {stat['intercept']:.4f} + {stat['slope']:.4f} x")
        save_figure(
            draw_similarity_panel(spec, columns, weights, bootstrap, vmin, vmax),
            spec["file"],
        )
    save_figure(draw_shared_colorbar(vmin, vmax), "spectra_first_stratification_colorbar.pdf")
    save_figure(draw_cosine_bins(columns["cosine"]), "spectra_first_modified_cosine_bins.pdf")
    print(f"Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
