"""The report figures.

Each figure is built to stand on its own, because in practice figures get
pulled out of reports and pasted into slides and emails without their caption.
So every one carries:

  - a title that states the FINDING, not the topic
  - a subtitle saying how to read it
  - annotations on the points that matter
  - a provenance footer (metric, seeds, dataset)

Colour is a validated three-slot categorical palette, one hue per model, fixed
in that order and never cycled. Both lower-contrast hues are always paired with
a direct text label, so identity never rests on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import spearman

# Validated categorical palette, slots 1-3, light surface.
MODEL_COLOR = {"ridge": "#257de0", "gbt": "#f47230", "cnn": "#00b894"}
MODEL_ORDER = ["ridge", "gbt", "cnn"]

INK = "#191919"
MUTED = "#6a7179"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
ACCENT = "#b4332a"

METRIC = "spearman_per_gene"
FRACTIONS = [0.1, 0.25, 0.5, 1.0]


# --------------------------------------------------------------------------
# shared chrome
# --------------------------------------------------------------------------

def _frame(ax, ygrid: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    if ygrid:
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _titles(fig, title: str, subtitle: str, footer: str) -> None:
    fig.text(0.012, 0.975, title, color=INK, fontsize=14.5,
             fontweight="bold", va="top", ha="left")
    fig.text(0.012, 0.912, subtitle, color=MUTED, fontsize=10,
             va="top", ha="left")
    fig.text(0.012, 0.018, footer, color=MUTED, fontsize=8, va="bottom", ha="left")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# figure 1 -- the correction
# --------------------------------------------------------------------------

def figure_correction(drops: pd.DataFrame, offset: float, path: Path) -> Path:
    """Calibrated drop per model, with the uncorrected value shown behind it."""
    fig, ax = plt.subplots(figsize=(9.0, 5.0), facecolor=SURFACE)
    rows = drops.set_index("model")
    ys = np.arange(len(MODEL_ORDER))[::-1]

    for y, model in zip(ys, MODEL_ORDER):
        if model not in rows.index:
            continue
        r = rows.loc[model]
        raw, cal, sd = r["raw_drop"], r["calibrated_drop"], r["calibrated_drop_sd"]
        colour = MODEL_COLOR[model]

        ax.barh(y, cal, height=0.44, color=colour, zorder=3)
        # The journey from the uncorrected value to the calibrated one, drawn
        # inside the bar so the correction is visible rather than implied.
        ax.annotate("", xy=(cal - 0.002, y), xytext=(raw, y),
                    arrowprops=dict(arrowstyle="-|>", color=SURFACE,
                                    linewidth=1.8, shrinkA=6, shrinkB=0), zorder=4)
        ax.errorbar(cal, y, xerr=sd, fmt="none", ecolor=INK,
                    elinewidth=1.3, capsize=5, zorder=5)
        ax.plot([raw], [y], marker="o", markersize=9, markerfacecolor=SURFACE,
                markeredgecolor=MUTED, markeredgewidth=1.6, zorder=6)

        ax.text(-0.005, y, model, ha="right", va="center", color=colour,
                fontsize=12, fontweight="bold")
        ax.text(cal + sd + 0.008, y,
                f"{cal:+.3f} ±{sd:.3f}   {int(r['seeds_dropping'])}/{int(r['n_seeds'])} seeds",
                ha="left", va="center", color=INK, fontsize=10)

    top = ys[0]
    top_raw = float(rows.loc[MODEL_ORDER[0], "raw_drop"])
    top_cal = float(rows.loc[MODEL_ORDER[0], "calibrated_drop"])
    ax.annotate("what the uncorrected metric said",
                xy=(top_raw, top + 0.24), xytext=(0.030, top + 0.66),
                color=MUTED, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.annotate(f"+{offset:.3f} metric correction",
                xy=((top_raw + top_cal) / 2, top - 0.40),
                color=ACCENT, fontsize=9.5, fontweight="bold", ha="center")

    _frame(ax, ygrid=False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=GRID, linewidth=1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(ys[-1] - 0.95, ys[0] + 0.95)
    ax.set_xlim(-0.030, 0.225)
    ax.set_xlabel("Spearman ρ lost when whole genes are held out")

    _titles(
        fig,
        "Honest evaluation costs every model about 0.05 — the raw numbers hid it",
        "Hollow markers are what the uncorrected metric reported; bars are the same\n"
        "drop after removing a measurement artifact of +%.3f. Bars right of zero mean\n"
        "the model was flattered by the random split." % offset,
        "Per-gene Spearman, full training data, 5 seeds. Error bars ±1 SD across seeds. "
        "Deduplicated Doench/Azimuth data, 4379 guides, 17 genes.",
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.75, bottom=0.14)
    return _save(fig, path)


# --------------------------------------------------------------------------
# figure 2 -- why the correction was needed
# --------------------------------------------------------------------------

def measure_artifact(df: pd.DataFrame, fractions=(1.0, 0.5, 0.2, 0.1),
                     repeats: int = 40, seed: int = 0) -> pd.DataFrame:
    """Score a FROZEN predictor while varying only rows-per-gene.

    Nothing is trained, so any movement is the metric, not performance.
    """
    rng = np.random.default_rng(seed)
    activity = df["activity"].to_numpy(dtype=np.float64)
    frozen = df["azimuth_prediction"].to_numpy(dtype=np.float64)
    genes = df["gene"].to_numpy()
    unique = np.unique(genes)

    out = []
    for fraction in fractions:
        means, sizes = [], []
        for _ in range(repeats):
            scores = []
            for gene in unique:
                idx = np.flatnonzero(genes == gene)
                k = min(len(idx), max(10, int(len(idx) * fraction)))
                pick = rng.choice(idx, size=k, replace=False)
                value = spearman(activity[pick], frozen[pick])
                if not np.isnan(value):
                    scores.append(value)
                sizes.append(k)
            means.append(np.mean(scores))
        out.append(
            {"fraction": fraction, "rows_per_gene": float(np.mean(sizes)),
             "rho": float(np.mean(means)), "sd": float(np.std(means, ddof=1))}
        )
    return pd.DataFrame(out).sort_values("rows_per_gene")


def figure_artifact(artifact: pd.DataFrame, random_rows: float, gene_rows: float,
                    path: Path) -> Path:
    """The metric's own response to sample size, measured with a frozen predictor."""
    fig, ax = plt.subplots(figsize=(9.0, 5.0), facecolor=SURFACE)

    xs = artifact["rows_per_gene"].to_numpy()
    ys = artifact["rho"].to_numpy()
    ax.plot(xs, ys, color=ACCENT, linewidth=2.2, marker="o", markersize=9,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=4,
            label="frozen predictor (nothing is learned)")
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 11), ha="center", color=INK, fontsize=9)

    floor = ys.min() - 0.030
    for rows, name, colour, align in (
        (random_rows, "random split", MODEL_COLOR["ridge"], "right"),
        (gene_rows, "gene split", MODEL_COLOR["gbt"], "right"),
    ):
        ax.axvline(rows, color=colour, linewidth=1.4, linestyle=(0, (4, 3)), zorder=2)
        nudge = 0.94 if align == "right" else 1.06
        ax.annotate(f"{name}\nsees ~{rows:.0f} rows/gene",
                    xy=(rows * nudge, floor + 0.004), color=colour, fontsize=9.5,
                    fontweight="bold", va="bottom", ha=align)

    _frame(ax)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("rows per gene available to the metric (log scale)")
    ax.set_ylabel("mean per-gene Spearman ρ")
    ax.set_ylim(floor, ys.max() + 0.022)
    ax.set_xlim(20, 340)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9, loc="upper left")

    _titles(
        fig,
        "The metric moves with sample size, so the two splits were never comparable",
        "Identical, frozen predictions at every point — nothing is trained, so each step\n"
        "is measurement alone. The random split hands each gene a fifth as many rows,\n"
        "and is scored lower for it. That gap is the correction applied in Figure 1.",
        "Azimuth's stored predictions on the deduplicated dataset. 40 resamples per point; "
        "genes below 10 rows are skipped, as everywhere else in the benchmark.",
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.73, bottom=0.14)
    return _save(fig, path)


# --------------------------------------------------------------------------
# figure 3 -- learning curves
# --------------------------------------------------------------------------

def figure_learning_curves(summary: pd.DataFrame, path: Path) -> Path:
    """Score against training-set size, one panel per split."""
    splits = [("random", "Random split (the ordinary way)"),
              ("gene", "Unseen genes (honest)")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), facecolor=SURFACE, sharey=True)

    for ax, (split, label) in zip(axes, splits):
        panel = summary[summary.split == split]
        for model in MODEL_ORDER:
            rows = panel[panel.model == model].sort_values("fraction")
            if not len(rows):
                continue
            xs = rows["fraction"].to_numpy() * 100
            ys = rows["mean"].to_numpy()
            sd = rows["sd"].to_numpy()
            colour = MODEL_COLOR[model]
            ax.fill_between(xs, ys - sd, ys + sd, color=colour, alpha=0.13, linewidth=0)
            ax.plot(xs, ys, color=colour, linewidth=2.2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
            ax.annotate(f" {model}", (xs[-1], ys[-1]), color=colour,
                        fontsize=10.5, fontweight="bold", va="center")

        _frame(ax)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlim(8.3, 150)
        ax.set_xlabel("training labels used (%)")
        ax.set_title(label, color=INK, fontsize=11, fontweight="bold", loc="left", pad=8)

    axes[0].set_ylabel("Spearman ρ within gene")

    # Mark the crossover on the honest panel.
    gene = summary[summary.split == "gene"]
    r = gene[gene.model == "ridge"].sort_values("fraction")["mean"].to_numpy()
    g = gene[gene.model == "gbt"].sort_values("fraction")["mean"].to_numpy()
    if len(r) == len(g) == 4:
        # No arrows: they would have to cross the data to reach their targets.
        # A line at the crossing plus a label either side says the same thing.
        ax = axes[1]
        ax.axvline(50, color=MUTED, linewidth=1.1, linestyle=(0, (3, 3)), zorder=1)
        # x in data units, y pinned to the top of the axes so the labels can
        # never collide with the series labels at the right-hand end.
        anchor = matplotlib.transforms.blended_transform_factory(
            ax.transData, ax.transAxes
        )
        ax.text(45, 0.97, "ridge ahead\n5/5 seeds at 25%", transform=anchor,
                color=MODEL_COLOR["ridge"], fontsize=9.5, fontweight="bold",
                ha="right", va="top")
        ax.text(56, 0.97, "gbt ahead\n5/5 seeds at 100%", transform=anchor,
                color=MODEL_COLOR["gbt"], fontsize=9.5, fontweight="bold",
                ha="left", va="top")
        # One y range for both panels, wide enough for every band in either.
        lo = float((summary["mean"] - summary["sd"]).min())
        hi = float((summary["mean"] + summary["sd"]).max())
        pad = (hi - lo) * 0.05
        for axis in axes:
            axis.set_ylim(lo - pad, hi + pad * 2.6)

    _titles(
        fig,
        "Which model wins depends on how many labels you have, not on the split",
        "The lines cross: ridge is ahead below roughly half the labels, GBT above it.\n"
        "Both panels keep the same ranking, so the split does not decide the winner —\n"
        "but the random split sits higher throughout, flattering every model.",
        "Per-gene Spearman, 5 seeds, shaded bands ±1 SD. Test folds are never subsampled, "
        "so each point is scored against the same held-out data.",
    )
    fig.subplots_adjust(left=0.072, right=0.975, top=0.72, bottom=0.13, wspace=0.08)
    return _save(fig, path)


# --------------------------------------------------------------------------
# figure 4 -- trust cards
# --------------------------------------------------------------------------

def build_trust_cards(summary: pd.DataFrame, drops: pd.DataFrame) -> pd.DataFrame:
    """One row per model: what a researcher needs in order to rely on it."""
    drop_rows = drops.set_index("model")
    cards = []
    for model in MODEL_ORDER:
        gene = summary[(summary.model == model) & (summary.split == "gene")]
        full = gene[np.isclose(gene.fraction, 1.0)]
        small = gene[np.isclose(gene.fraction, 0.1)]
        half = gene[np.isclose(gene.fraction, 0.5)]
        if not len(full) or model not in drop_rows.index:
            continue
        ceiling = float(full["mean"].iloc[0])
        cards.append(
            {
                "model": model,
                "honest": ceiling,
                "honest_sd": float(full["sd"].iloc[0]),
                "inflation": float(drop_rows.loc[model, "calibrated_drop"]),
                "at_half": float(half["mean"].iloc[0]) / ceiling if len(half) else np.nan,
                "at_tenth": float(small["mean"].iloc[0]) / ceiling if len(small) else np.nan,
            }
        )
    return pd.DataFrame(cards)


def figure_trust_cards(cards: pd.DataFrame, advice: dict[str, str], path: Path) -> Path:
    fig, axes = plt.subplots(1, len(cards), figsize=(4.0 * len(cards), 5.0),
                             facecolor=SURFACE)
    axes = np.atleast_1d(axes)

    for ax, (_, row) in zip(axes, cards.iterrows()):
        colour = MODEL_COLOR.get(row["model"], INK)
        ax.set_axis_off()
        ax.add_patch(plt.Rectangle((0.03, 0.03), 0.94, 0.94, transform=ax.transAxes,
                                   facecolor="#fbfbf8", edgecolor=GRID, linewidth=1.2))
        ax.add_patch(plt.Rectangle((0.03, 0.845), 0.94, 0.125, transform=ax.transAxes,
                                   facecolor=colour, edgecolor="none"))
        ax.text(0.075, 0.906, row["model"].upper(), transform=ax.transAxes,
                color=SURFACE, fontsize=13.5, fontweight="bold", va="center")

        ax.text(0.075, 0.755, "Trust this score", transform=ax.transAxes,
                color=MUTED, fontsize=8.5, va="center")
        ax.text(0.075, 0.685, f"{row['honest']:.3f}", transform=ax.transAxes,
                color=INK, fontsize=27, fontweight="bold", va="center")
        ax.text(0.40, 0.675, f"±{row['honest_sd']:.3f}", transform=ax.transAxes,
                color=MUTED, fontsize=10, va="center")
        ax.text(0.075, 0.620, "on genes it has never seen", transform=ax.transAxes,
                color=MUTED, fontsize=8.5, va="center")

        lines = [
            ("Random splits overstate it by", f"{row['inflation']:+.3f}"),
            ("Keeps, at half the labels", f"{row['at_half']:.0%}"),
            ("Keeps, at a tenth", f"{row['at_tenth']:.0%}"),
        ]
        for i, (label, value) in enumerate(lines):
            y = 0.515 - i * 0.082
            ax.text(0.075, y, label, transform=ax.transAxes,
                    color=MUTED, fontsize=8.8, va="center")
            ax.text(0.925, y, value, transform=ax.transAxes, color=INK,
                    fontsize=11, fontweight="bold", va="center", ha="right")

        ax.plot([0.075, 0.925], [0.235, 0.235], transform=ax.transAxes,
                color=GRID, linewidth=1)
        ax.text(0.075, 0.185, "USE IT WHEN", transform=ax.transAxes,
                color=colour, fontsize=8, fontweight="bold", va="center")
        ax.text(0.075, 0.105, advice.get(row["model"], ""), transform=ax.transAxes,
                color=INK, fontsize=9.3, va="center", wrap=True)

    _titles(
        fig,
        "Trust cards: how far to rely on each model, and when",
        "The headline number is the honest one — measured on genes the model never saw.\n"
        "The second line is how much a random split would have overstated it.",
        "Per-gene Spearman, gene split, full training data, 5 seeds. "
        "Inflation figures are calibrated against a frozen predictor (see Figure 2).",
    )
    fig.subplots_adjust(left=0.012, right=0.988, top=0.78, bottom=0.05, wspace=0.08)
    return _save(fig, path)
