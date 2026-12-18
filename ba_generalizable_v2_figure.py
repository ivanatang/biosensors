#!/usr/bin/env python3
"""Two bar figures for the ligand-agnostic feature swap.

Writes:
  ba_task_perf_generalizable_bars.png   the new feature set on its own, in the
                                        style of ba_task_perf_277_bars.png
  ba_generalizable_v2_compare.png       old against new, in the style of
                                        ba_generalizable_perf_280.png

Unlike the exclusion comparison, this one IS paired: both feature sets see the
same arms, the same sequence clusters and the same fold layout at every seed,
and only the three swapped families differ. A per-seed delta is therefore a
real quantity, so each compare panel prints the mean delta, how many of the 20
seeds the new set won, and a Wilcoxon signed rank p-value over the pairs.

Error bars are 1 SD across the 20 fold-shuffle seeds, not a confidence
interval: they say how much a number moves when the folds are redrawn, which
for the threshold metrics is several times larger than for ROC AUC.

Usage:
    python ba_generalizable_v2_figure.py
"""
import argparse
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TASK_STEM = {"lcam": "LCA only", "lca3s": "LCA-3-S only", "pooled": "Pooled"}
TASK_COLOR = {"lcam": "#648FFF", "lca3s": "#FFB000", "pooled": "#DC267F"}
TASK_ORDER = ["lcam", "lca3s", "pooled"]
BAR_METRICS = [("accuracy", "Accuracy"),
               ("balanced_accuracy", "Balanced\naccuracy"),
               ("precision", "Precision"), ("recall", "Recall"),
               ("f1", "F1"), ("auc_oof", "ROC AUC")]
COMPACT = {"accuracy": "Accuracy", "balanced_accuracy": "Bal. acc.",
           "precision": "Precision", "recall": "Recall", "f1": "F1",
           "auc_oof": "ROC AUC"}
C_BASE = "#9E9E9E"
SWAP = ("core_tail_delta to pharm_end_delta (36), "
        "role_bridge to pocket_frame (4), "
        "salt_bridge to polar_anchor (3)")
ANCHOR_NOTE = {
    "protein": ("The ligand's two ends are ordered by depth in the pocket, not "
                "by anionic content. The pocket is the same for every ligand, "
                "so that ordering carries over to CDCA, PZQ and TETRAC; "
                "ordering by chemistry does not, because end A is the C24 "
                "carboxylate for LCA and the 3-sulfate for LCA-3-S, and for PZQ "
                "the two ends are chemically indistinguishable. Caveat: on a "
                "direct cross-ligand test (train one bile acid, predict the "
                "other) the bile-acid-specific set still transfers better, 0.770 "
                "against 0.694 mean AUC, so these within-cohort gains are not "
                "evidence of better transfer."),
    "chemistry": ("The ligand's two ends are ordered by anionic content, which "
                  "means opposite things for the two ligands pooled together."),
}


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--summary",
                   default="analysis/ML/gen_v2/ba_gen_v2_protein_summary.csv")
    p.add_argument("--outdir", default="analysis/ML")
    p.add_argument("--anchor_note", default="protein",
                   choices=["protein", "chemistry"],
                   help="Which end ordering the summary describes, for the caption.")
    p.add_argument("--n_seeds", type=int, default=20)
    return p.parse_args()


def value_labels(ax, xs, vals, errs, fontsize: float):
    """Prints each bar's value above its error bar.

    Args:
        ax: Axes to draw on.
        xs: Bar centres.
        vals: Bar heights.
        errs: Error-bar half-lengths.
        fontsize: Label size.
    """
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom",
                fontsize=fontsize)


def wrap(text: str, width: int) -> str:
    """Wraps caption text to a fixed column count.

    Keeping the wrap programmatic stops a later edit to the wording from
    pushing a line off the canvas, which is how the EC50 figure's caption came
    to be clipped at both the bottom and the right edge.

    Args:
        text: Caption paragraph.
        width: Characters per line.

    Returns:
        The wrapped text.
    """
    return "\n".join(textwrap.wrap(text, width)) if text else ""


def fig_single(summ: pd.DataFrame, out: str, n_seeds: int, a):
    """Draws the new feature set's performance on its own.

    Args:
        summ: Paired summary table indexed by task.
        out: Output PNG path.
        n_seeds: Seeds averaged, for the axis label.
        a: Parsed arguments, for the end-ordering note.
    """
    fig, ax = plt.subplots(figsize=(13, 6.8), constrained_layout=True)
    n = len(TASK_ORDER)
    width = 0.8 / n
    base = np.arange(len(BAR_METRICS))
    for i, t in enumerate(TASK_ORDER):
        xs = base + (i - (n - 1) / 2) * width
        vals = [summ.loc[t, f"{k}_generalizable"] for k, _ in BAR_METRICS]
        errs = [summ.loc[t, f"{k}_generalizable_std"] for k, _ in BAR_METRICS]
        ax.bar(xs, vals, width, yerr=errs, capsize=2.5, color=TASK_COLOR[t],
               edgecolor="white", linewidth=0.5,
               label=f"{TASK_STEM[t]} ({int(summ.loc[t, 'n_arms'])} arms, "
                     f"{int(summ.loc[t, 'n_binders'])} binders)",
               error_kw=dict(lw=1, ecolor="black"))
        value_labels(ax, xs, vals, errs, 6.5)
    ax.set_xticks(base)
    ax.set_xticklabels([lab for _, lab in BAR_METRICS], fontsize=9)
    ax.set_ylabel(f"Score (mean of {n_seeds} seeds, bars = 1 SD)", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, loc="upper left", ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.4, axis="y")
    nf = int(summ.loc["pooled", "n_features_generalizable"])
    ax.set_title("Ligand-agnostic feature set: classification performance by task\n"
                 f"{nf} features pooled, {nf - 1} per single ligand; "
                 f"7-fold grouped CV at 0.875 sequence identity",
                 fontsize=12, fontweight="bold")
    cap = wrap(
        "Feature set with the three bile-acid-specific families replaced: " + SWAP
        + ". The column count is unchanged, so this is the same size of model as "
        "the one it replaces. Bars are the mean over " + str(n_seeds) + " fold-shuffle "
        "seeds and error bars 1 SD across them, which is how much a number moves "
        "when the folds are redrawn, not a confidence interval. The 95-sequence "
        "cohort is absent: it has no extraction for these families, so it could "
        "only be run with the old ones. " + ANCHOR_NOTE[a.anchor_note], 170)
    fig.text(0.012, -0.01, cap, va="top", ha="left", fontsize=8.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def fig_compare(summ: pd.DataFrame, out: str, n_seeds: int, a):
    """Draws old against new, one panel per task.

    Args:
        summ: Paired summary table indexed by task.
        out: Output PNG path.
        n_seeds: Seeds averaged.
        a: Parsed arguments, for the end-ordering note.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.2))
    base = np.arange(len(BAR_METRICS))
    w = 0.38
    for ax, t in zip(axes, TASK_ORDER):
        for off, suffix, colour, hatch, tag in [
                (-w / 2, "baseline", C_BASE, None, "bile-acid-specific"),
                (w / 2, "generalizable", TASK_COLOR[t], "////", "ligand-agnostic")]:
            vals = [summ.loc[t, f"{k}_{suffix}"] for k, _ in BAR_METRICS]
            errs = [summ.loc[t, f"{k}_{suffix}_std"] for k, _ in BAR_METRICS]
            ax.bar(base + off, vals, w, yerr=errs, capsize=2.5, color=colour,
                   hatch=hatch, edgecolor="white", linewidth=0.5,
                   error_kw=dict(lw=1, ecolor="black"), label=tag)
            value_labels(ax, base + off, vals, errs, 6.0)
        # The paired delta is the point of the panel, with the seed-win count
        # and the signed rank p so a small bar difference is not over-read.
        for i, (k, _) in enumerate(BAR_METRICS):
            d = summ.loc[t, f"{k}_delta"]
            wins = int(summ.loc[t, f"{k}_wins"])
            p = summ.loc[t, f"{k}_p"]
            ax.text(base[i], -0.065, f"{d:+.3f}", ha="center", va="top",
                    fontsize=7.5, color=("#1A7F37" if d > 0 else
                                         "#C01030" if d < 0 else "#555555"))
            ax.text(base[i], -0.125, f"{wins}/{n_seeds}\np={p:.2f}", ha="center",
                    va="top", fontsize=6, color="#555555")
        ax.set_xticks(base)
        # Compact labels: three rows sit under each metric here, so a two-line
        # tick label collides with them and the spelled-out "Balanced accuracy"
        # overruns its neighbours.
        ax.set_xticklabels([COMPACT[k] for k, _ in BAR_METRICS], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.grid(True, alpha=0.4, axis="y")
        ax.set_title(f"{TASK_STEM[t]}  ({int(summ.loc[t, 'n_arms'])} arms, "
                     f"{int(summ.loc[t, 'n_binders'])} binders, "
                     f"{int(summ.loc[t, 'n_clusters'])} clusters)",
                     fontsize=11, fontweight="bold")
    axes[0].set_ylabel(f"Score (mean of {n_seeds} seeds, bars = 1 SD)", fontsize=10)
    axes[0].legend(fontsize=8.5, loc="upper center", ncol=2, framealpha=0.9)
    fig.suptitle("Does replacing the bile-acid-specific features cost performance "
                 "on the bile acids?", fontsize=13, fontweight="bold")
    cap = wrap(
        "Grey is the shipped feature set, hatched is the same model with three "
        "families swapped for ligand-agnostic replacements: " + SWAP + ". Column "
        "counts are identical, so neither model is larger. Numbers under each "
        "metric are the mean paired difference (new minus old), how many of the "
        + str(n_seeds) + " seeds the new set won, and a Wilcoxon signed rank p over the "
        "pairs. The pairing is real here, unlike the exclusion comparison: both "
        "sets see the same arms, clusters and fold layout at every seed and "
        "differ only in the three families. Seven metrics across three tasks are "
        "shown and the p-values are not corrected for that, so read the overall "
        "pattern rather than the single most striking cell. "
        + ANCHOR_NOTE[a.anchor_note], 225)
    fig.subplots_adjust(bottom=0.30, top=0.88)
    fig.text(0.012, 0.145, cap, va="top", ha="left", fontsize=8.5)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    """Builds both figures from the paired summary."""
    a = parse_args()
    summ = pd.read_csv(a.summary).set_index("task")
    os.makedirs(a.outdir, exist_ok=True)
    fig_single(summ, os.path.join(a.outdir, "ba_task_perf_generalizable_bars.png"),
               a.n_seeds, a)
    fig_compare(summ, os.path.join(a.outdir, "ba_generalizable_v2_compare.png"),
                a.n_seeds, a)


if __name__ == "__main__":
    main()
