#!/usr/bin/env python3
"""Plots the ten features with the highest MDI importance in the pooled model.

MDI is the forest's built-in mean decrease in impurity: for each feature, the
total impurity reduction its splits produced, averaged over the trees and
normalised so the feature importances sum to one within a fitted forest.

Averaged over every fold of every seed, counting a fold where the selector
dropped a feature as a zero rather than skipping it. Skipping would score a
feature on only the folds that liked it, inflating anything selected
inconsistently; sel_frac in the CSV records how often each feature survived
selection so that choice stays visible.

Read MDI as "what the forest built with", not "what prediction depends on": it
is computed on training data, and it spreads a fixed total across every column
the trees split on, so a column with no out-of-fold value still scores above
zero. ba_top_features_figure.py measures held-out permutation importance on the
same model, and ba_mdi_vs_permutation_280.csv compares the two per feature.

Usage:
    python ba_mdi_top10_figure.py
    python ba_mdi_top10_figure.py --mode lca3s --n_show 15
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ba_retrain_eval import prepare_mode
from ba_top_features_figure import FAMILY_COLOR, family_of, fit_folds, short_label
from ml_utils import N_SPLITS
from seq_utils import sequence_similarity_groups

MODE_LABEL = {"pooled": "Pooled, 280 arms", "lcam": "LCA only, 145 arms",
              "lca3s": "LCA-3-S only, 135 arms"}


def mdi_table(X, y, groups, fgc, feat_cols, seeds):
    """Collects per-feature MDI across every fold of every seed.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster ids, kept whole across folds.
        fgc: Feature-group mapping passed to make_pipeline.
        feat_cols: Ordered feature column names.
        seeds: Split seeds to average over.

    Returns:
        DataFrame with one row per feature: mean MDI, SD across fits, and the
        fraction of fits where the selector kept the feature.
    """
    n_fits = len(seeds) * N_SPLITS
    per_fit = np.zeros((n_fits, len(feat_cols)), dtype=float)
    kept_count = np.zeros(len(feat_cols), dtype=float)
    row = 0
    for seed in seeds:
        for pipe, _ in fit_folds(X, y, groups, fgc, feat_cols, seed):
            kept = pipe.named_steps["select"].selected_indices_
            imp = pipe.named_steps["rf"].feature_importances_
            per_fit[row, kept] = imp
            kept_count[kept] += 1
            row += 1
    return pd.DataFrame({
        "feature": feat_cols,
        "mdi": per_fit.mean(axis=0),
        "sd": per_fit.std(axis=0),
        "sel_frac": kept_count / n_fits,
    }).sort_values("mdi", ascending=False).reset_index(drop=True)


def parse_args():
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--mode", default="pooled", choices=["pooled", "lcam", "lca3s"])
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--n_show", type=int, default=10)
    p.add_argument("--out", default="analysis/ML/ba_mdi_top10_280.png")
    p.add_argument("--csv", default="analysis/ML/ba_mdi_top10_280.csv")
    return p.parse_args()


def main():
    """Measures MDI and writes the single-panel figure and its table."""
    args = parse_args()
    ba, X, y, feat_cols, fgc = prepare_mode(
        args.ba_table, args.mode, label_col=args.label_col, with_role_bridge=True)
    groups = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(),
        identity_threshold=args.identity_threshold)
    seeds = list(range(args.n_seeds))
    t = mdi_table(X, y, groups, fgc, feat_cols, seeds)
    t.to_csv(args.csv, index=False)
    print(t.head(args.n_show).round(5).to_string(index=False))

    top = t.head(args.n_show).iloc[::-1]
    colors = [FAMILY_COLOR.get(family_of(f, fgc), "#999999") for f in top.feature]
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    yy = np.arange(len(top))
    ax.barh(yy, top["mdi"], xerr=top["sd"], height=0.72, color=colors,
            error_kw=dict(lw=1, ecolor="black"))
    span = float((top["mdi"] + top["sd"]).max())
    for i, (v, e) in enumerate(zip(top["mdi"], top["sd"])):
        ax.text(v + e + span * 0.015, i, f"{v:.3f}", va="center", ha="left",
                fontsize=9)
    ax.set_yticks(yy)
    ax.set_yticklabels([short_label(f) for f in top.feature], fontsize=10)
    ax.set_xlim(0, span * 1.16)
    ax.set_xlabel("Mean decrease in impurity (MDI), averaged over "
                  f"{len(seeds) * N_SPLITS} fold fits", fontsize=10)
    ax.grid(True, alpha=0.4, axis="x")
    fams = sorted({family_of(f, fgc) for f in top.feature})
    ax.legend(handles=[mpatches.Patch(color=FAMILY_COLOR.get(f, "#999999"), label=f)
                       for f in fams], fontsize=9, loc="lower right",
              title="feature family", title_fontsize=9.5)
    ax.set_title(
        f"Top {args.n_show} features by MDI importance, generalizable model "
        f"({MODE_LABEL[args.mode]})\n"
        f"{len(seeds)} split seeds x {N_SPLITS}-fold grouped CV at "
        f"{args.identity_threshold} identity. Error bars are 1 SD across fits.",
        fontsize=12)
    fig.savefig(args.out, dpi=300)
    print(f"\nwrote {args.out} and {args.csv}")


if __name__ == "__main__":
    main()
