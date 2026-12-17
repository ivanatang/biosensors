#!/usr/bin/env python3
"""Two bar figures around the 2026-12-17 exclusion of three nonspecific binders.

Writes:
  ba_task_perf_277_bars.png            the updated cohort on its own
  ba_task_perf_exclusion_compare.png   before against after, same metrics

The "before" numbers are not recomputed. They are read from the task-perf
summary as it was committed at 0156b81, the last build that predates the
exclusion, so the comparison reflects what was actually reported at the time
rather than a reconstruction of it. Recover that file with:

    git show 0156b81:analysis/ML/task_perf/ba_task_perf_summary.csv > before.csv

Both runs use the same 20 fold-shuffle seeds, the same 7-fold grouped CV at
0.875 identity and the same feature set, so a paired comparison per seed would
be tempting. It would also be wrong: the cohort differs between them, so a
seed's folds hold different arms and the two runs are not paired in any
meaningful sense. The comparison is therefore between two independent 20-seed
means, with the seed spread shown as error bars and no significance claimed.

Usage:
    python ba_exclusion_compare_figure.py --before before.csv
"""
import argparse
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TASK_STEM = {"lca95": "LCA, original 95 seqs", "lcam": "LCA only",
             "lca3s": "LCA-3-S only", "pooled": "Pooled"}
TASK_SHORT = {"lca95": "LCA\n95 seqs", "lcam": "LCA\nonly",
              "lca3s": "LCA-3-S\nonly", "pooled": "Pooled"}
TASK_COLOR = {"lca95": "#785EF0", "lcam": "#648FFF",
              "lca3s": "#FFB000", "pooled": "#DC267F"}
TASK_ORDER = ["lca95", "lcam", "lca3s", "pooled"]
BAR_METRICS = [("accuracy", "Accuracy"),
               ("balanced_accuracy", "Balanced\naccuracy"),
               ("precision", "Precision"), ("recall", "Recall"),
               ("f1", "F1"), ("auc_oof", "ROC AUC")]
C_BEFORE = "#9E9E9E"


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
                fontsize=fontsize, rotation=0)


def panel_single(ax, summ: pd.DataFrame, tasks):
    """Draws the updated cohort's metrics, one bar group per metric.

    Args:
        ax: Axes to draw on.
        summ: Per-task summary for the updated cohort.
        tasks: Task keys in plotting order.
    """
    n = len(tasks)
    width = 0.8 / n
    base = np.arange(len(BAR_METRICS))
    for i, t in enumerate(tasks):
        xs = base + (i - (n - 1) / 2) * width
        vals = [summ.loc[t, f"{k}_mean"] for k, _ in BAR_METRICS]
        errs = [summ.loc[t, f"{k}_std"] for k, _ in BAR_METRICS]
        ax.bar(xs, vals, width, yerr=errs, capsize=2.5, color=TASK_COLOR[t],
               edgecolor="white", linewidth=0.5,
               label=f"{TASK_STEM[t]} ({int(summ.loc[t, 'n_arms'])} arms, "
                     f"{int(summ.loc[t, 'n_binders'])} binders)",
               error_kw=dict(lw=1, ecolor="black"))
        value_labels(ax, xs, vals, errs, 6.5)
    ax.set_xticks(base)
    ax.set_xticklabels([lab for _, lab in BAR_METRICS], fontsize=9)
    ax.set_ylabel("Score (mean of 20 seeds, bars = 1 SD)", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.4, axis="y")


def panel_compare(ax, before: pd.DataFrame, after: pd.DataFrame, task: str):
    """Draws one task's metrics before and after the exclusion.

    Args:
        ax: Axes to draw on.
        before: Pre-exclusion summary.
        after: Post-exclusion summary.
        task: Task key.
    """
    base = np.arange(len(BAR_METRICS))
    w = 0.38
    for off, summ, colour, hatch, tag in [
            (-w / 2, before, C_BEFORE, None, "before"),
            (w / 2, after, TASK_COLOR[task], "////", "after")]:
        vals = [summ.loc[task, f"{k}_mean"] for k, _ in BAR_METRICS]
        errs = [summ.loc[task, f"{k}_std"] for k, _ in BAR_METRICS]
        ax.bar(base + off, vals, w, yerr=errs, capsize=2.5, color=colour,
               hatch=hatch, edgecolor="white", linewidth=0.5,
               error_kw=dict(lw=1, ecolor="black"), label=tag)
        value_labels(ax, base + off, vals, errs, 6.0)
    # The change is the point of the panel, so it is printed rather than left
    # to be eyeballed off two bar heights.
    for i, (k, _) in enumerate(BAR_METRICS):
        d = after.loc[task, f"{k}_mean"] - before.loc[task, f"{k}_mean"]
        ax.text(base[i], -0.075, f"{d:+.3f}", ha="center", va="top",
                fontsize=7, color=("#1A7F37" if d > 0 else
                                   "#C01030" if d < 0 else "#555555"))
    ax.set_xticks(base)
    ax.set_xticklabels([lab for _, lab in BAR_METRICS], fontsize=8)
    ax.set_ylim(-0.14, 1.1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"{TASK_STEM[task]}   "
                 f"{int(before.loc[task, 'n_arms'])} to "
                 f"{int(after.loc[task, 'n_arms'])} arms, "
                 f"{int(before.loc[task, 'n_binders'])} to "
                 f"{int(after.loc[task, 'n_binders'])} binders",
                 fontsize=10, loc="left")
    ax.grid(True, alpha=0.4, axis="y")


def main():
    """Builds both figures."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True,
                   help="pre-exclusion ba_task_perf_summary.csv")
    p.add_argument("--after",
                   default="analysis/ML/task_perf/ba_task_perf_summary.csv")
    p.add_argument("--out_single", default="analysis/ML/ba_task_perf_277_bars.png")
    p.add_argument("--out_compare",
                   default="analysis/ML/ba_task_perf_exclusion_compare.png")
    args = p.parse_args()

    before = pd.read_csv(args.before, index_col=0)
    after = pd.read_csv(args.after, index_col=0)
    tasks = [t for t in TASK_ORDER if t in after.index]

    fig = plt.figure(figsize=(13, 6.6))
    fig.set_layout_engine("constrained", rect=(0.005, 0.1, 0.99, 0.84))
    panel_single(fig.add_subplot(111), after, tasks)
    fig.suptitle(
        "Classification performance after excluding three nonspecific binders\n"
        "Grouped out-of-fold, 7-fold StratifiedGroupKFold holding "
        "0.875-identity sequence clusters whole, 20 fold-shuffle seeds.",
        fontsize=12.5)
    cap1 = (
        "Threshold metrics are at p = 0.5, which is not the best cut for any "
        "of these tasks; ROC AUC is threshold-free and is the number to "
        "compare across tasks. Precision and recall carry much wider "
        "seed-to-seed spread than AUC because the positive class is small, so "
        "read them with their error bars rather than alone. The 95-sequence "
        "task is a different cohort and is unaffected by the exclusion; it "
        "runs on 3 of 4 role_bridge columns because its trajectories were "
        "archived without solvent.")
    fig.text(0.012, 0.09, "\n".join(textwrap.wrap(cap1, 170)),
             va="top", ha="left", fontsize=8.5)
    os.makedirs(os.path.dirname(args.out_single), exist_ok=True)
    fig.savefig(args.out_single, dpi=300)
    print(f"wrote {args.out_single}")

    fig2 = plt.figure(figsize=(17, 8.4))
    fig2.set_layout_engine("constrained", rect=(0.005, 0.135, 0.99, 0.805))
    gs = fig2.add_gridspec(2, 2)
    axes = []
    for i, t in enumerate(tasks):
        a = fig2.add_subplot(gs[i // 2, i % 2])
        panel_compare(a, before, after, t)
        axes.append(a)
    axes[0].legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.9,
                   bbox_to_anchor=(0.5, 1.0))
    fig2.suptitle(
        "Before and after excluding three nonspecific binders "
        "(lcam_0973, lca3s_0973, lcam_rs0009)\n"
        "Grey = the 280-arm cohort as reported on 2026-12-16. Hatched = the "
        "277-arm cohort. Signed change printed below each metric pair.",
        fontsize=12.5)
    cap2 = [
        "Both runs use the same 20 seeds, folds and features, but the cohort "
        "differs, so a seed's folds hold different arms and the runs are NOT "
        "paired. These are two independent 20-seed means and no significance "
        "is claimed; several of the changes are inside one seed-to-seed SD. "
        "Before is read from the summary committed at 0156b81, the last build "
        "predating the exclusion, so it is what was actually reported rather "
        "than a reconstruction.",
        "LCA, original 95 seqs is the earlier model's cohort and 106-feature "
        "schema, kept as a reference for what that design achieves beside the "
        "current one. The exclusion cannot touch it, since it contains neither "
        "excluded design, so its change is NOT an exclusion effect: it was "
        "rebuilt on bond-order-corrected (qfix) feature values, and its "
        "role_bridge family was dropped because that family's only source "
        "predates the fix (109 features down to 106). Nor is it the historical "
        "number, which was measured on pre-fix data; it is the old design "
        "scored correctly. LCA-3-S loses one arm, a nonbinder, so its binder "
        "count is unchanged. The two excluded binders were both LCA, which is "
        "where the exclusion's real movement is.",
    ]
    fig2.text(0.012, 0.125,
              "\n".join(l for para in cap2
                        for l in textwrap.wrap(para, 225)),
              va="top", ha="left", fontsize=8.5)
    fig2.savefig(args.out_compare, dpi=300)
    print(f"wrote {args.out_compare}")

    print("\nchange in ROC AUC and recall:")
    for t in tasks:
        print(f"  {t:<7} arms {int(before.loc[t,'n_arms']):3d} -> "
              f"{int(after.loc[t,'n_arms']):3d} | AUC "
              f"{before.loc[t,'auc_oof_mean']:.4f} -> "
              f"{after.loc[t,'auc_oof_mean']:.4f} "
              f"({after.loc[t,'auc_oof_mean']-before.loc[t,'auc_oof_mean']:+.4f}) "
              f"| recall {before.loc[t,'recall_mean']:.4f} -> "
              f"{after.loc[t,'recall_mean']:.4f} "
              f"({after.loc[t,'recall_mean']-before.loc[t,'recall_mean']:+.4f})")


if __name__ == "__main__":
    main()
