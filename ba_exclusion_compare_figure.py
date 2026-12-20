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
# ROC AUC was always a global out-of-fold score, so it carries no suffix; the
# five threshold metrics exist twice in the summary and the suffix picks which.
# "_oof" scores the concatenated out-of-fold predictions once, giving every arm
# equal weight. The plain names are each fold's score averaged over folds, which
# this cohort's folds cannot support: clusters are near-homogeneous design
# families, so 19 percent of folds hold fewer than 5 binders and one held 1 of
# 57. That drags fold-averaged pooled F1 to 0.597 against 0.726 on identical
# predictions.
_THRESHOLD_METRICS = [("accuracy", "Accuracy"),
                      ("balanced_accuracy", "Balanced\naccuracy"),
                      ("precision", "Precision"), ("recall", "Recall"),
                      ("f1", "F1")]


def bar_metrics(suffix: str = "_oof"):
    """Returns the (column, label) pairs to plot.

    Args:
        suffix: Appended to each threshold metric's name. "_oof" selects the
            global out-of-fold scores, "" the fold-averaged ones.

    Returns:
        list: (summary column name, axis label) pairs, AUC last.
    """
    return [(k + suffix, lab) for k, lab in _THRESHOLD_METRICS] + [("auc_oof", "ROC AUC")]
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
    metrics = bar_metrics("_oof")
    n = len(tasks)
    width = 0.8 / n
    base = np.arange(len(metrics))
    for i, t in enumerate(tasks):
        xs = base + (i - (n - 1) / 2) * width
        vals = [summ.loc[t, f"{k}_mean"] for k, _ in metrics]
        errs = [summ.loc[t, f"{k}_std"] for k, _ in metrics]
        ax.bar(xs, vals, width, yerr=errs, capsize=2.5, color=TASK_COLOR[t],
               edgecolor="white", linewidth=0.5,
               label=f"{TASK_STEM[t]} ({int(summ.loc[t, 'n_arms'])} arms, "
                     f"{int(summ.loc[t, 'n_binders'])} binders)",
               error_kw=dict(lw=1, ecolor="black"))
        value_labels(ax, xs, vals, errs, 6.5)
    ax.set_xticks(base)
    ax.set_xticklabels([lab for _, lab in metrics], fontsize=9)
    ax.set_ylabel("Score (mean of 20 seeds, bars = 1 SD)", fontsize=10)
    # At a 95 percent precision operating point three precision bars reach 0.98,
    # so an in-axes legend sits on their value labels. The extra headroom keeps
    # the legend clear of them without rescaling the bars themselves.
    ax.set_ylim(0, 1.34)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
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
    # Fold-averaged, not "_oof": the pre-exclusion summary was written before
    # those columns existed, and plotting one estimator against the other would
    # attribute a reporting change to the exclusion.
    metrics = bar_metrics("")
    base = np.arange(len(metrics))
    w = 0.38
    for off, summ, colour, hatch, tag in [
            (-w / 2, before, C_BEFORE, None, "before"),
            (w / 2, after, TASK_COLOR[task], "////", "after")]:
        vals = [summ.loc[task, f"{k}_mean"] for k, _ in metrics]
        errs = [summ.loc[task, f"{k}_std"] for k, _ in metrics]
        ax.bar(base + off, vals, w, yerr=errs, capsize=2.5, color=colour,
               hatch=hatch, edgecolor="white", linewidth=0.5,
               error_kw=dict(lw=1, ecolor="black"), label=tag)
        value_labels(ax, base + off, vals, errs, 6.0)
    # The change is the point of the panel, so it is printed rather than left
    # to be eyeballed off two bar heights.
    for i, (k, _) in enumerate(metrics):
        d = after.loc[task, f"{k}_mean"] - before.loc[task, f"{k}_mean"]
        ax.text(base[i], -0.075, f"{d:+.3f}", ha="center", va="top",
                fontsize=7, color=("#1A7F37" if d > 0 else
                                   "#C01030" if d < 0 else "#555555"))
    ax.set_xticks(base)
    ax.set_xticklabels([lab for _, lab in metrics], fontsize=8)
    ax.set_ylim(-0.14, 1.1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"{TASK_STEM[task]}   "
                 f"{int(before.loc[task, 'n_arms'])} to "
                 f"{int(after.loc[task, 'n_arms'])} arms, "
                 f"{int(before.loc[task, 'n_binders'])} to "
                 f"{int(after.loc[task, 'n_binders'])} binders",
                 fontsize=10, loc="left")
    ax.grid(True, alpha=0.4, axis="y")


def caption_layout(text: str, fig_height: float, width: int = 170,
                   fontsize: float = 8.5, pad: float = 0.035):
    """Wraps caption text and sizes the figure's bottom margin to hold it.

    The margin used to be a hardcoded fraction checked by eye against whatever
    the caption said at the time, so every rewording silently clipped the last
    lines. Deriving it from the wrapped line count means an edit to the wording
    cannot push text off the canvas.

    Args:
        text: Unwrapped caption.
        fig_height: Figure height in inches.
        width: Wrap column.
        fontsize: Caption font size in points.
        pad: Extra figure-fraction space below the last line.

    Returns:
        tuple: (wrapped text, bottom margin as a figure fraction, y for the
        text's top edge).
    """
    wrapped = "\n".join(textwrap.wrap(text, width))
    n = wrapped.count("\n") + 1
    # 1.35 line spacing, points to inches, then to a fraction of the figure.
    height = n * fontsize * 1.35 / 72.0 / fig_height
    bottom = height + pad
    return wrapped, bottom, bottom - pad / 2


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

    fig_h = 7.6
    fig = plt.figure(figsize=(13, fig_h))
    panel_single(fig.add_subplot(111), after, tasks)
    fig.suptitle(
        "Classification performance after excluding three nonspecific binders\n"
        "Grouped out-of-fold, 7-fold StratifiedGroupKFold holding "
        "0.875-identity sequence clusters whole, 20 fold-shuffle seeds.",
        fontsize=12.5)
    thr = ", ".join(
        f"{TASK_STEM[t]} {after.loc[t, 'threshold_mean']:.2f}" for t in tasks
    ) if "threshold_mean" in after.columns else "0.50 throughout"
    cap1 = (
        "Accuracy, balanced accuracy, precision, recall and F1 are scored once "
        "on the concatenated out-of-fold predictions, not averaged per fold: "
        "19 percent of folds hold fewer than 5 binders, and a fold with one "
        "binder returns an F1 of 0 or 1 by arithmetic rather than by skill. "
        f"Each is taken at that task's frozen decision threshold ({thr}), fixed "
        "before any holdout is seen. The three bile acid tasks share ONE rule: "
        "the lowest cut on the 0.05 grid reaching 95 percent precision, because "
        "an arm sent to assay should very likely bind. Precision is therefore "
        "matched by construction and its bars carry no information; the "
        "comparison the figure exists to make is RECALL at that common "
        "standard, where LCA-3-S recovers 55 percent of its binders, pooled 34 "
        "and LCA alone 18. That is the clearest statement here that LCA is the "
        "hard ligand, and it is not visible in ROC AUC, which is threshold-free "
        "and remains the right cross-task summary of ranking. "
        "Maximising precision has no useful literal answer, since precision "
        "reaches 100 percent at a high enough cut by calling almost nothing "
        "(pooled at 0.90 calls 12 arms, LCA 2), so a common floor is what makes "
        "the four numbers answerable at all. "
        "The standard costs recall deliberately: pooled finds 29 of its 85 "
        "binders and spends 1.2 assay slots on nonbinders, against 53 found and "
        "7.7 wasted at the 0.50 default. Choosing that cut on ten of the twenty "
        "shuffle seeds and measuring it on the other ten overstates precision "
        "by only 0.26 percentage points on average, so these bars are not an "
        "artefact of the threshold having been read off the same predictions; "
        "see ba_threshold_justification.png. "
        "The 95-sequence task is the one bar outside the rule, left at 0.50. It "
        "is a different cohort unaffected by the exclusion, it runs without the "
        "role_bridge family entirely (its only source predates the ligand "
        "bond-order fix while its other features do not), and it cannot reach "
        "95 percent precision at any usable point: that cut would be 0.85, "
        "calling 4.1 arms per run with a worst seed of 75 percent. Its "
        "precision, recall and F1 are therefore NOT comparable with the other "
        "three.")
    wrapped, bottom, y = caption_layout(cap1, fig_h)
    fig.set_layout_engine("constrained", rect=(0.005, bottom, 0.99, 0.94 - bottom))
    fig.text(0.012, y, wrapped, va="top", ha="left", fontsize=8.5)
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
