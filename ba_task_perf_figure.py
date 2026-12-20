#!/usr/bin/env python3
"""Summarises the generalizable model's performance across its four tasks.

No feature-set comparison: every panel shows the current model, the one with the
orientation-aware role_bridge family switched on by default, measured on each
cohort it is asked to predict. Use ba_generalizable_perf_figure.py for the
base-versus-generalizable contrast.

Everything is grouped (sequence clusters at 0.875 identity held together across
folds), out-of-fold and averaged over 20 CV seeds. Arms from the same design
differ at a handful of sequence positions, so an ungrouped or full-fit curve on
this library reads roughly 0.1 AUC too high.

Curves, the confusion matrices and the threshold sweep are all drawn from the
out-of-fold probabilities ba_task_perf_eval.py saved, which are the same
predictions its metric table was computed from, so no panel can drift from
another.

Usage:
    python ba_task_perf_figure.py --eval_prefix analysis/ML/task_perf/ba_task_perf \
        --out analysis/ML/ba_task_perf_280.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)

# Four IBM colorblind-safe hues, one per task. Deliberately not the project's
# GROUP_COLOR entries, which mean Binder / False Positive / Low Confidence /
# Fail Geometry and would read as arm groups rather than as prediction tasks.
TASK_COLOR = {"lca95": "#785EF0", "lcam": "#648FFF",
              "lca3s": "#FFB000", "pooled": "#DC267F"}
# Arm counts are filled in from the summary rather than written here. They were
# hardcoded until the 2026-12-17 exclusions moved every one of them, which a
# literal label would have kept reporting wrongly on every later rebuild.
TASK_STEM = {"lca95": "LCA, original 95 seqs", "lcam": "LCA only",
             "lca3s": "LCA-3-S only", "pooled": "Pooled"}


def task_label(summ, task: str) -> str:
    """Names a task with the arm count the run actually used.

    Args:
        summ: Per-task summary table carrying n_arms.
        task: Task key.

    Returns:
        str: e.g. "Pooled (277 arms)".
    """
    return f"{TASK_STEM[task]} ({int(summ.loc[task, 'n_arms'])} arms)"
TASK_SHORT = {"lca95": "LCA\n95 seqs", "lcam": "LCA\nonly",
              "lca3s": "LCA-3-S\nonly", "pooled": "Pooled"}
TASK_ORDER = ["lca95", "lcam", "lca3s", "pooled"]

# The threshold metrics are the "_oof" variants, scored once on the concatenated
# out-of-fold predictions, not each fold's score averaged over folds. The fold
# averages are still in the summary CSV under their plain names, but this
# cohort's folds are too binder-poor to average: 19 percent hold fewer than 5
# binders, which drags fold-averaged pooled F1 to 0.597 against 0.726 on the
# very same predictions. ROC AUC was already a global out-of-fold score.
BAR_METRICS = [("accuracy_oof", "Accuracy"),
               ("balanced_accuracy_oof", "Balanced\naccuracy"),
               ("precision_oof", "Precision"), ("recall_oof", "Recall"),
               ("f1_oof", "F1"), ("auc_oof", "ROC AUC")]

GRID = np.linspace(0.0, 1.0, 201)
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_prefix", default="analysis/ML/task_perf/ba_task_perf",
                   help="Prefix ba_task_perf_eval.py wrote its tables under.")
    p.add_argument("--out", default="analysis/ML/ba_task_perf_280.png")
    p.add_argument("--bars_out", default="analysis/ML/ba_task_perf_280_bars.png",
                   help="Standalone version of the metric bar panel, for slides "
                        "where the six-panel figure is too dense to read.")
    return p.parse_args()


def mean_roc(oof, task):
    """Averages per-seed ROC curves for one task on a common FPR grid.

    Interpolating onto a shared grid before averaging keeps the mean curve from
    being dominated by whichever seed happened to produce the most thresholds.

    Args:
        oof: Long-format out-of-fold table with task, seed, y and prob.
        task: Task key to select.

    Returns:
        tuple: (mean TPR, SD of TPR) over the module-level FPR grid.
    """
    curves = []
    for _, g in oof[oof.task == task].groupby("seed"):
        fpr, tpr, _ = roc_curve(g.y, g.prob)
        curves.append(np.interp(GRID, fpr, tpr))
    c = np.vstack(curves)
    return c.mean(axis=0), c.std(axis=0)


def mean_pr(oof, task):
    """Averages per-seed precision-recall curves for one task on a recall grid.

    Args:
        oof: Long-format out-of-fold table with task, seed, y and prob.
        task: Task key to select.

    Returns:
        tuple: (mean precision, SD of precision) over the module-level grid.
    """
    curves = []
    for _, g in oof[oof.task == task].groupby("seed"):
        prec, rec, _ = precision_recall_curve(g.y, g.prob)
        # precision_recall_curve returns recall descending; np.interp needs it
        # ascending, so both arrays are reversed before interpolating.
        curves.append(np.interp(GRID, rec[::-1], prec[::-1]))
    c = np.vstack(curves)
    return c.mean(axis=0), c.std(axis=0)


def mean_confusion(oof, task, threshold: float = 0.50):
    """Averages the 2x2 confusion matrix over seeds, in arm counts.

    Args:
        oof: Long-format out-of-fold table with task, seed, y and prob.
        task: Task key to select.
        threshold: Decision threshold. Defaults to 0.50 only so an old call
            keeps its meaning; callers pass the task's frozen threshold.

    Returns:
        tuple: (mean counts 2x2, SD 2x2).
    """
    mats = [confusion_matrix(g.y, (g.prob >= threshold).astype(int), labels=[0, 1])
            for _, g in oof[oof.task == task].groupby("seed")]
    m = np.stack(mats).astype(float)
    return m.mean(axis=0), m.std(axis=0)


def threshold_sweep(oof, task):
    """Computes mean F1 against decision threshold for one task.

    Args:
        oof: Long-format out-of-fold table with task, seed, y and prob.
        task: Task key to select.

    Returns:
        tuple: (mean F1 per threshold, threshold maximising it).
    """
    rows = []
    for _, g in oof[oof.task == task].groupby("seed"):
        rows.append([precision_recall_fscore_support(
            g.y, (g.prob >= t).astype(int), average="binary", zero_division=0)[2]
            for t in THRESHOLDS])
    f1 = np.vstack(rows).mean(axis=0)
    return f1, float(THRESHOLDS[int(np.argmax(f1))])


def panel_curves(ax, oof, tasks, kind, summ):
    """Draws the mean ROC or PR curve for every task with a 1-SD band.

    Args:
        ax: Axes to draw on.
        oof: Long-format out-of-fold table.
        tasks: Task keys in display order.
        kind: "roc" or "pr".
        summ: Per-task summary table, for the legend's AUC / AP values.
    """
    for t in tasks:
        if kind == "roc":
            m, sd = mean_roc(oof, t)
            lab = f"{task_label(summ, t)}\nAUC {summ.loc[t, 'auc_oof_mean']:.3f}"
        else:
            m, sd = mean_pr(oof, t)
            lab = f"{task_label(summ, t)}\nAP {summ.loc[t, 'ap_oof_mean']:.3f}"
        ax.plot(GRID, m, color=TASK_COLOR[t], lw=2, label=lab)
        ax.fill_between(GRID, m - sd, m + sd, color=TASK_COLOR[t], alpha=0.15, lw=0)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Chance")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC, grouped out-of-fold\n(mean of 20 seeds, band = 1 SD)")
        ax.legend(loc="lower right", fontsize=7.5)
    else:
        for t in tasks:
            ax.axhline(summ.loc[t, "base_rate"], ls=":", lw=1,
                       color=TASK_COLOR[t], alpha=0.7)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-recall, grouped out-of-fold\n"
                     "(dotted = that task's binder base rate)")
        ax.legend(loc="lower left", fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.4)


def panel_bars(ax, summ, tasks, value_rotation: int = 90, value_fontsize: float = 7.0,
               label_fontsize: float = 8.0, legend_ncol: int = 2,
               legend_fontsize: float = 7.5, ylim_top: float = 1.46):
    """Draws grouped metric bars, one cluster per metric and one bar per task.

    Each bar is annotated with its own value, placed clear of the error bar so
    the number and the spread stay legible together. The headroom above 1.0 is
    there for those labels and the legend, not because any metric can exceed 1.

    Args:
        ax: Axes to draw on.
        summ: Per-task summary table with <metric>_mean and _std columns.
        tasks: Task keys in display order.
        value_rotation: Degrees to rotate the printed values. 90 for the narrow
            panel in the six-panel figure, 0 when the plot has a figure to itself.
        value_fontsize: Point size of the printed values.
        label_fontsize: Point size of the metric tick labels.
        legend_ncol: Legend columns.
        legend_fontsize: Point size of the legend text.
        ylim_top: Top of the y axis. Headroom for the value labels AND the
            in-axes legend above them; at a 95 percent precision operating
            point the tallest bars reach 0.98, so this cannot be tight.
            and the legend need; no metric here can exceed 1.
    """
    n = len(tasks)
    width = 0.8 / n
    x = np.arange(len(BAR_METRICS))
    for i, t in enumerate(tasks):
        vals = [summ.loc[t, f"{k}_mean"] for k, _ in BAR_METRICS]
        errs = [summ.loc[t, f"{k}_std"] for k, _ in BAR_METRICS]
        pos = x + (i - (n - 1) / 2) * width
        ax.bar(pos, vals, width, yerr=errs, capsize=2.5, color=TASK_COLOR[t],
               label=task_label(summ, t), error_kw=dict(lw=1, ecolor="black"))
        for xp, v, e in zip(pos, vals, errs):
            ax.text(xp, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom",
                    rotation=value_rotation, fontsize=value_fontsize,
                    color="black")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in BAR_METRICS], fontsize=label_fontsize)
    ax.set_ylabel("Score")
    ax.set_ylim(0, ylim_top)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("Classification metrics by task\n"
                 "(global out-of-fold, at each task's frozen threshold, "
                 "bars = 1 SD over 20 seeds)")
    ax.legend(loc="upper center", ncol=legend_ncol, fontsize=legend_fontsize,
              framealpha=0.95)
    ax.grid(True, alpha=0.4, axis="y")


def panel_confusions(ax, oof, tasks, thresholds=None):
    """Draws every task's confusion outcome as one comparable heatmap.

    Four separate 2x2 matrices would be the conventional display, but the
    question here is how the same model behaves across tasks, so the four
    outcomes become columns and the tasks become rows. Shading is the fraction
    within that true class (TN and FP share the nonbinder row of the underlying
    matrix, FN and TP the binder row), which is what makes cohorts of different
    size and base rate comparable at a glance.

    Args:
        ax: Axes to draw on.
        oof: Long-format out-of-fold table.
        tasks: Task keys in display order.
    """
    cells, fracs = [], []
    for t in tasks:
        m, _ = mean_confusion(oof, t, (thresholds or {}).get(t, 0.50))
        row = [m[0, 0], m[0, 1], m[1, 0], m[1, 1]]
        den = [m[0].sum(), m[0].sum(), m[1].sum(), m[1].sum()]
        cells.append(row)
        fracs.append([v / d for v, d in zip(row, den)])
    cells, fracs = np.array(cells), np.array(fracs)

    ax.imshow(fracs, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(tasks)):
        for j in range(4):
            ax.text(j, i, f"{cells[i, j]:.0f}\n({fracs[i, j]:.0%})",
                    ha="center", va="center", fontsize=9,
                    color="white" if fracs[i, j] > 0.55 else "black")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["True non\nPred non\n(TN)", "True non\nPred bind\n(FP)",
                        "True bind\nPred non\n(FN)", "True bind\nPred bind\n(TP)"],
                       fontsize=8.5)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([TASK_SHORT[t].replace("\n", " ") for t in tasks], fontsize=9)
    for lab, t in zip(ax.get_yticklabels(), tasks):
        lab.set_color(TASK_COLOR[t])
        lab.set_fontweight("bold")
    ax.tick_params(length=0)
    ax.set_title("Confusion outcomes at each task's frozen threshold\n"
                 "(mean arm counts over 20 seeds, % within that true class)",
                 fontsize=10)


def panel_threshold(ax, oof, tasks):
    """Draws mean F1 against decision threshold for every task.

    Args:
        ax: Axes to draw on.
        oof: Long-format out-of-fold table.
        tasks: Task keys in display order.
    """
    for t in tasks:
        f1, best = threshold_sweep(oof, t)
        ax.plot(THRESHOLDS, f1, color=TASK_COLOR[t], lw=2,
                label=f"{TASK_SHORT[t]}".replace("\n", " ") + f", best {best:.2f}")
        ax.axvline(best, color=TASK_COLOR[t], ls=":", lw=1.2, alpha=0.8)
    ax.axvline(0.5, color="grey", ls="--", lw=1, label="Default 0.5")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("F1 (mean over seeds)")
    ax.set_title("Threshold sweep\n"
                 "(dotted = each task's best-F1 threshold)")
    ax.set_xlim(THRESHOLDS[0], THRESHOLDS[-1])
    ax.set_ylim(0, 1)
    ax.legend(loc="lower center", fontsize=7.5, ncol=1)
    ax.grid(True, alpha=0.4)


def panel_cohorts(ax, summ, tasks):
    """Writes the cohort composition and headline scores as a table.

    Args:
        ax: Axes to draw on, used as a plain canvas.
        summ: Per-task summary table.
        tasks: Task keys in display order.
    """
    ax.axis("off")
    head = ["Task", "Arms", "Binders", "Base\nrate", "Clusters", "Features",
            "ROC AUC", "Recall"]
    rows = []
    for t in tasks:
        r = summ.loc[t]
        rows.append([TASK_SHORT[t].replace("\n", " "),
                     f"{int(r.n_arms)}", f"{int(r.n_binders)}",
                     f"{r.base_rate:.2f}", f"{int(r.n_clusters)}",
                     f"{int(r.n_features)}",
                     f"{r.auc_oof_mean:.3f}", f"{r.recall_oof_mean:.3f}"])
    # Explicit widths: "Clusters" and "Features" overflow an even split.
    widths = [0.20, 0.09, 0.12, 0.10, 0.12, 0.12, 0.13, 0.11]
    tab = ax.table(cellText=rows, colLabels=head, loc="upper center",
                   cellLoc="center", colWidths=widths)
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 3.0)
    for j in range(len(head)):
        tab[0, j].set_text_props(fontweight="bold")
    for i, t in enumerate(tasks, start=1):
        tab[i, 0].set_text_props(color=TASK_COLOR[t], fontweight="bold")
    ax.set_title("Cohort composition and headline scores\n"
                 "(clusters at 0.875 sequence identity, held together across folds)",
                 fontsize=10)


def role_bridge_note(summ, tasks):
    """Describes the role_bridge family each task actually ran on.

    The 95-sequence trajectories were archived stripped of solvent, so the
    water-bridge persistence column has no frames to score there and that task
    runs on the distances alone. A figure that did not say so would invite the
    reader to compare its score against the other three as if the same feature
    set produced all four.

    Args:
        summ: Per-task summary frame, indexed by task name.
        tasks (list[str]): Task names in plot order.

    Returns:
        str: One line for the figure, empty if every task used the full family
        or if the summary predates the columns that record it.
    """
    if "n_role_bridge" not in summ.columns:
        return ""
    full = int(summ.loc[tasks, "n_role_bridge"].max())
    short = [t for t in tasks if int(summ.loc[t, "n_role_bridge"]) < full]
    if not short:
        return ""
    bits = []
    for t in short:
        n = int(summ.loc[t, "n_role_bridge"])
        dropped = str(summ.loc[t, "role_bridge_dropped"] or "").replace(";", ", ")
        if n == 0:
            # Omitted outright, not merely short: the only role source for that
            # cohort came from pre-bond-order-fix trajectories, and mixing those
            # with corrected feature values in one row would be worse than
            # running without the family.
            bits.append(f"{task_label(summ, t)} runs WITHOUT the role_bridge family "
                        f"(all {full} columns omitted: its only source predates the "
                        f"ligand bond-order fix, while its other features do not)")
        else:
            bits.append(f"{task_label(summ, t)} runs on {n} of {full} role_bridge "
                        f"columns (no {dropped}: those trajectories were archived "
                        f"without solvent)")
    return "; ".join(bits)


def main():
    """Builds the four-task performance figure from the saved evaluation tables."""
    args = parse_args()
    summ = pd.read_csv(f"{args.eval_prefix}_summary.csv", index_col=0)
    oof = pd.read_csv(f"{args.eval_prefix}_oof.csv.gz")
    tasks = [t for t in TASK_ORDER if t in summ.index]
    summ["base_rate"] = summ["n_binders"] / summ["n_arms"]

    fig = plt.figure(figsize=(17.5, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    panel_curves(fig.add_subplot(gs[0, 0]), oof, tasks, "roc", summ)
    panel_curves(fig.add_subplot(gs[0, 1]), oof, tasks, "pr", summ)
    panel_bars(fig.add_subplot(gs[0, 2]), summ, tasks)
    # Reading the thresholds from the summary rather than from ml_utils keeps
    # the figure describing the run it was given, including an older summary
    # written before thresholds were recorded.
    thresholds = (summ["threshold_mean"].to_dict()
                  if "threshold_mean" in summ.columns else {})
    panel_confusions(fig.add_subplot(gs[1, 0]), oof, tasks, thresholds)
    panel_threshold(fig.add_subplot(gs[1, 1]), oof, tasks)
    panel_cohorts(fig.add_subplot(gs[1, 2]), summ, tasks)

    nfold = int(summ["auc_folds_used_mean"].min())
    fig.suptitle(
        "PYR1 bile-acid binder classification: generalizable model "
        "(ligand-agnostic role_bridge features) across four prediction tasks\n"
        "7-fold StratifiedGroupKFold, sequence clusters at 0.875 identity, "
        "20 seeds, all scores grouped and out-of-fold",
        fontsize=12)
    note = role_bridge_note(summ, tasks)
    if note:
        fig.supxlabel(note, fontsize=9, color="#555555")
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")
    plt.close(fig)

    # Same panel, same numbers, its own figure. The wider axes fit horizontal
    # value labels and a single-row legend, so nothing is rotated or abbreviated.
    # 14 inches wide so a horizontal "0.736" fits inside one bar's share of a
    # metric group; at 11 inches neighbouring labels of similar height collided.
    bars = plt.figure(figsize=(14, 7), constrained_layout=True)
    bax = bars.add_subplot(111)
    panel_bars(bax, summ, tasks, value_rotation=0, value_fontsize=9,
               label_fontsize=11, legend_ncol=4, legend_fontsize=10,
               ylim_top=1.46)
    bax.set_title("Generalizable PYR1 bile-acid binder model: classification "
                  "metrics by task\n"
                  "7-fold StratifiedGroupKFold, sequence clusters at 0.875 "
                  "identity, 20 seeds, grouped out-of-fold\n"
                  "(each bile-acid task at its own 95%-precision cut, so "
                  "precision is matched and recall is the comparison; 1 SD)",
                  fontsize=11)
    if note:
        bars.supxlabel(note, fontsize=9, color="#555555")
    bars.savefig(args.bars_out, dpi=300)
    print(f"wrote {args.bars_out}")
    plt.close(bars)
    cols = ["n_arms", "n_binders", "n_features", "n_role_bridge",
            "auc_oof_mean", "ap_oof_mean",
            "accuracy_oof_mean", "balanced_accuracy_oof_mean", "precision_oof_mean",
            "recall_oof_mean", "f1_oof_mean", "auc_folds_used_mean"]
    print(summ.loc[tasks, cols].round(4).to_string())
    summ.loc[tasks].to_csv(args.out.rsplit(".", 1)[0] + "_metrics.csv")
    print("min folds contributing to any task's fold-wise AUC:", nfold)


if __name__ == "__main__":
    main()
