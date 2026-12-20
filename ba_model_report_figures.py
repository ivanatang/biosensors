#!/usr/bin/env python3
"""Builds the two reporting figures for the bile acid binder classifier.

Figure 1 summarises the shipped pooled model alone at its frozen 0.75 cut: what
it calls, what those calls are worth, and where its scores sit. Figure 2 places
the same metrics for the pooled model beside the three single-cohort tasks, so
the ligands can be compared.

Both figures are rendered from ONE metrics computation, so the pooled numbers
are identical in each by construction rather than by coincidence.

Every bar carries the reference value that marks chance for that metric: the
cohort's binder base rate for precision and average precision, 0.5 for ROC AUC,
and 0 for normalised average precision. Those lines are what make a bar's height
mean something, since a precision of 0.73 is strong at a 10 percent base rate
and worthless at 70 percent.

Usage:
    python ba_model_report_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             precision_recall_curve)

from ml_utils import PRODUCTION_THRESHOLD, DEFAULT_THRESHOLD

OOF = "analysis/ML/task_perf/ba_task_perf_oof.csv.gz"
OUT_POOLED = "analysis/ML/ba_pooled_model_report.png"
OUT_TASKS = "analysis/ML/ba_task_model_report.png"

TASK_COLOR = {"lca95": "#785EF0", "lcam": "#648FFF",
              "lca3s": "#FFB000", "pooled": "#DC267F"}
TASK_ORDER = ["lca95", "lcam", "lca3s", "pooled"]
TASK_LABEL = {"lca95": "LCA, original 95 seqs", "lcam": "LCA only",
              "lca3s": "LCA-3-S only", "pooled": "Pooled (LCA + LCA-3-S)"}

C_FOUND = "#648FFF"
C_WASTE = "#DC267F"
C_MISS = "#FE6100"
C_CORRECT_NB = "#9E9E9E"

# One metric set, used for the pooled model in both figures. The "chance" entry
# names what the reference line is: "base" is the cohort's binder rate.
METRICS = [("auc", "ROC AUC", 0.5),
           ("ap", "Average\nprecision", "base"),
           ("nap", "Normalised\navg precision", 0.0),
           ("precision", "Precision at\n{thr} threshold", "base"),
           ("recall", "Recall at\n{thr} threshold", None)]


def task_threshold(task: str) -> float:
    """Returns the frozen decision threshold for a cohort.

    Args:
        task: Cohort name as it appears in the out-of-fold table.

    Returns:
        float: The frozen threshold, or the 0.50 default for a cohort that has
        none measured.
    """
    return PRODUCTION_THRESHOLD.get(task, DEFAULT_THRESHOLD)


def metrics_for(oof: pd.DataFrame, task: str) -> dict:
    """Scores one cohort per seed and returns the mean and spread of each metric.

    Scoring each seed separately and then averaging, rather than pooling every
    seed's predictions into one vector, keeps the spread across seeds reportable
    and matches how the rest of the project reports these numbers.

    Args:
        oof: Stored out-of-fold predictions for all cohorts.
        task: Cohort to score.

    Returns:
        dict: Per-metric mean and standard deviation, plus base rate, threshold,
        cohort sizes and mean out-of-fold counts at the frozen cut.
    """
    q = oof[oof.task == task]
    thr = task_threshold(task)
    acc = {k: [] for k, _, _ in METRICS}
    tp = fp = fn = tn = 0.0
    base = []
    for _, g in q.groupby("seed"):
        y = g.y.to_numpy()
        prob = g.prob.to_numpy()
        pi = y.mean()
        base.append(pi)
        yh = prob >= thr
        a, b = (yh & (y == 1)).sum(), (yh & (y == 0)).sum()
        c, d = (~yh & (y == 1)).sum(), (~yh & (y == 0)).sum()
        tp += a; fp += b; fn += c; tn += d
        ap = average_precision_score(y, prob)
        acc["auc"].append(roc_auc_score(y, prob))
        acc["ap"].append(ap)
        # Chance maps to 0 and a perfect ranking to 1, so cohorts whose binder
        # rates differ land on one scale. Dividing AP by the base rate does NOT
        # achieve this: that ratio's ceiling is 1/base, which differs by cohort.
        acc["nap"].append((ap - pi) / (1 - pi))
        acc["precision"].append(a / (a + b) if a + b else np.nan)
        acc["recall"].append(a / (a + c) if a + c else np.nan)
    n_seeds = q.seed.nunique()
    out = {f"{k}_mean": float(np.nanmean(v)) for k, v in acc.items()}
    out.update({f"{k}_sd": float(np.nanstd(v)) for k, v in acc.items()})
    out.update(base=float(np.mean(base)), threshold=thr, n_seeds=n_seeds,
               n_arms=len(q) // n_seeds, n_binders=int(round((tp + fn) / n_seeds)),
               tp=tp / n_seeds, fp=fp / n_seeds, fn=fn / n_seeds, tn=tn / n_seeds)
    return out


def mean_curve(oof: pd.DataFrame, task: str, kind: str):
    """Averages a cohort's ROC or precision-recall curve over seeds.

    Args:
        oof: Stored out-of-fold predictions.
        task: Cohort to curve.
        kind: "roc" or "pr".

    Returns:
        tuple: (x grid, mean y, standard deviation of y across seeds).
    """
    q = oof[oof.task == task]
    grid = np.linspace(0, 1, 201)
    ys = []
    for _, g in q.groupby("seed"):
        y, prob = g.y.to_numpy(), g.prob.to_numpy()
        if kind == "roc":
            x, yy, _ = roc_curve(y, prob)
        else:
            yy, x, _ = precision_recall_curve(y, prob)
            x, yy = x[::-1], yy[::-1]
        ys.append(np.interp(grid, x, yy))
    ys = np.array(ys)
    return grid, ys.mean(axis=0), ys.std(axis=0)


def draw_metric_bars(ax, stats_by_task, tasks, title: str, metrics=None,
                     show_cut: bool = True):
    """Draws a metric set as grouped bars with chance reference lines.

    Args:
        ax: Target axes.
        stats_by_task: Mapping of cohort name to its metrics dict.
        tasks: Cohorts to draw, in order.
        title: Axes title.
        metrics: Subset of METRICS to draw. Defaults to all of them. The
            cross-cohort figure passes only the threshold-free ones, since
            precision and recall at a frozen cut cannot be compared between
            cohorts whose cuts and base rates differ.
        show_cut: Whether to name the frozen cut in the legend. False where no
            drawn metric depends on it.
    """
    metrics = metrics or METRICS
    n = len(tasks)
    width = 0.8 / n
    x = np.arange(len(metrics))
    for i, t in enumerate(tasks):
        s = stats_by_task[t]
        off = (i - (n - 1) / 2) * width
        vals = [s[f"{k}_mean"] for k, _, _ in metrics]
        errs = [s[f"{k}_sd"] for k, _, _ in metrics]
        lab = f"{TASK_LABEL[t]} ({s['n_arms']} arms, {s['n_binders']} binders"
        lab += f", cut {s['threshold']:.2f})" if show_cut else ")"
        ax.bar(x + off, vals, width, yerr=errs, capsize=2.5,
               color=TASK_COLOR[t], label=lab, zorder=3)
        # Horizontal labels fit once the metric count is small: a rotated one
        # was being clipped by the neighbouring bar (0.941 read as 0.94).
        rot = 90 if n > 1 and len(metrics) > 3 else 0
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.022, f"{v:.3f}", ha="center",
                    fontsize=7 if rot else 7.5, rotation=rot, va="bottom")
    # Reference lines are drawn per metric and, where chance is the base rate,
    # per cohort, since each cohort has its own.
    for j, (key, _, chance) in enumerate(metrics):
        if chance is None:
            continue
        for i, t in enumerate(tasks):
            off = (i - (n - 1) / 2) * width
            y = stats_by_task[t]["base"] if chance == "base" else float(chance)
            ax.plot([x[j] + off - width / 2, x[j] + off + width / 2], [y, y],
                    color="0.15", lw=1.6, ls=(0, (2, 1.4)), zorder=5)
    ax.set_xticks(x)
    thr_txt = (f"{stats_by_task[tasks[0]]['threshold']:.2f}" if len(tasks) == 1
               else "frozen")
    ax.set_xticklabels([lab.replace("{thr}", thr_txt) for _, lab, _ in metrics],
                       fontsize=8.5)
    ax.set_ylabel("Score (mean over seeds, bars = 1 SD)", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylim(0, 1.34)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(True, alpha=0.4, axis="y")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="0.15", lw=1.6, ls=(0, (2, 1.4))))
    labels.append("Chance for that metric (base rate, 0.5, or 0)")
    ax.legend(handles, labels, fontsize=7.5, loc="upper left",
              ncol=2 if n > 1 else 1, framealpha=0.95)


def panel_roc(ax, oof: pd.DataFrame, s: dict):
    """Draws the pooled ROC curve with the shipped operating point marked.

    No legend and no operating-point marker: the curve is the ranking alone,
    and its AUC is stated in the title where it is read rather than in a key.

    Args:
        ax: Target axes.
        oof: Stored out-of-fold predictions.
        s: Metrics dict for the pooled cohort.
    """
    gx, gy, gsd = mean_curve(oof, "pooled", "roc")
    ax.plot(gx, gy, color=C_FOUND, lw=2.2, zorder=3)
    ax.fill_between(gx, gy - gsd, gy + gsd, color=C_FOUND, alpha=0.22, lw=0,
                    zorder=2)
    ax.plot([0, 1], [0, 1], color="0.45", lw=1.2, ls=":", zorder=1)

    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.set_title(f"B. ROC curve, AUC {s['auc_mean']:.3f} "
                 f"+/- {s['auc_sd']:.3f}, band = 1 SD over "
                 f"{s['n_seeds']} seeds", fontsize=10, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.4)



def caption(fig, paragraphs, width: int = 150, fontsize: float = 8.3):
    """Wraps a caption, draws it, and returns the bottom margin it needs.

    Deriving the margin from the wrapped line count keeps a later edit to the
    wording from pushing the last line off the canvas.

    Args:
        fig: Figure to draw on.
        paragraphs: Caption paragraphs.
        width: Wrap column.
        fontsize: Caption font size.

    Returns:
        float: Bottom margin as a fraction of figure height.
    """
    import textwrap
    lines = []
    for para in paragraphs:
        lines += textwrap.wrap(para, width=width) or [""]
    fig.text(0.012, 0.012, "\n".join(lines), va="bottom", ha="left",
             fontsize=fontsize, linespacing=1.35, color="0.15")
    return (len(lines) * fontsize * 1.35 / 72.0 + 0.16) / fig.get_size_inches()[1]


def figure_pooled(oof: pd.DataFrame, stats: dict, out: str):
    """Builds the single-model report for the shipped pooled classifier.

    Args:
        oof: Stored out-of-fold predictions.
        stats: Metrics dict keyed by cohort.
        out: Output path.
    """
    s = stats["pooled"]
    fpr = s["fp"] / (s["fp"] + s["tn"])
    fig = plt.figure(figsize=(13.8, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
    draw_metric_bars(fig.add_subplot(gs[0]), stats, ["pooled"],
                     "A. Metric summary, with chance marked on each bar",
                     show_cut=False)
    panel_roc(fig.add_subplot(gs[1]), oof, s)
    fig.suptitle("Shipped pooled bile acid binder classifier at its frozen "
                 f"{s['threshold']:.2f} threshold", fontsize=13, y=0.995)

    cap = [
        f"The model is trained on LCA and LCA-3-S together: {s['n_arms']} arms, "
        f"{s['n_binders']} binders, a base rate of {100 * s['base']:.1f} "
        f"percent. Every number is out-of-fold, from 7-fold "
        f"StratifiedGroupKFold holding 0.875-identity sequence clusters whole "
        f"so no design family spans a fold, repeated over {s['n_seeds']} "
        f"shuffle seeds and averaged. No arm is ever scored by a model that "
        f"saw it.",

        f"(A) Chance is drawn on every bar (dashed), because a bar height "
        f"alone says nothing. Precision and average precision are judged "
        f"against the {100 * s['base']:.1f} percent base rate, ROC AUC against "
        f"0.5, and normalised average precision against 0. The first three "
        f"bars are threshold-free and describe the RANKING; the last two are "
        f"taken at {s['threshold']:.2f} and describe the shipped OPERATING "
        f"POINT. F1 is deliberately not reported: it weights precision and "
        f"recall equally, which is exactly the trade this operating point was "
        f"chosen to refuse, so it would summarise the model against a standard "
        f"the model is not trying to meet. Normalised average precision is "
        f"(AP - base) / "
        f"(1 - base), which puts chance at 0 and a perfect ranking at 1; it is "
        f"the form that can be compared with other cohorts, because dividing "
        f"AP by the base rate gives a ratio whose ceiling is 1/base and so "
        f"differs from cohort to cohort.",

        f"Why average precision ({s['ap_mean']:.3f}) is lower than precision at "
        f"the cut ({s['precision_mean']:.3f}), though both are called "
        f"precision. The second is ONE point: of the "
        f"{s['tp'] + s['fp']:.0f} arms the model calls at {s['threshold']:.2f}, "
        f"{100 * s['precision_mean']:.1f} percent bind. Average precision is "
        f"the area under the whole precision-recall curve, that is the average "
        f"of precision over every threshold from calling one arm to calling "
        f"all {s['n_arms']}. Precision falls as the model reaches deeper for "
        f"more binders: on this cohort it is 0.978 at recall 0.20, 0.951 at "
        f"recall 0.34 where the shipped cut sits, 0.838 at recall 0.70 and "
        f"0.307 at recall 1.00, which is the base rate. Averaging that decline "
        f"gives {s['ap_mean']:.3f}. So the cut is not better than the average, "
        f"it sits on the easy end of the same curve. The two also answer "
        f"different questions and are not interchangeable: precision at a cut "
        f"can be pushed arbitrarily close to 1 by calling fewer arms, while "
        f"average precision cannot be moved by a threshold at all, which is "
        f"why it, not precision, is the number to judge the model by.",

        f"(B) The ranking on its own, across every threshold. The shipped cut "
        f"is {s['threshold']:.2f}, not 0.50: it is the lowest cut reaching 95 "
        f"percent precision, chosen because an arm sent to assay should very "
        f"likely bind, and frozen before any holdout is seen. In assay terms "
        f"one pass over the {s['n_arms']} arms calls "
        f"{s['tp'] + s['fp']:.0f} arms, of which {s['tp']:.0f} bind and "
        f"{s['fp']:.1f} do not, while {s['fn']:.0f} real binders go uncalled. "
        f"Those 56 are the price of the operating point rather than a defect "
        f"of the ranking, which is why the curve is drawn without it: the same "
        f"model reaches far higher true positive rates further along, at cuts "
        f"that admit more false positives.",

        f"Honest limits. Precision is NOT a property of the model alone: it "
        f"depends on how common binders are wherever the model is applied. What "
        f"does belong to the model is its rate pair at this cut, true positive "
        f"rate {s['recall_mean']:.3f} at false positive rate {fpr:.4f}. "
        f"Holding "
        f"those fixed, the same threshold would return about 93 percent "
        f"precision on a set that is 20 percent binders and about 85 percent on "
        f"one that is 10 percent. A new ligand library is usually less enriched "
        f"than one already iterated on, so {100 * s['precision_mean']:.1f} "
        f"percent must not be promised forward. Separately, a sequence-only "
        f"baseline outranks these features on this cohort (AUC 0.933 against "
        f"{s['auc_mean']:.3f}), which no threshold choice changes.",
    ]
    bottom = caption(fig, cap, width=178)
    fig.get_layout_engine().set(rect=(0.005, bottom, 0.99, 0.945 - bottom))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def figure_tasks(oof: pd.DataFrame, stats: dict, out: str):
    """Builds the cross-cohort comparison on threshold-free metrics only.

    Args:
        oof: Stored out-of-fold predictions.
        stats: Metrics dict keyed by cohort.
        out: Output path.
    """
    # Precision and recall at a frozen cut are dropped here, not merely demoted.
    # Each cohort sits at its own cut and its own base rate, so those two bars
    # could only invite a comparison that is not valid. What remains is
    # threshold-free end to end.
    free = [m for m in METRICS if m[0] in ("auc", "ap", "nap")]
    fig = plt.figure(figsize=(14.0, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1.0])
    draw_metric_bars(fig.add_subplot(gs[0]), stats, TASK_ORDER,
                     "A. Threshold-free metrics for each prediction task",
                     metrics=free, show_cut=False)

    ax = fig.add_subplot(gs[1])
    # Three of the four base rates fall within 0.08 of each other, so labelling
    # them all at one x would stack the text on itself. Spreading them along the
    # axis keeps each legible and clear of the curves, which are high on the
    # left where the labels sit.
    label_x = [0.02, 0.27, 0.52, 0.77]
    for t, lx in zip(TASK_ORDER, label_x):
        gx, gy, _ = mean_curve(oof, t, "pr")
        ax.plot(gx, gy, color=TASK_COLOR[t], lw=2.0, zorder=3,
                label=f"{TASK_LABEL[t]} (AP {stats[t]['ap_mean']:.3f}, "
                      f"normalised {stats[t]['nap_mean']:.3f})")
        ax.axhline(stats[t]["base"], color=TASK_COLOR[t], lw=1.3,
                   ls=(0, (2, 1.4)), zorder=2)
        ax.text(lx, stats[t]["base"] + 0.015,
                f"{TASK_LABEL[t]} base rate {100 * stats[t]['base']:.1f}%",
                fontsize=7.5, color=TASK_COLOR[t], ha="left", zorder=4,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none",
                          alpha=0.8))
    ax.set_xlabel("Recall", fontsize=9)
    ax.set_ylabel("Precision", fontsize=9)
    ax.set_title("B. Precision-recall curves, each against its own base rate",
                 fontsize=10, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
    ax.grid(True, alpha=0.4)

    fig.suptitle("Bile acid binder classification across the four prediction "
                 "tasks", fontsize=13, y=0.995)
    rows = " | ".join(f"{TASK_LABEL[t]}: AUC {stats[t]['auc_mean']:.3f}, "
                      f"normalised AP {stats[t]['nap_mean']:.3f}"
                      for t in TASK_ORDER)
    cap = [
        "One pipeline, four cohorts. The features, hyperparameters, fold scheme "
        "and seeds are identical throughout, so differences here measure how "
        "hard each prediction task is, not which model is better. All numbers "
        "are out-of-fold over 20 shuffle seeds with 0.875-identity sequence "
        "clusters held whole, so no design family spans a fold.",

        "Everything shown is threshold-free. Precision and recall at each "
        "cohort's frozen cut are deliberately absent: those cuts differ (LCA "
        "0.80, LCA-3-S 0.65, pooled 0.75) and were each chosen to reach the "
        "same 95 percent precision, so plotting them would compare numbers that "
        "are equal by construction while hiding that they spend very different "
        "budgets, 9 assays per pass for LCA against 30 for pooled. They belong "
        "in the single-model report, where they describe one deployment, and "
        "are given there.",

        "ROC AUC is independent of how common binders are. Normalising average "
        "precision by (AP - base) / (1 - base) puts chance at 0 and a perfect "
        "ranking at 1 for every cohort, which raw AP does not: the dashed line "
        "on each AP bar is that cohort's own base rate, and the four lines sit "
        "at visibly different heights. " + rows + ".",

        "The 95-sequence cohort is an earlier design generation on a different "
        "106-feature schema, kept for reference. Its raw average precision of "
        "0.788 reads as competitive with LCA's 0.764, but half its arms are "
        "binders: normalised, it is the weakest of the four (0.580 against "
        "0.641). That inversion is exactly the confusion the normalisation "
        "exists to remove.",

        "What the comparison says: LCA-3-S is markedly the easier ligand "
        "(normalised AP 0.874) and LCA alone the harder (0.641), with the "
        "pooled model between them (0.776). Pooling does not average the two, "
        "it beats LCA alone on every metric here, so training across both "
        "ligands helps the harder one. The pooled bars are the same numbers, to "
        "the same precision, as the first three bars of the single-model "
        "report, which shows two further bars describing its operating point.",
    ]
    bottom = caption(fig, cap, width=178)
    fig.get_layout_engine().set(rect=(0.005, bottom, 0.99, 0.945 - bottom))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    """Builds both reporting figures from one metrics computation."""
    oof = pd.read_csv(OOF)
    stats = {t: metrics_for(oof, t) for t in TASK_ORDER}
    figure_pooled(oof, stats, OUT_POOLED)
    figure_tasks(oof, stats, OUT_TASKS)
    print("\npooled numbers, identical in both figures:")
    s = stats["pooled"]
    for k, lab, _ in METRICS:
        lab = lab.replace(chr(10), " ").replace("{thr}", f"{s['threshold']:.2f}")
        print(f"  {lab:28} {s[f'{k}_mean']:.4f} "
              f"+/- {s[f'{k}_sd']:.4f}")
    print(f"  {'base rate':24} {s['base']:.4f}")


if __name__ == "__main__":
    main()
