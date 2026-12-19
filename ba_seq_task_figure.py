#!/usr/bin/env python3
"""Summarises sequence-only baseline performance across the four prediction tasks.

The sequence baselines exist so the MD model's score can be read as a gain over
sequence rather than in isolation, so this figure puts the two side by side on
every task the model is asked to do:

    lca95   the original 95-sequence LCA cohort (ngs_observed)
    lcam    LCA arms of the 280-arm bile-acid cohort
    lca3s   LCA-3-S arms of the same cohort
    pooled  both ligands together

The comparison is only legitimate if both sides are measured the same way, so
the sequence encodings are re-scored here rather than read from
ba_sequence_baseline_280.csv: same StratifiedGroupKFold, same 0.875 sequence
clustering, the same 20 fold layouts (seeds 0-19), and the same two
threshold-free metrics (ROC AUC and average precision on each seed's pooled
out-of-fold probabilities) that ba_task_perf_eval.py records for the MD model.
Thresholded metrics are deliberately left out: ba_task_perf_eval.py scores each
task at its own frozen operating point (0.34 to 0.50), so a balanced accuracy
from there is not comparable with one taken at 0.5.

A single seed is not enough on this library. Pairing both feature sets inside
each of 20 fold layouts is the same precaution ba_paired_seed_eval.py takes,
and for the same reason: one seed overstated an earlier feature-set gain more
than fourfold.

Panel 3 is the leakage check rather than a comparison. It contrasts the grouped
out-of-fold AUC against the ungrouped leave-one-out AUC that
`sequence_baselines/`'s original DOE reports, which is how much that DOE
flatters a sequence-only model on a library of near-duplicate designs.

Usage:
    python ba_seq_task_figure.py
    python ba_seq_task_figure.py --n_seeds 5 --skip_loocv   # quick look
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (LeaveOneOut, StratifiedGroupKFold,
                                     cross_val_predict)

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS
from seq_encoders import ENCODERS, make_seq_pipe
from seq_utils import sequence_similarity_groups

TASKS = ["lca95", "lcam", "lca3s", "pooled"]
TASK_LABEL = {"lca95": "lca95\n(95-seq LCA)", "lcam": "lcam\n(LCA arms)",
              "lca3s": "lca3s\n(LCA-3-S arms)", "pooled": "pooled\n(both ligands)"}

# Grey for the MD model so the three sequence encodings carry the colour and
# read as one family against it. The encoding hues are baseline.ipynb's, kept so
# a bar here and a bar in sequence_baselines/ mean the same encoding.
MD_COLOR = "#4D4D4D"
ENC_COLORS = {"OHE": "#4C72B0", "PCP": "#DD8452", "MW": "#55A868"}
ENC_NAMES = {"OHE": "Sequence: one-hot", "PCP": "Sequence: physicochemical",
             "MW": "Sequence: residue MW"}


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv",
                   help="Must match the table ba_task_perf_eval.py was run on")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--md_per_seed",
                   default="analysis/ML/task_perf/ba_task_perf_per_seed.csv")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--skip_loocv", action="store_true",
                   help="Leave panel 3's ungrouped LOO-CV bars empty")
    p.add_argument("--out", default="analysis/ML/ba_seq_task_summary.png")
    p.add_argument("--metrics_out", default="ba_seq_task_summary.csv")
    p.add_argument("--replot_from", default=None,
                   help="Redraw from a metrics CSV this script wrote earlier, "
                        "skipping the 20-seed refit. For styling changes only: "
                        "it cannot change any number in the figure.")
    return p.parse_args()


def task_cohort(task, args):
    """Returns one task's sequences, labels and identity-cluster groups.

    lca95 comes from the archived baseline merge and the other three from the
    bile-acid feature table, but both are routed through the same helpers
    ba_task_perf_eval.py uses, so a cohort here matches the one the MD numbers
    were computed on arm for arm.

    Args:
        task (str): One of TASKS.
        args (argparse.Namespace): Parsed CLI args.

    Returns:
        tuple: (sequences, y, groups).
    """
    if task == "lca95":
        from model_swap_eval import load_baseline_df
        df, _ = load_baseline_df()
        seqs = df["Sequence"].astype(str).str.strip().tolist()
        y = df["Label"].to_numpy(dtype=int)
    else:
        ba, _, y, _, _ = prepare_mode(args.ba_table, task, args.label_col,
                                      with_role_bridge=True, verbose=False)
        seqs = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(
        seqs, identity_threshold=args.identity_threshold)
    return seqs, np.asarray(y), groups


def seq_scores(seqs, y, groups, n_seeds):
    """Scores the three encodings over n_seeds grouped fold layouts.

    Args:
        seqs (list[str]): The task's sequences.
        y (numpy.ndarray): Binary labels.
        groups: Identity-cluster group ids.
        n_seeds (int): Fold layouts to average over, seeds 0..n_seeds-1.

    Returns:
        list[dict]: One row per encoding and seed, with auc_oof and ap_oof.
    """
    X = np.asarray(seqs, dtype=object)
    rows = []
    for enc in ENCODERS:
        for seed in range(n_seeds):
            cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                                      random_state=seed)
            oof = cross_val_predict(make_seq_pipe(enc, seed), X, y, cv=cv,
                                    groups=groups,
                                    method="predict_proba")[:, 1]
            rows.append({"model": enc, "seed": seed,
                         "auc_oof": roc_auc_score(y, oof),
                         "ap_oof": average_precision_score(y, oof)})
    return rows


def loocv_auc(seqs, y):
    """Returns each encoding's ungrouped leave-one-out ROC AUC.

    This is the number `sequence_baselines/`'s original DOE reports. It is
    computed here only so panel 3 can show it against the grouped score.

    Args:
        seqs (list[str]): The task's sequences.
        y (numpy.ndarray): Binary labels.

    Returns:
        dict: Encoding name to LOO-CV ROC AUC.
    """
    out = {}
    for enc in ENCODERS:
        proba = np.zeros(len(y))
        for tr, te in LeaveOneOut().split(seqs, y):
            pipe = make_seq_pipe(enc, 42).fit([seqs[i] for i in tr], y[tr])
            proba[te] = pipe.predict_proba([seqs[i] for i in te])[:, 1]
        out[enc] = roc_auc_score(y, proba)
    return out


def grouped_bars(ax, stats, metric, title, ylabel, cohorts, ylim_top=1.08):
    """Draws the MD-versus-sequence bar group for one metric.

    Args:
        ax: Target axes.
        stats (pandas.DataFrame): Mean/SD per task and model.
        metric (str): "auc_oof" or "ap_oof".
        title (str): Panel title.
        ylabel (str): Y-axis label.
        cohorts (dict): Task to (n_arms, n_binders, n_clusters).
        ylim_top (float): Upper y limit. Raised above the bars on the panel
            that carries the legend, so the legend sits over empty canvas
            instead of over the tallest group.
    """
    models = ["MD"] + list(ENCODERS)
    colors = {"MD": MD_COLOR, **ENC_COLORS}
    width = 0.2
    x = np.arange(len(TASKS))
    for i, model in enumerate(models):
        offset = (i - (len(models) - 1) / 2) * width
        mean = [stats.loc[(t, model), f"{metric}_mean"] for t in TASKS]
        sd = [stats.loc[(t, model), f"{metric}_sd"] for t in TASKS]
        bars = ax.bar(x + offset, mean, width, yerr=sd, capsize=2.5,
                      color=colors[model], alpha=0.9,
                      label="MD model" if model == "MD" else ENC_NAMES[model])
        for bar, m in zip(bars, mean):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=6.5,
                    rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TASK_LABEL[t]}\n"
                        f"n={cohorts[t][0]}, {cohorts[t][1]}B, "
                        f"{cohorts[t][2]} clusters" for t in TASKS], fontsize=8)
    ax.set_ylim(0.5, ylim_top)
    ax.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.4, axis="y")


def leak_panel(ax, stats, loo, cohorts, ylim_top=1.22):
    """Draws the grouped-versus-ungrouped gap for the best sequence encoding.

    Args:
        ax: Target axes.
        stats (pandas.DataFrame): Mean/SD per task and model.
        loo (dict): Task to encoding to LOO-CV AUC, possibly empty.
        cohorts (dict): Task to (n_arms, n_binders, n_clusters).
        ylim_top (float): Upper y limit, left high enough that the legend
            clears the tallest pair of bars.
    """
    x = np.arange(len(TASKS))
    width = 0.34
    best = {t: max(ENCODERS, key=lambda e: stats.loc[(t, e), "auc_oof_mean"])
            for t in TASKS}
    grouped = [stats.loc[(t, best[t]), "auc_oof_mean"] for t in TASKS]
    grouped_sd = [stats.loc[(t, best[t]), "auc_oof_sd"] for t in TASKS]
    ax.bar(x - width / 2, grouped, width, yerr=grouped_sd, capsize=3,
           color="#648FFF", alpha=0.9,
           label=f"Grouped {N_SPLITS}-fold, out-of-fold (honest)")
    if loo:
        ungrouped = [loo[t][best[t]] for t in TASKS]
        ax.bar(x + width / 2, ungrouped, width, color="#DC267F", alpha=0.9,
               label="Ungrouped leave-one-out (the original DOE)")
        for xi, (g, u) in enumerate(zip(grouped, ungrouped)):
            ax.annotate(f"+{u - g:.3f}", xy=(xi + width / 2, u),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color="#DC267F")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TASK_LABEL[t]}\nbest encoding: {best[t]}"
                        for t in TASKS], fontsize=8)
    ax.set_ylim(0.5, ylim_top)
    ax.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax.set_ylabel("Sequence-only ROC AUC", fontsize=10)
    ax.set_title("How much the ungrouped DOE inflates the sequence baseline",
                 fontsize=11)
    ax.legend(fontsize=9, loc="upper center", ncol=2, framealpha=0.95)
    ax.grid(True, alpha=0.4, axis="y")


def main():
    """Scores every task, writes the metric table and draws the figure."""
    args = parse_args()
    if args.replot_from:
        draw_from_table(pd.read_csv(args.replot_from), args)
        return
    md = pd.read_csv(args.md_per_seed)
    md = md[md["seed"] < args.n_seeds]

    rows, cohorts, loo = [], {}, {}
    for task in TASKS:
        seqs, y, groups = task_cohort(task, args)
        cohorts[task] = (len(y), int(y.sum()), len(set(groups)))
        print(f"{task:7s} arms {len(y):4d} | binders {int(y.sum()):3d} "
              f"| clusters {len(set(groups)):3d}", flush=True)
        for r in seq_scores(seqs, y, groups, args.n_seeds):
            rows.append({"task": task, **r})
        sub = md[md["task"] == task]
        for _, r in sub.iterrows():
            rows.append({"task": task, "model": "MD", "seed": int(r["seed"]),
                         "auc_oof": r["auc_oof"], "ap_oof": r["ap_oof"]})
        if not args.skip_loocv:
            loo[task] = loocv_auc(seqs, y)
            print(f"  LOO-CV AUC: "
                  + ", ".join(f"{e} {v:.3f}" for e, v in loo[task].items()),
                  flush=True)

    per_seed = pd.DataFrame(rows)
    stats = (per_seed.groupby(["task", "model"])[["auc_oof", "ap_oof"]]
             .agg(["mean", "std"]))
    stats.columns = [f"{m}_{'sd' if s == 'std' else s}"
                     for m, s in stats.columns]

    # The cohort columns and the LOO-CV column are merged into the saved table
    # so the figure's every number has a source the reader can check.
    out = stats.reset_index()
    out["n_arms"] = out["task"].map(lambda t: cohorts[t][0])
    out["n_binders"] = out["task"].map(lambda t: cohorts[t][1])
    out["n_clusters"] = out["task"].map(lambda t: cohorts[t][2])
    out["n_seeds"] = args.n_seeds
    out["identity_threshold"] = args.identity_threshold
    out["loocv_auc_ungrouped"] = [
        loo.get(t, {}).get(m, np.nan)
        for t, m in zip(out["task"], out["model"])]
    out.to_csv(args.metrics_out, index=False)
    print(f"\nSaved -> {args.metrics_out}")
    print(out.to_string(index=False, na_rep="-",
                        float_format=lambda v: f"{v:.3f}"))

    draw_from_table(out, args)


def draw_from_table(out, args):
    """Draws the three panels from the metrics table.

    Shared by a fresh run and by --replot_from, so a restyle cannot quietly
    draw different numbers from the ones a run wrote out.

    Args:
        out (pandas.DataFrame): The metrics table, as written to --metrics_out.
        args (argparse.Namespace): Parsed CLI args.
    """
    stats = out.set_index(["task", "model"])
    cohorts = {t: (int(r.n_arms), int(r.n_binders), int(r.n_clusters))
               for t, r in out.drop_duplicates("task").set_index("task").iterrows()}
    loo = {}
    for t in TASKS:
        sub = out[(out["task"] == t) & out["loocv_auc_ungrouped"].notna()]
        if len(sub):
            loo[t] = dict(zip(sub["model"], sub["loocv_auc_ungrouped"]))
    n_seeds = int(out["n_seeds"].iloc[0])
    thr = float(out["identity_threshold"].iloc[0])

    fig, axes = plt.subplots(3, 1, figsize=(12, 13.5),
                             constrained_layout=True)
    grouped_bars(axes[0], stats, "auc_oof",
                 "Out-of-fold ROC AUC by task: MD model vs sequence only",
                 "ROC AUC", cohorts, ylim_top=1.30)
    axes[0].legend(fontsize=9, loc="upper center", ncol=4, framealpha=0.95)
    grouped_bars(axes[1], stats, "ap_oof",
                 "Out-of-fold average precision by task "
                 "(the imbalance-aware read)", "Average precision", cohorts)
    leak_panel(axes[2], stats, loo, cohorts)
    fig.suptitle(
        f"Sequence-only baselines against the MD model, all four prediction "
        f"tasks\nStratifiedGroupKFold, {thr:g} identity "
        f"clustering, {n_seeds} fold layouts; error bars are SD across "
        f"layouts", fontsize=13)
    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
