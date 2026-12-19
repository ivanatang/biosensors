#!/usr/bin/env python3
"""Asks whether the MD model is right on the arms the sequence baseline gets wrong.

The sequence-only baselines outscore the MD model on every task
(ba_seq_task_figure.py), which raises the obvious follow-up: are they making
the same calls, or different ones? A model that scores lower but fails on
different arms is still worth having, because the two can be combined. A model
that scores lower and fails on a subset of the same arms adds nothing.

Both sides are scored on matched folds, the same ones ba_task_perf_eval.py
used: StratifiedGroupKFold, 0.875 sequence-identity clustering, seeds 0-19.
Each arm's probability is the mean of its 20 out-of-fold predictions, so a
single unlucky fold layout cannot decide whether an arm counts as an error.

Calling an arm right or wrong needs an operating point, and the two families
do not share one: ba_task_perf_eval.py scores the MD model at a frozen
per-task threshold (0.34 to 0.50) while the sequence baselines have never had
one. Both conventions are therefore reported:

    own        MD at its frozen threshold, sequence at 0.50.
    matched    each model's threshold set so it predicts exactly as many
               binders as the cohort holds. Neither model can then win the
               comparison by being better calibrated rather than better
               ordered, which is the confound in the "own" rows.

The threshold-free read is in the same table: among the arms the sequence
model misclassifies, the MD model's ROC AUC. If that is near 0.5 the MD model
has no usable signal where the sequence model fails, whatever the counts say.

Usage:
    python ba_seq_md_errors.py
    python ba_seq_md_errors.py --seq_oof_cache ba_seq_oof.csv.gz
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_seq_task_figure import TASKS, TASK_LABEL, task_cohort
from ml_utils import DEFAULT_THRESHOLD, N_SPLITS, PRODUCTION_THRESHOLD
from seq_encoders import ENCODERS, make_seq_pipe

# Four outcome categories, in stacking order, with their colours. Green and
# grey carry agreement; the project's Binder / False Positive hues carry the
# two disagreements, because those are the cells the question is about.
CATEGORIES = [("both_right", "Both right", "#8FBF8F"),
              ("seq_right_md_wrong", "Sequence right, MD wrong", "#648FFF"),
              ("seq_wrong_md_right", "Sequence wrong, MD right", "#DC267F"),
              ("both_wrong", "Both wrong", "#B0B0B0")]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--md_oof",
                   default="analysis/ML/task_perf/ba_task_perf_oof.csv.gz")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--seq_oof_cache", default="ba_seq_oof_per_arm.csv.gz",
                   help="Written on a fresh run and reused if already present, "
                        "so the 20-seed refit happens once")
    p.add_argument("--out", default="analysis/ML/ba_seq_md_errors.png")
    p.add_argument("--table_out", default="ba_seq_md_errors.csv")
    p.add_argument("--per_arm_out", default="ba_seq_md_errors_per_arm.csv")
    return p.parse_args()


def sequence_oof(args):
    """Returns each arm's seed-averaged sequence-only out-of-fold probability.

    Args:
        args (argparse.Namespace): Parsed CLI args.

    Returns:
        pandas.DataFrame: Columns task, row, encoding, y, prob.
    """
    if os.path.exists(args.seq_oof_cache):
        print(f"Reusing {args.seq_oof_cache}")
        return pd.read_csv(args.seq_oof_cache)

    rows = []
    for task in TASKS:
        seqs, y, groups = task_cohort(task, args)
        X = np.asarray(seqs, dtype=object)
        print(f"{task:7s} arms {len(y):4d} | binders {int(y.sum()):3d} "
              f"| clusters {len(set(groups)):3d}", flush=True)
        for enc in ENCODERS:
            acc = np.zeros(len(y))
            for seed in range(args.n_seeds):
                cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                                          random_state=seed)
                acc += cross_val_predict(make_seq_pipe(enc, seed), X, y, cv=cv,
                                         groups=groups,
                                         method="predict_proba")[:, 1]
            rows.append(pd.DataFrame({"task": task, "row": np.arange(len(y)),
                                      "encoding": enc, "y": y,
                                      "prob": acc / args.n_seeds}))
            print(f"  {enc} done", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(args.seq_oof_cache, index=False)
    print(f"Saved -> {args.seq_oof_cache}")
    return out


def at_prevalence(prob, y):
    """Thresholds a score so it calls exactly as many binders as the cohort holds.

    Removes calibration from the comparison: two models thresholded this way
    differ only in how they rank arms, not in where their probabilities sit.

    Args:
        prob (numpy.ndarray): Per-arm scores.
        y (numpy.ndarray): Binary labels.

    Returns:
        numpy.ndarray: Binary predictions.
    """
    k = int(y.sum())
    pred = np.zeros(len(prob), dtype=int)
    pred[np.argsort(prob)[::-1][:k]] = 1
    return pred


def contingency(seq_ok, md_ok):
    """Counts the four agreement categories.

    Args:
        seq_ok (numpy.ndarray): Whether the sequence model called each arm right.
        md_ok (numpy.ndarray): Whether the MD model called each arm right.

    Returns:
        dict: Counts keyed by the CATEGORIES keys.
    """
    return {"both_right": int((seq_ok & md_ok).sum()),
            "seq_right_md_wrong": int((seq_ok & ~md_ok).sum()),
            "seq_wrong_md_right": int((~seq_ok & md_ok).sum()),
            "both_wrong": int((~seq_ok & ~md_ok).sum())}


def rescue_auc(y, md_prob, seq_ok):
    """MD's ROC AUC restricted to the arms the sequence model got wrong.

    Args:
        y (numpy.ndarray): Binary labels.
        md_prob (numpy.ndarray): MD out-of-fold probabilities.
        seq_ok (numpy.ndarray): Whether the sequence model called each arm right.

    Returns:
        float: ROC AUC on the error subset, or NaN if it holds one class only,
        which is the usual case when a model's errors are nearly all
        false negatives.
    """
    sub = ~seq_ok
    if sub.sum() < 2 or len(set(y[sub])) < 2:
        return float("nan")
    return float(roc_auc_score(y[sub], md_prob[sub]))


def main():
    """Builds the agreement table and the figure."""
    args = parse_args()
    seq = sequence_oof(args)
    md = (pd.read_csv(args.md_oof).groupby(["task", "row"])
          .agg(y=("y", "first"), prob=("prob", "mean")).reset_index())

    rows, per_arm = [], []
    for task in TASKS:
        s_task = seq[seq["task"] == task]
        m = md[md["task"] == task].sort_values("row")
        y = m["y"].to_numpy()
        md_prob = m["prob"].to_numpy()
        # The best encoding per task, by the same OOF AUC the summary figure
        # ranks on, stands in as "the sequence model" for the headline counts.
        aucs = {e: roc_auc_score(y, s_task[s_task.encoding == e]
                                 .sort_values("row")["prob"].to_numpy())
                for e in ENCODERS}
        best = max(aucs, key=aucs.get)
        md_auc = roc_auc_score(y, md_prob)

        for enc in ENCODERS:
            seq_prob = (s_task[s_task.encoding == enc].sort_values("row")
                        ["prob"].to_numpy())
            for scheme in ("own", "matched"):
                if scheme == "own":
                    md_pred = (md_prob >= PRODUCTION_THRESHOLD.get(
                        task, DEFAULT_THRESHOLD)).astype(int)
                    seq_pred = (seq_prob >= DEFAULT_THRESHOLD).astype(int)
                else:
                    md_pred = at_prevalence(md_prob, y)
                    seq_pred = at_prevalence(seq_prob, y)
                seq_ok, md_ok = seq_pred == y, md_pred == y
                counts = contingency(seq_ok, md_ok)
                disc = (counts["seq_right_md_wrong"]
                        + counts["seq_wrong_md_right"])
                # McNemar, exact: of the arms exactly one model gets right,
                # is the split away from even?
                p = (binomtest(counts["seq_wrong_md_right"], disc).pvalue
                     if disc else float("nan"))
                rows.append({
                    "task": task, "encoding": enc, "is_best_encoding": enc == best,
                    "threshold_scheme": scheme, "n": len(y),
                    "n_binders": int(y.sum()),
                    "seq_roc_auc": aucs[enc], "md_roc_auc": md_auc,
                    "n_seq_errors": int((~seq_ok).sum()),
                    "n_md_errors": int((~md_ok).sum()),
                    **counts,
                    "frac_of_seq_errors_md_fixes":
                        (counts["seq_wrong_md_right"] / (~seq_ok).sum()
                         if (~seq_ok).sum() else float("nan")),
                    "md_auc_on_seq_errors": rescue_auc(y, md_prob, seq_ok),
                    "mcnemar_p": p,
                    "prob_corr_spearman":
                        float(pd.Series(seq_prob).corr(pd.Series(md_prob),
                                                       method="spearman")),
                })
                if enc == best and scheme == "matched":
                    per_arm.append(pd.DataFrame({
                        "task": task, "row": m["row"].to_numpy(), "y": y,
                        "encoding": enc, "seq_prob": seq_prob,
                        "md_prob": md_prob, "seq_correct": seq_ok,
                        "md_correct": md_ok}))

    out = pd.DataFrame(rows)
    out.to_csv(args.table_out, index=False)
    pd.concat(per_arm, ignore_index=True).to_csv(args.per_arm_out, index=False)
    print(f"\nSaved -> {args.table_out}")
    print(f"Saved -> {args.per_arm_out}")

    show = out[out.is_best_encoding][
        ["task", "encoding", "threshold_scheme", "seq_roc_auc", "md_roc_auc",
         "n_seq_errors", "seq_wrong_md_right", "frac_of_seq_errors_md_fixes",
         "md_auc_on_seq_errors", "mcnemar_p", "prob_corr_spearman"]]
    print("\n" + show.to_string(index=False, na_rep="-",
                                float_format=lambda v: f"{v:.3f}"))

    draw(out, pd.concat(per_arm, ignore_index=True), args)


def draw(out, per_arm, args):
    """Draws the agreement breakdown and MD's scores on the sequence errors.

    Args:
        out (pandas.DataFrame): The agreement table.
        per_arm (pandas.DataFrame): Per-arm predictions for the best encoding.
        args (argparse.Namespace): Parsed CLI args.
    """
    best = out[out.is_best_encoding & (out.threshold_scheme == "matched")]
    best = best.set_index("task")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), constrained_layout=True)
    x = np.arange(len(TASKS))
    bottom = np.zeros(len(TASKS))
    for key, label, color in CATEGORIES:
        vals = np.array([best.loc[t, key] for t in TASKS], dtype=float)
        axes[0].bar(x, vals, 0.62, bottom=bottom, color=color, label=label)
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                axes[0].text(xi, b + v / 2, f"{int(v)}", ha="center",
                             va="center", fontsize=9, fontweight="bold")
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{TASK_LABEL[t]}\nseq {best.loc[t,'encoding']} AUC "
         f"{best.loc[t,'seq_roc_auc']:.3f}\nMD AUC "
         f"{best.loc[t,'md_roc_auc']:.3f}" for t in TASKS], fontsize=8)
    axes[0].set_ylabel("Arms", fontsize=11)
    axes[0].set_title("Agreement at a prevalence-matched operating point",
                      fontsize=12)
    axes[0].legend(fontsize=9, loc="upper left")
    axes[0].grid(True, alpha=0.4, axis="y")

    # Only the arms the sequence model gets wrong, with MD's score on each and
    # the truth on the x axis. Points above MD's own line are the rescues.
    for xi, t in enumerate(TASKS):
        d = per_arm[(per_arm.task == t) & ~per_arm.seq_correct]
        thr = PRODUCTION_THRESHOLD.get(t, DEFAULT_THRESHOLD)
        axes[1].hlines(thr, xi - 0.42, xi + 0.42, color="black", lw=1.2,
                       ls="--",
                       label="MD frozen threshold" if xi == 0 else None)
        for lab, color, off in ((1, "#648FFF", -0.17), (0, "#DC267F", 0.17)):
            dd = d[d.y == lab]
            if not len(dd):
                continue
            jitter = np.random.default_rng(42).uniform(-0.07, 0.07, len(dd))
            axes[1].scatter(xi + off + jitter, dd.md_prob, color=color, s=34,
                            edgecolors="k", linewidths=0.4, alpha=0.9,
                            label=("true binder" if lab else "true nonbinder")
                            if xi == 0 else None)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        [f"{TASK_LABEL[t]}\n{int(best.loc[t,'n_seq_errors'])} seq errors\n"
         f"MD fixes {int(best.loc[t,'seq_wrong_md_right'])}" for t in TASKS],
        fontsize=8)
    axes[1].set_ylabel("MD out-of-fold P(binder)", fontsize=11)
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_title("MD's score on the arms the sequence model gets wrong",
                      fontsize=12)
    axes[1].legend(fontsize=9, loc="upper right")
    axes[1].grid(True, alpha=0.4, axis="y")

    fig.suptitle(
        "Do the MD model and the sequence baseline fail on the same arms?\n"
        f"Matched folds: StratifiedGroupKFold, {args.identity_threshold:g} "
        f"identity clustering, probabilities averaged over {args.n_seeds} "
        f"fold layouts", fontsize=13)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
