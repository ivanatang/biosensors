#!/usr/bin/env python3
"""Summarises the generalizable-feature model's classification performance.

Builds a six-panel figure for the 280-arm cohort comparing the base feature set
against the orientation-aware role_bridge family. Everything shown is grouped,
out-of-fold and averaged over many CV seeds, never a full-fit score: arms from
the same design differ at a handful of sequence positions, so an ungrouped or
full-fit curve on this library is leak-inflated by roughly 0.1 AUC.

Curves and the confusion matrix come from out-of-fold probabilities computed
here. The metric bars and the per-ligand panel are read from the subset sweep's
per-seed CSVs so the figure cannot disagree with the numbers already reported.

Usage:
    python ba_generalizable_perf_figure.py \
        --ba_table ba_500ns_feat_table_280_persist.csv \
        --subset_dir analysis/ML/rb_subsets_persist --n_seeds 20
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, ROLE_BRIDGE_COLS, make_pipeline
from seq_utils import sequence_similarity_groups

# Read from ml_utils rather than restated here. This figure is the public claim
# about what the generalizable feature set buys, so it has to plot whatever the
# model actually ships; a local copy went stale the moment the subset sweep
# trimmed the family, and the feature-count guard below could not catch it
# because it was checking the figure's own stale list against itself.
RECOMMENDED_RB = list(ROLE_BRIDGE_COLS)

# Purple and blue from the IBM colorblind-safe set. Deliberately not the
# GROUP_COLOR entries, which mean Binder / False Positive / Low Confidence /
# Fail Geometry in this project and would read as arm groups rather than models.
COLOR_BASE = "#785EF0"
COLOR_GEN = "#648FFF"
CM_CMAP = "Blues"

# Metric key to axis label, in the order the bar panel shows them.
BAR_METRICS = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced\naccuracy"),
               ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
               ("auc_oof", "ROC AUC\n(pooled OOF)")]

ROC_GRID = np.linspace(0.0, 1.0, 201)
PR_GRID = np.linspace(0.0, 1.0, 201)


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--subset_dir", default="analysis/ML/rb_subsets_persist",
                   help="Directory holding rb_subsets_<mode>_per_seed.csv.")
    p.add_argument("--subset_name", default="dist3+both",
                   help="Variant name in the subset CSVs matching ROLE_BRIDGE_COLS.")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--n_jobs", type=int, default=4)
    p.add_argument("--out", default="analysis/ML/ba_generalizable_perf_280.png")
    return p.parse_args()


def oof_probabilities(X, y, groups, feature_cols, feature_group_cols, seed):
    """Returns out-of-fold positive-class probabilities for one fold layout.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster id per row, held together across folds.
        feature_cols: Column names matching X's columns.
        feature_group_cols: Feature family mapping for the group-aware selector.
        seed: CV shuffle seed, which fixes the fold layout.

    Returns:
        numpy.ndarray: One probability per arm, each predicted by a model that
        never saw that arm's sequence cluster in training.
    """
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    pipe = make_pipeline(feature_group_cols, feature_cols)
    return cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                             method="predict_proba")[:, 1]


def mean_roc(y, prob_list):
    """Interpolates each seed's ROC curve onto a shared grid and summarises it.

    Args:
        y: Binary labels.
        prob_list: One out-of-fold probability vector per seed.

    Returns:
        tuple: (mean_tpr, sd_tpr, mean_auc, sd_auc) over the seeds, with the
        TPR arrays defined on ROC_GRID.
    """
    tprs, aucs = [], []
    for prob in prob_list:
        fpr, tpr, _ = roc_curve(y, prob)
        tprs.append(np.interp(ROC_GRID, fpr, tpr))
        aucs.append(roc_auc_score(y, prob))
    tprs = np.vstack(tprs)
    tprs[:, 0] = 0.0
    return tprs.mean(0), tprs.std(0), float(np.mean(aucs)), float(np.std(aucs))


def mean_pr(y, prob_list):
    """Interpolates each seed's precision-recall curve onto a shared grid.

    Precision is interpolated against recall rather than the other way round,
    and each curve is reversed first because precision_recall_curve returns
    recall in decreasing order while numpy.interp needs it increasing.

    Args:
        y: Binary labels.
        prob_list: One out-of-fold probability vector per seed.

    Returns:
        tuple: (mean_precision, sd_precision, mean_ap, sd_ap) over the seeds,
        with the precision arrays defined on PR_GRID.
    """
    precs, aps = [], []
    for prob in prob_list:
        prec, rec, _ = precision_recall_curve(y, prob)
        precs.append(np.interp(PR_GRID, rec[::-1], prec[::-1]))
        aps.append(average_precision_score(y, prob))
    return (np.vstack(precs).mean(0), np.vstack(precs).std(0),
            float(np.mean(aps)), float(np.std(aps)))


def main():
    """Computes out-of-fold predictions and writes the six-panel figure."""
    args = parse_args()

    variants = {"base": None, "gen": RECOMMENDED_RB}
    prepared = {}
    for name, cols in variants.items():
        prepared[name] = prepare_mode(args.ba_table, "pooled", args.label_col,
                                      with_role_bridge=(cols is not None),
                                      verbose=(name == "base"),
                                      role_bridge_cols=cols)
    n_feat = {n: len(prepared[n][3]) for n in prepared}
    if n_feat["gen"] != n_feat["base"] + len(RECOMMENDED_RB):
        raise SystemExit(
            f"\nThe generalizable variant has {n_feat['gen']} features and base "
            f"has {n_feat['base']}; expected a difference of {len(RECOMMENDED_RB)}. "
            "Rebuild the table with build_ba_feat_table.py --role_bridge_csv.")
    print(f"Features: base {n_feat['base']} | generalizable {n_feat['gen']} "
          f"(+{len(RECOMMENDED_RB)} role_bridge)")

    ba, y = prepared["base"][0], prepared["base"][2]
    sequences = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(sequences,
                                        identity_threshold=args.identity_threshold)
    n_groups = len(np.unique(groups))
    print(f"Arms: {len(y)} | binders {int(y.sum())} | base rate {y.mean():.3f} | "
          f"groups {n_groups} at identity {args.identity_threshold}")

    jobs = [(n, s) for s in range(args.n_seeds) for n in variants]
    print(f"Computing {len(jobs)} out-of-fold prediction sets...")

    def one(name, seed):
        _, X, _, fc, fgc = prepared[name]
        return name, seed, oof_probabilities(X, y, groups, fc, fgc, seed)

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(one)(n, s) for n, s in jobs)
    probs = {n: [p for nm, _, p in sorted(results, key=lambda t: t[1]) if nm == n]
             for n in variants}

    # Per-seed metrics come from the subset sweep rather than being recomputed, so
    # a divergence between this figure and the reported numbers is impossible.
    per_seed = {m: pd.read_csv(f"{args.subset_dir}/rb_subsets_{m}_per_seed.csv")
                for m in ("pooled", "lcam", "lca3s")}
    for m, d in per_seed.items():
        missing = {"base", args.subset_name} - set(d["variant"])
        if missing:
            raise SystemExit(f"\n{args.subset_dir}/rb_subsets_{m}_per_seed.csv has "
                             f"no variant(s) {sorted(missing)}. Rerun "
                             "ba_rb_subsets.py, or pass --subset_name.")

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10), dpi=300,
                             constrained_layout=True)

    # ── A: ROC ────────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    for name, color, label in (
            ("base", COLOR_BASE, f"Base ({n_feat['base']} feat)"),
            ("gen", COLOR_GEN, f"+ role_bridge ({n_feat['gen']} feat)")):
        tpr, sd, auc, auc_sd = mean_roc(y, probs[name])
        ax.plot(ROC_GRID, tpr, color=color, lw=2,
                label=f"{label}\nAUC {auc:.3f} +/- {auc_sd:.3f}")
        ax.fill_between(ROC_GRID, tpr - sd, tpr + sd, color=color, alpha=0.15,
                        linewidth=0)
    ax.plot([0, 1], [0, 1], color="0.5", ls="--", lw=1, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           xlim=(0, 1), ylim=(0, 1),
           title=f"ROC, grouped out-of-fold\n(mean of {args.n_seeds} seeds, band = 1 SD)")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    # ── B: precision-recall ───────────────────────────────────────────────────
    ax = axes[0, 1]
    for name, color, label in (("base", COLOR_BASE, "Base"),
                               ("gen", COLOR_GEN, "+ role_bridge")):
        prec, sd, ap, ap_sd = mean_pr(y, probs[name])
        ax.plot(PR_GRID, prec, color=color, lw=2,
                label=f"{label}\nAP {ap:.3f} +/- {ap_sd:.3f}")
        ax.fill_between(PR_GRID, prec - sd, prec + sd, color=color, alpha=0.15,
                        linewidth=0)
    ax.axhline(y.mean(), color="0.5", ls="--", lw=1,
               label=f"Base rate {y.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall, grouped out-of-fold")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower left", fontsize=8)

    # ── C: confusion matrix at 0.5 ────────────────────────────────────────────
    ax = axes[0, 2]
    cms = np.array([confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
                    for p in probs["gen"]], dtype=float)
    cm = cms.mean(0)
    cm_sd = cms.std(0)
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap=CM_CMAP, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:.1f}\n+/- {cm_sd[i, j]:.1f}\n({frac:.0%})",
                    ha="center", va="center", fontsize=10,
                    color="white" if frac > 0.5 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["Pred nonbinder", "Pred binder"],
           yticklabels=["True nonbinder", "True binder"],
           title=f"Confusion matrix at p = 0.5\n(mean arm counts over {args.n_seeds} seeds)")
    ax.grid(False)

    # ── D: metric bars, base vs generalizable ─────────────────────────────────
    ax = axes[1, 0]
    d = per_seed["pooled"]
    x = np.arange(len(BAR_METRICS))
    w = 0.38
    for off, variant, color, label in ((-w / 2, "base", COLOR_BASE, "Base"),
                                       (w / 2, args.subset_name, COLOR_GEN,
                                        "+ role_bridge")):
        sub = d[d["variant"] == variant]
        mu = [sub[k].mean() for k, _ in BAR_METRICS]
        sd = [sub[k].std() for k, _ in BAR_METRICS]
        ax.bar(x + off, mu, w, yerr=sd, capsize=3, color=color, label=label,
               error_kw={"lw": 1})
    ax.axhline(y.mean(), color="0.5", ls="--", lw=1,
               label=f"Binder base rate {y.mean():.3f}")
    # Headroom above 1.0 so the legend cannot sit on top of the tallest bar.
    ax.set(xticks=x, xticklabels=[lab for _, lab in BAR_METRICS], ylim=(0, 1.22),
           yticks=np.arange(0, 1.01, 0.2), ylabel="Score",
           title=f"Pooled metrics, {N_SPLITS}-fold grouped CV\n"
                 f"(mean over {args.n_seeds} seeds, bars = 1 SD)")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, alpha=0.4, axis="y")
    ax.legend(fontsize=8, loc="upper center", ncol=3, framealpha=0.95)

    # ── E: per-ligand ROC AUC ─────────────────────────────────────────────────
    ax = axes[1, 1]
    modes = [("pooled", "Pooled\n(280 arms)"), ("lcam", "LCA\n(145 arms)"),
             ("lca3s", "LCA-3-S\n(135 arms)")]
    x = np.arange(len(modes))
    for off, variant, color, label in ((-w / 2, "base", COLOR_BASE, "Base"),
                                       (w / 2, args.subset_name, COLOR_GEN,
                                        "+ role_bridge")):
        mu, sd = [], []
        for m, _ in modes:
            sub = per_seed[m]
            s = sub[sub["variant"] == variant]["auc_oof"]
            mu.append(s.mean())
            sd.append(s.std())
        ax.bar(x + off, mu, w, yerr=sd, capsize=3, color=color, label=label,
               error_kw={"lw": 1})
    ax.set(xticks=x, xticklabels=[lab for _, lab in modes], ylim=(0.5, 1.0),
           ylabel="ROC AUC (pooled out-of-fold)",
           title="Per-ligand ranking performance")
    ax.grid(True, alpha=0.4, axis="y")
    ax.legend(fontsize=8, loc="lower right")

    # ── F: threshold sweep ────────────────────────────────────────────────────
    ax = axes[1, 2]
    ths = np.linspace(0.05, 0.95, 91)
    stack = np.vstack(probs["gen"])
    curves = {"Precision": [], "Recall": [], "F1": []}
    for t in ths:
        pr, rc, f1 = [], [], []
        for p in stack:
            pred = (p >= t).astype(int)
            tp = float(((pred == 1) & (y == 1)).sum())
            fp = float(((pred == 1) & (y == 0)).sum())
            fn = float(((pred == 0) & (y == 1)).sum())
            pr.append(tp / (tp + fp) if tp + fp else 0.0)
            rc.append(tp / (tp + fn) if tp + fn else 0.0)
            f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        curves["Precision"].append(np.mean(pr))
        curves["Recall"].append(np.mean(rc))
        curves["F1"].append(np.mean(f1))
    for (k, v), color in zip(curves.items(), ("#DC267F", "#FE6100", "#648FFF")):
        ax.plot(ths, v, color=color, lw=2, label=k)
    best = ths[int(np.argmax(curves["F1"]))]
    ax.axvline(0.5, color="0.5", ls="--", lw=1, label="Default 0.5")
    ax.axvline(best, color="0.2", ls=":", lw=1.5, label=f"Best F1 at {best:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", xlim=(0.05, 0.95),
           ylim=(0, 1),
           title="Threshold sweep, role_bridge model\n(mean over seeds)")
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8, loc="lower left", ncol=2, framealpha=0.95)

    fig.suptitle(
        f"PYR1 bile-acid binder classification, 280 arms, orientation-aware "
        f"role_bridge features ({args.subset_name})\n{N_SPLITS}-fold StratifiedGroupKFold, "
        f"{n_groups} sequence clusters at {args.identity_threshold} identity, "
        f"labels {args.label_col}, {args.n_seeds} seeds",
        fontsize=11)
    fig.savefig(args.out, dpi=300)
    print(f"\nSaved -> {args.out}")

    rows = []
    for m, _ in modes:
        for variant in ("base", args.subset_name):
            sub = per_seed[m][per_seed[m]["variant"] == variant]
            r = {"mode": m, "variant": variant}
            for k, _ in BAR_METRICS:
                r[k] = sub[k].mean()
                r[f"{k}_sd"] = sub[k].std()
            rows.append(r)
    out_csv = args.out.rsplit(".", 1)[0] + "_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
