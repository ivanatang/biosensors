#!/usr/bin/env python3
"""Compares the base and orientation-aware feature sets across many CV seeds.

A single grouped CV reports one number per feature set, but the fold layout is
itself random: the seed decides which sequence clusters land in which fold, and
that choice moves the score. A one-seed difference therefore cannot distinguish
"these features rank better" from "this layout happened to suit them".

This script repeats the whole cross-validation over n_seeds fold layouts and
pairs the two feature sets within each seed, so both models always face the
identical split. The reported statistic is the distribution of the paired
difference: how often orientation wins, by how much, and a Wilcoxon signed-rank
p-value on the 20 differences. Pairing is what removes fold luck; averaging two
independently-seeded runs would not.

Two AUC definitions are reported side by side because they disagreed on this
data, which is itself diagnostic:

    auc_fold   mean over folds where the metric is defined. A single-class fold
               makes ROC AUC undefined (LCA-3-S: 3 of 7 folds), so those folds
               are skipped rather than dropping the fold count, which keeps all
               modes at the same n_splits and comparable. Weights small folds
               equally, which exaggerates a difference when fold difficulty varies.
    auc_oof    one AUC over all out-of-fold probabilities ranked together. No
               single-class fold can undefine it, but it compares probabilities
               across folds that were produced by different models.

When the two disagree in sign, the comparison is unresolvable on this data and
neither number should be quoted as a result.

Usage:
    python ba_paired_seed_eval.py --mode lcam --n_seeds 20
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import roc_auc_score

from ba_retrain_eval import prepare_mode
from ml_utils import make_pipeline, SCORING, N_SPLITS
from seq_utils import sequence_similarity_groups

# Reported per seed for each feature set. auc_fold/auc_oof are computed here; the
# rest come from the shared SCORING dict so they match ba_retrain_eval.py.
THRESHOLD_METRICS = ["accuracy", "balanced_accuracy", "f1", "precision", "recall"]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_orient.csv")
    p.add_argument("--mode", default="lcam", choices=["lcam", "lca3s", "pooled"])
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20,
                   help="Number of fold layouts. Each is evaluated with both "
                        "feature sets on the identical split.")
    p.add_argument("--out_prefix", default=None)
    return p.parse_args()


def evaluate(X, y, groups, feature_cols, feature_group_cols, seed):
    """Cross-validates one feature set on one fold layout.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster id per row, held together across folds.
        feature_cols: Column names matching X's columns.
        feature_group_cols: Feature family mapping for the group-aware selector.
        seed: CV shuffle seed, which fixes the fold layout.

    Returns:
        dict: Metric name to value, including auc_fold, auc_oof, the threshold
        metrics, and auc_folds_used (how many folds the fold-wise AUC averaged).
    """
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    pipe = make_pipeline(feature_group_cols, feature_cols)
    res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=SCORING,
                         return_train_score=False)
    out = {}
    for m in THRESHOLD_METRICS:
        out[m] = float(np.nanmean(res[f"test_{m}"]))
    auc = res["test_roc_auc"]
    n_ok = int(np.isfinite(auc).sum())
    out["auc_fold"] = float(np.nanmean(auc)) if n_ok else np.nan
    out["auc_folds_used"] = n_ok
    # Refit over the same layout to get out-of-fold probabilities. cross_validate
    # does not expose them, so this is a second pass, not a cheaper reuse.
    prob = cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                             method="predict_proba")[:, 1]
    out["auc_oof"] = float(roc_auc_score(y, prob))
    return out


def paired_report(rows, metric):
    """Summarises the paired base-vs-orient difference for one metric.

    Args:
        rows: Long-format DataFrame with columns seed, variant, and the metric.
        metric: Metric column to summarise.

    Returns:
        dict: Summary with both means, the mean and SD of the paired difference,
        the win count, and a Wilcoxon signed-rank p-value (NaN when every paired
        difference is zero, where the test is undefined).
    """
    wide = rows.pivot(index="seed", columns="variant", values=metric)
    d = (wide["orient"] - wide["base"]).dropna()
    wins = int((d > 0).sum())
    ties = int((d == 0).sum())
    if len(d) == 0 or (d == 0).all():
        p = np.nan
    else:
        p = float(wilcoxon(d, zero_method="zsplit").pvalue)
    return {"metric": metric, "base": wide["base"].mean(),
            "orient": wide["orient"].mean(), "delta": d.mean(),
            "delta_sd": d.std(), "wins": wins, "ties": ties,
            "n_seeds": len(d), "wilcoxon_p": p}


def main():
    """Runs the paired multi-seed comparison and writes its summary."""
    args = parse_args()
    prefix = args.out_prefix or f"ba_paired_{args.mode}"

    # Both feature sets must see the same rows, labels and sequence clusters, so
    # the cohort is built once per variant and only the column set differs.
    prepared = {}
    for variant, with_rb in (("base", False), ("orient", True)):
        prepared[variant] = prepare_mode(args.ba_table, args.mode, args.label_col,
                                         with_rb, verbose=(variant == "base"))
    ba = prepared["base"][0]
    y = prepared["base"][2]
    n_feat = {v: len(prepared[v][3]) for v in prepared}
    print(f"Features: base {n_feat['base']} | orient {n_feat['orient']} "
          f"(+{n_feat['orient'] - n_feat['base']} role_bridge)")
    if n_feat["orient"] <= n_feat["base"]:
        raise SystemExit(
            "\nThe orient variant has no extra columns, so the comparison is "
            "vacuous. Rebuild the table with build_ba_feat_table.py "
            "--role_bridge_csv so the rb_* columns are present.")

    sequences = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(sequences,
                                        identity_threshold=args.identity_threshold)
    n_groups = len(np.unique(groups))
    print(f"Sequence-similarity groups: {n_groups} "
          f"(identity threshold {args.identity_threshold})")
    if n_groups == len(y):
        print("  WARNING: one group per arm, so the grouped CV is not actually "
              "grouped and these scores are leak-inflated.")

    records = []
    for seed in range(args.n_seeds):
        for variant in ("base", "orient"):
            _, X, _, feature_cols, feature_group_cols = prepared[variant]
            r = evaluate(X, y, groups, feature_cols, feature_group_cols, seed)
            r.update(seed=seed, variant=variant)
            records.append(r)
        a = records[-2]["auc_fold"]
        b = records[-1]["auc_fold"]
        print(f"  seed {seed:>2}  auc_fold base {a:.3f} -> orient {b:.3f} "
              f"({b - a:+.3f})")
    per_seed = pd.DataFrame(records)
    per_seed.to_csv(f"{prefix}_per_seed.csv", index=False)

    used = per_seed["auc_folds_used"].unique()
    if len(used) > 1 or used[0] != N_SPLITS:
        print(f"\nFolds contributing to auc_fold: {sorted(used)} of {N_SPLITS}. "
              "Fewer folds means a noisier fold-wise AUC.")

    summary = pd.DataFrame([paired_report(per_seed, m) for m in
                            ["auc_fold", "auc_oof"] + THRESHOLD_METRICS])
    summary.insert(0, "mode", args.mode)
    summary.to_csv(f"{prefix}_summary.csv", index=False)

    print(f"\n=== paired over {args.n_seeds} seeds, {N_SPLITS}-fold grouped CV ===")
    print(f"{'metric':<20}{'base':>8}{'orient':>9}{'delta':>9}"
          f"{'wins':>8}{'p':>10}")
    for _, r in summary.iterrows():
        p = "n/a" if not np.isfinite(r["wilcoxon_p"]) else f"{r['wilcoxon_p']:.2g}"
        w = f"{int(r['wins'])}/{int(r['n_seeds'])}"
        print(f"{r['metric']:<20}{r['base']:>8.3f}{r['orient']:>9.3f}"
              f"{r['delta']:>+9.3f}{w:>8}{p:>10}")
    print(f"\nSaved -> {prefix}_per_seed.csv")
    print(f"Saved -> {prefix}_summary.csv")


if __name__ == "__main__":
    main()
