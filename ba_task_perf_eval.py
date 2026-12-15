#!/usr/bin/env python3
"""Evaluates the generalizable model on each prediction task it is asked to do.

One model definition, four cohorts. The point is not a feature-set comparison
(ba_paired_seed_eval.py already did that) but a straight read of how the
retrained, orientation-aware model performs on each task, so every task uses the
same classifier, the same 7-fold StratifiedGroupKFold, the same 0.875 sequence
clustering and the same 20 fold layouts.

Tasks:
    lca95   The original 95-sequence LCA cohort (ngs_observed), the cohort the
            first PYR1 binder model was trained on. Its role_bridge values come
            from the archived PL-only trajectories, since the solvated runs were
            purged from scratch; see submit_role_features_arms.sh.
    lcam    LCA arms of the 280-arm bile-acid cohort, trained and predicted alone.
    lca3s   LCA-3-S arms of the same cohort, trained and predicted alone.
    pooled  Both ligands together, with is_lca3s as an extra feature.

Out-of-fold probabilities are kept per seed so curves and a threshold sweep can
be drawn from the same predictions the metrics come from, rather than from a
separate fit that could disagree with them.

Usage:
    python ba_task_perf_eval.py --ba_table ba_500ns_feat_table_280_orient.csv \
        --role95_csv role_features_test/role_features_per_arm_95.csv \
        --out_prefix analysis/ML/task_perf/ba_task_perf
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score

from ml_utils import N_SPLITS, SCORING, make_pipeline, ROLE_BRIDGE_COLS
from ba_retrain_eval import prepare_mode
from ba_paired_seed_eval import THRESHOLD_METRICS
from seq_utils import sequence_similarity_groups

TASKS = ["lca95", "lcam", "lca3s", "pooled"]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--role95_csv", default="role_features_test/role_features_per_arm_95.csv",
                   help="Per-arm role table for the 95-sequence cohort. Without it the "
                        "lca95 task is skipped rather than silently run on base features.")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--out_prefix", default="ba_task_perf")
    return p.parse_args()


def prepare_lca95(role95_csv: str, identity_threshold: float, rb_cols):
    """Builds the 95-sequence LCA cohort with the role_bridge family attached.

    load_baseline_df reproduces ML_classification.ipynb's merge exactly, giving
    the 106-column feature set the first model was trained on. The role columns
    are merged on top by sequence name.

    Args:
        role95_csv: Per-arm role feature table keyed by the cohort's seq names.
        identity_threshold: Sequence identity for the CV grouping.
        rb_cols: role_bridge columns to attach, named rb_*.

    Returns:
        tuple: (X, y, groups, feature_cols, feature_group_cols, dropped) - the
        last element lists role columns this cohort cannot supply at all, so
        callers can label the task with the family it actually ran on.

    Raises:
        SystemExit: If some but not all cohort rows lack a role column, since a
            NaN there would silently drop that arm's whole feature family.
    """
    from model_swap_eval import load_baseline_df
    df, feature_group_cols = load_baseline_df()
    feature_cols = [c for cols in feature_group_cols.values() for c in cols]

    rb = pd.read_csv(role95_csv)
    src = {c[len("rb_"):]: c for c in rb_cols}
    miss = [k for k in src if k not in rb.columns]
    if miss:
        raise SystemExit(f"{role95_csv} is missing column(s): {miss}")
    rb = rb[["key"] + list(src)].rename(columns=src)
    df = df.merge(rb, left_on="name", right_on="key", how="left").drop(columns=["key"])

    # A column that is NaN for every arm was never measurable for this cohort,
    # which is different from an arm having been skipped. The 95-sequence
    # trajectories were archived stripped of solvent, so the water-bridge
    # persistence columns have no frames to score, while the distance columns
    # do. Dropping those columns keeps the task runnable and reports what it
    # ran on; filling them with zero would assert a bridge that never formed.
    dropped = [c for c in rb_cols if df[c].isna().all()]
    kept = [c for c in rb_cols if c not in dropped]
    if dropped:
        print(f"  {len(dropped)} role column(s) unscorable for this cohort, dropped: "
              f"{dropped}")
    if not kept:
        raise SystemExit("No role_bridge column is scorable for this cohort, so the "
                         "task would silently become a base-feature run.")

    gap = int(df[kept].isna().any(axis=1).sum())
    if gap:
        raise SystemExit(
            f"{gap} of {len(df)} cohort arms have no role_bridge values. A gap here means "
            "the arm was never scored, not that the route never formed, so it must not be "
            "filled with zero; rerun the extractor for those arms instead.")

    feature_group_cols = dict(feature_group_cols)
    feature_group_cols["role_bridge"] = list(kept)
    feature_cols = feature_cols + list(kept)

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["Label"].to_numpy(dtype=int)
    groups = sequence_similarity_groups(df["Sequence"].astype(str).str.strip().tolist(),
                                        identity_threshold=identity_threshold)
    return X, y, groups, feature_cols, feature_group_cols, dropped


def evaluate(X, y, groups, feature_cols, feature_group_cols, seed):
    """Cross-validates the model on one fold layout and keeps its OOF probabilities.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster id per row, held together across folds.
        feature_cols: Column names matching X's columns.
        feature_group_cols: Feature family mapping for the group-aware selector.
        seed: CV shuffle seed, which fixes the fold layout.

    Returns:
        tuple: (metrics dict, out-of-fold probability array).
    """
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    pipe = make_pipeline(feature_group_cols, feature_cols)
    res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=SCORING)
    out = {m: float(np.nanmean(res[f"test_{m}"])) for m in THRESHOLD_METRICS}
    auc = res["test_roc_auc"]
    n_ok = int(np.isfinite(auc).sum())
    # A fold holding one class gives an undefined AUC. Averaging only the folds
    # where it is defined keeps the number comparable across tasks of different
    # size; auc_folds_used records how many that was.
    out["auc_fold"] = float(np.nanmean(auc)) if n_ok else np.nan
    out["auc_folds_used"] = n_ok
    prob = cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                             method="predict_proba")[:, 1]
    out["auc_oof"] = float(roc_auc_score(y, prob))
    out["ap_oof"] = float(average_precision_score(y, prob))
    return out, prob


def main():
    """Evaluates every requested task over n_seeds fold layouts and writes the tables."""
    args = parse_args()
    outdir = os.path.dirname(args.out_prefix)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    cohorts, rb_dropped = {}, {}
    for task in args.tasks:
        if task == "lca95":
            if not os.path.exists(args.role95_csv):
                print(f"skipping lca95: {args.role95_csv} not found")
                continue
            X, y, groups, fc, fgc, dropped = prepare_lca95(args.role95_csv,
                                                           args.identity_threshold,
                                                           ROLE_BRIDGE_COLS)
            rb_dropped[task] = dropped
        else:
            ba, X, y, fc, fgc = prepare_mode(args.ba_table, task, args.label_col,
                                             with_role_bridge=True, verbose=False)
            groups = sequence_similarity_groups(
                ba["Sequence"].astype(str).str.strip().tolist(),
                identity_threshold=args.identity_threshold)
        cohorts[task] = (X, y, groups, fc, fgc)
        print(f"{task:7s} arms {len(y):4d} | binders {int(y.sum()):3d} "
              f"| base rate {y.mean():.3f} | clusters {len(set(groups)):3d} "
              f"| features {len(fc)} | role_bridge {len(fgc['role_bridge'])}")

    rows, probs = [], []
    for task, (X, y, groups, fc, fgc) in cohorts.items():
        for seed in range(args.n_seeds):
            m, prob = evaluate(X, y, groups, fc, fgc, seed)
            rows.append(dict(task=task, seed=seed, n_arms=len(y),
                             n_binders=int(y.sum()), n_clusters=len(set(groups)),
                             n_features=len(fc),
                             n_role_bridge=len(fgc["role_bridge"]),
                             role_bridge_dropped=";".join(rb_dropped.get(task, [])),
                             **m))
            probs.append(pd.DataFrame(dict(task=task, seed=seed,
                                           row=np.arange(len(y)), y=y, prob=prob)))
        done = [r for r in rows if r["task"] == task]
        print(f"{task:7s} auc_oof {np.mean([r['auc_oof'] for r in done]):.4f} "
              f"+/- {np.std([r['auc_oof'] for r in done]):.4f}", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(f"{args.out_prefix}_per_seed.csv", index=False)
    pd.concat(probs).to_csv(f"{args.out_prefix}_oof.csv.gz", index=False)

    metrics = THRESHOLD_METRICS + ["auc_fold", "auc_oof", "ap_oof", "auc_folds_used"]
    summ = per_seed.groupby("task")[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    cohort = per_seed.groupby("task")[["n_arms", "n_binders", "n_clusters",
                                       "n_features", "n_role_bridge",
                                       "role_bridge_dropped"]].first()
    summ = cohort.join(summ).reindex([t for t in TASKS if t in cohorts])
    summ.to_csv(f"{args.out_prefix}_summary.csv")
    print()
    print(summ[["n_arms", "n_binders", "auc_oof_mean", "ap_oof_mean",
                "balanced_accuracy_mean", "recall_mean"]].round(4).to_string())
    print(f"\nwrote {args.out_prefix}_per_seed.csv, _oof.csv.gz, _summary.csv")


if __name__ == "__main__":
    main()
