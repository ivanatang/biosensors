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
    python ba_task_perf_eval.py --ba_table ba_500ns_feat_table_280_persist.csv \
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
    # _persist, not _orient: ROLE_BRIDGE_COLS gained rb_persist_both, which only
    # the persist table carries, so the old default raised a KeyError on any run
    # that did not pass --ba_table explicitly.
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--out_prefix", default="ba_task_perf")
    return p.parse_args()


def prepare_lca95(identity_threshold: float, rb_cols):
    """Builds the 95-sequence LCA cohort on bond-order-corrected features only.

    load_baseline_df reproduces ML_classification.ipynb's merge exactly and,
    since 2026-12-17, fills every feature value from the qfix re-run, so this
    task reports the corrected chemistry rather than the original RDKit
    bond-order error on the C24 carboxylic acid.

    The role_bridge family is deliberately NOT attached. Its only source for
    this cohort was role_features_per_arm_95.csv (deleted 2026-12-17),
    extracted from PL-only trajectories that exist solely under the pre-fix
    production directories (98 of them, against 0 under the qfix ones).
    Regenerating it would need qfix PL-only trajectories, which do not exist.
    Attaching those columns would
    put old-bond-order values beside corrected ones in the same row. These 95
    sequences are largely superseded by the 280-arm cohort, which carries the
    role family properly, so the family is dropped here rather than
    regenerated.

    Args:
        identity_threshold: Sequence identity for the CV grouping.
        rb_cols: role_bridge columns the other tasks use, reported as dropped.

    Returns:
        tuple: (X, y, groups, feature_cols, feature_group_cols, dropped) - the
        last element is every role column, so callers label the task with the
        family it actually ran on.
    """
    from model_swap_eval import load_baseline_df
    df, feature_group_cols = load_baseline_df()
    feature_cols = [c for cols in feature_group_cols.values() for c in cols]
    print(f"  role_bridge omitted for this cohort: no qfix-derived source "
          f"({len(rb_cols)} column(s))")

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["Label"].to_numpy(dtype=int)
    groups = sequence_similarity_groups(df["Sequence"].astype(str).str.strip().tolist(),
                                        identity_threshold=identity_threshold)
    return X, y, groups, feature_cols, feature_group_cols, list(rb_cols)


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
            X, y, groups, fc, fgc, dropped = prepare_lca95(args.identity_threshold,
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
              f"| features {len(fc)} | role_bridge {len(fgc.get('role_bridge', []))}")

    rows, probs = [], []
    for task, (X, y, groups, fc, fgc) in cohorts.items():
        for seed in range(args.n_seeds):
            m, prob = evaluate(X, y, groups, fc, fgc, seed)
            rows.append(dict(task=task, seed=seed, n_arms=len(y),
                             n_binders=int(y.sum()), n_clusters=len(set(groups)),
                             n_features=len(fc),
                             n_role_bridge=len(fgc.get("role_bridge", [])),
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
