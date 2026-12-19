#!/usr/bin/env python3
"""Measures how much the random forest's hyperparameters matter before shipping.

The production model has never had a hyperparameter search run against it: it
uses 500 trees, max_features="sqrt" and class_weight="balanced" with no depth
or leaf-size limit. This script asks whether that costs anything measurable,
by scoring a handful of alternative configurations against the production one
on the same folds and the same seeds.

The comparison is deliberately paired. Every configuration sees an identical
StratifiedGroupKFold layout for a given seed, so a difference between two
configurations is not confounded with how the clusters happened to split. The
reported p-value is a Wilcoxon signed-rank test over seeds.

Scores come from out-of-fold probabilities (cross_val_predict) rather than
cross_validate, which halves the number of fits and leaves the probabilities
available for the threshold analysis. Note that picking the winner here and
then quoting its score would be optimistic: the selection would have used the
same folds as the evaluation. This script is meant to answer "is there enough
headroom to justify a nested search", not to choose a final configuration.

Usage:
    python ba_hyperparam_sweep.py --n_seeds 10
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, make_pipeline
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_persist.csv"
OUTDIR = "analysis/ML/hyperparam"

# Each entry is a deviation from the production forest in one axis, so a win
# can be attributed. "production" must stay first: it is the paired baseline.
CONFIGS = {
    "production":        dict(),
    "leaf3":             dict(min_samples_leaf=3),
    "leaf5":             dict(min_samples_leaf=5),
    "depth6":            dict(max_depth=6),
    "mtry_0.25":         dict(max_features=0.25),
    "mtry_0.50":         dict(max_features=0.50),
    "trees2000":         dict(n_estimators=2000),
    "balanced_subsample": dict(class_weight="balanced_subsample"),
    "extratrees":        dict(_extra=True),
}


def build_clf(overrides: dict, seed: int):
    """Builds one classifier for the sweep.

    Args:
        overrides: Keyword overrides on the production settings. The private
            key "_extra" swaps RandomForest for ExtraTrees instead of setting
            a parameter.
        seed: Passed through as random_state so a configuration is not judged
            on a single tree-bootstrap draw.

    Returns:
        sklearn.base.BaseEstimator: Unfitted classifier.
    """
    kw = dict(n_estimators=500, max_features="sqrt",
              class_weight="balanced", random_state=seed)
    ov = dict(overrides)
    extra = ov.pop("_extra", False)
    kw.update(ov)
    return (ExtraTreesClassifier if extra else RandomForestClassifier)(**kw)


def score_config(name: str, overrides: dict, mode: str, n_seeds: int) -> pd.DataFrame:
    """Scores one configuration across seeds on one task.

    Args:
        name: Configuration label.
        overrides: Keyword overrides, as in CONFIGS.
        mode: Cohort mode passed to prepare_mode ("pooled", "lcam", "lca3s").
        n_seeds: Number of CV shuffle seeds.

    Returns:
        pandas.DataFrame: One row per seed, with auc, ap and f1.
    """
    # prepare_mode returns (ba, X, y, feature_cols, feature_group_cols) and does
    # not build CV groups, so the cluster ids are derived here exactly as
    # ba_task_perf_eval does, keeping the fold layout identical to the figure's.
    ba, X, y, fcols, fgc = prepare_mode(TABLE, mode, verbose=False)
    groups = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(), identity_threshold=0.875)
    rows = []
    for seed in range(n_seeds):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        pipe = make_pipeline(fgc, fcols, clf=build_clf(overrides, seed))
        prob = cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                                 method="predict_proba")[:, 1]
        rows.append(dict(config=name, mode=mode, seed=seed,
                         auc=roc_auc_score(y, prob),
                         ap=average_precision_score(y, prob),
                         f1=f1_score(y, (prob >= 0.5).astype(int))))
        np.save(os.path.join(OUTDIR, f"prob_{mode}_{name}_{seed}.npy"), prob)
    return pd.DataFrame(rows)


def main():
    """Runs the sweep and writes per-seed scores plus a paired comparison."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--modes", nargs="+", default=["pooled", "lcam"])
    args = p.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    frames = []
    for mode in args.modes:
        for name, ov in CONFIGS.items():
            frames.append(score_config(name, ov, mode, args.n_seeds))
            print(f"[done] {mode:7} {name}", flush=True)
    per_seed = pd.concat(frames, ignore_index=True)
    per_seed.to_csv(f"{OUTDIR}/ba_hyperparam_per_seed.csv", index=False)

    out = []
    for mode in args.modes:
        sub = per_seed[per_seed["mode"] == mode]
        base = sub[sub.config == "production"].set_index("seed")
        for name in CONFIGS:
            if name == "production":
                continue
            cur = sub[sub.config == name].set_index("seed")
            row = dict(mode=mode, config=name)
            for m in ("auc", "ap", "f1"):
                d = cur[m] - base[m]
                row[f"d_{m}"] = d.mean()
                row[f"wins_{m}"] = int((d > 0).sum())
                # All-zero differences make Wilcoxon undefined, which happens
                # when a config is numerically identical to production.
                row[f"p_{m}"] = (wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0)
            out.append(row)
    cmp = pd.DataFrame(out)
    cmp.to_csv(f"{OUTDIR}/ba_hyperparam_compare.csv", index=False)

    for mode in args.modes:
        print(f"\n=== {mode} (n={args.n_seeds} seeds, paired vs production) ===")
        b = per_seed[(per_seed["mode"] == mode) & (per_seed.config == "production")]
        print(f"production: auc {b.auc.mean():.4f}  ap {b.ap.mean():.4f}  f1 {b.f1.mean():.4f}")
        c = cmp[cmp["mode"] == mode]
        print(c[["config", "d_auc", "wins_auc", "p_auc", "d_ap", "d_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
