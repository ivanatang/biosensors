#!/usr/bin/env python3
"""Tests whether the binder/nonbinder feature set can predict EC50 instead.

Scope, which is narrower than it looks. EC50 exists only for arms that bind:
all 87 of the cohort's binders have one and none of the 193 nonbinders do, so
this is not a replacement for the classifier. It answers a different and
strictly conditional question, "given that this arm binds, how tightly", on a
third of the cohort.

Target is log10(EC50 in nM). EC50 spans 3.4 to 1869 nM here, and the assay's
own replicate error is multiplicative, so a model fit on raw nM would be
dominated by the handful of weak binders. Replicates combine as a geometric
mean for the same reason.

The features, the 0.875 sequence clustering and the fold count are the
classifier's. Two things cannot carry over. StratifiedGroupKFold needs classes,
so grouping is GroupKFold, which keeps sequence clusters whole but cannot
balance the target across folds. And the selector's top-k scorer is
|AUC - 0.5|, which is meaningless for a continuous target, so it is swapped for
|Spearman rho| (see ml_utils._feature_score_regression).

Usage:
    python ba_ec50_regression.py --ba_table ba_500ns_feat_table_280_persist.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score

from ba_retrain_eval import prepare_mode
from ml_utils import (N_SPLITS, RANDOM_STATE, _feature_score_regression,
                      make_pipeline, sequence_similarity_groups)

CROSSWALK = "orig_data/md_arm_set_20261120.csv"
EC50_RECORDS = "orig_data/LCA_LCA3S_20261120/daily_clonal_records.csv"


def load_ec50() -> pd.DataFrame:
    """Reads the daily assay records and collapses replicates per arm.

    Returns:
        DataFrame with sequence_id, ligand, ec50_nM (geometric mean over
        replicates), n_rep, and log_sd (within-arm SD of log10 EC50).
    """
    e = pd.read_csv(EC50_RECORDS)
    e = e[e["reported_daily_EC50_nM"].notna()]
    return (e.groupby(["sequence_id", "ligand"])
             .agg(ec50_nM=("reported_daily_EC50_nM",
                           lambda s: float(np.exp(np.log(s).mean()))),
                  n_rep=("reported_daily_EC50_nM", "size"),
                  log_sd=("reported_daily_EC50_nM",
                          lambda s: float(np.log10(s).std(ddof=1))))
             .reset_index())


def attach_ec50(ba: pd.DataFrame) -> pd.DataFrame:
    """Joins EC50 onto a prepared cohort frame.

    The assay table keys on sequence_id (BA_PYR1_0004) while the feature table
    keys on an arm name (lca3s_0004_binder), and the numeric parts do not
    always correspond, so the join goes through the delivery crosswalk on the
    full protein sequence plus ligand, which is 1:1 against the 280 arms.

    Args:
        ba: Cohort frame from prepare_mode, carrying Sequence and Ligand.

    Returns:
        The frame with sequence_id, ec50_nM, n_rep and log_sd added.

    Raises:
        SystemExit: If the crosswalk does not cover every arm, which would
            silently drop arms from the regression rather than fail.
    """
    xw = (pd.read_csv(CROSSWALK)[["sequence_id", "ligand", "protein_sequence"]]
            .drop_duplicates())
    out = ba.merge(xw, left_on=["Sequence", "Ligand"],
                   right_on=["protein_sequence", "ligand"], how="left")
    if len(out) != len(ba) or out["sequence_id"].isna().any():
        raise SystemExit(f"crosswalk matched {out['sequence_id'].notna().sum()} "
                         f"of {len(ba)} arms; refusing to regress on a subset "
                         f"chosen by a join failure")
    return out.merge(load_ec50(), on=["sequence_id", "ligand"], how="left")


def noise_ceiling(log_sd: np.ndarray, y: np.ndarray) -> float:
    """Estimates the largest R-squared the assay's own error allows.

    Args:
        log_sd: Within-arm SD of log10 EC50, one per arm, NaN where a single
            replicate makes it undefined.
        y: Target values, log10 EC50.

    Returns:
        1 - (mean within-arm variance / between-arm variance). A model cannot
        beat this without fitting replicate noise.
    """
    w = np.nanmean(log_sd ** 2)
    return float(1.0 - w / np.var(y, ddof=1))


def evaluate(X, y, groups, feature_cols, feature_group_cols, seed: int) -> dict:
    """Runs one grouped CV pass and scores the out-of-fold predictions.

    R-squared is computed on the pooled out-of-fold vector rather than averaged
    per fold. A per-fold R-squared is unstable when a fold holds few arms and
    they happen to span a narrow EC50 range, because the denominator is that
    fold's own variance.

    Args:
        X: Feature matrix.
        y: Target, log10 EC50.
        groups: Sequence-cluster id per arm.
        feature_cols: Feature names.
        feature_group_cols: Family to column mapping.
        seed: Fold-shuffle seed.

    Returns:
        Metrics dict, plus the out-of-fold predictions under "pred".
    """
    cv = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups=groups):
        rf = RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE,
                                   n_jobs=1)
        pipe = make_pipeline(feature_group_cols, feature_cols, clf=rf,
                             score_func=_feature_score_regression)
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict(X[te])
    return dict(seed=seed,
                r2=r2_score(y, oof),
                spearman=float(spearmanr(y, oof).statistic),
                pearson=float(pearsonr(y, oof)[0]),
                mae_log10=float(mean_absolute_error(y, oof)),
                rmse_log10=float(np.sqrt(np.mean((y - oof) ** 2))),
                fold_err_x=float(10 ** mean_absolute_error(y, oof)),
                pred=oof)


def baselines(X, y, groups, lig, seed: int) -> dict:
    """Scores two reference predictors on the same folds as the model.

    Without these, a pooled R-squared is unreadable. LCA and LCA-3-S binders
    sit about 0.8 log units apart, so simply knowing which ligand an arm
    carries already explains much of the pooled variance, and none of that is
    the MD features' doing. The shuffled control is the other direction: it
    checks that grouped folds are not leaking, since a positive R-squared
    there would mean sequence clusters are not actually being held out.

    Args:
        X: Feature matrix, unused but kept so the signature matches evaluate.
        y: Target, log10 EC50.
        groups: Sequence-cluster id per arm.
        lig: Ligand label per arm.
        seed: Fold-shuffle seed.

    Returns:
        Dict with r2_ligand_only and r2_shuffled.
    """
    cv = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    lig = np.asarray(lig)
    oof_lig, oof_shuf = np.zeros(len(y)), np.zeros(len(y))
    rng = np.random.default_rng(seed)
    y_shuf = y.copy()
    rng.shuffle(y_shuf)
    for tr, te in cv.split(X, y, groups=groups):
        # Predict each held-out arm with its own ligand's training-fold mean,
        # falling back to the overall mean when that ligand is absent.
        for l in np.unique(lig[te]):
            m = y[tr][lig[tr] == l]
            oof_lig[te[lig[te] == l]] = m.mean() if len(m) else y[tr].mean()
        oof_shuf[te] = y_shuf[tr].mean()
    return dict(r2_ligand_only=r2_score(y, oof_lig),
                r2_shuffled=r2_score(y, oof_shuf))


def main():
    """Scores the feature set as an EC50 regressor across modes and seeds."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--out_prefix", default="analysis/ML/ec50_reg/ba_ec50_reg")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    rows, preds = [], []
    for mode in ["pooled", "lcam", "lca3s"]:
        # The binary label prepare_mode returns is discarded: every arm kept
        # below has Label_corr == 1, so it carries no information here.
        ba, X, _label, fc, fgc = prepare_mode(args.ba_table, mode, verbose=False)
        ba = attach_ec50(ba)
        keep = ba["ec50_nM"].notna().values
        Xk = np.asarray(X)[keep]
        bak = ba[keep].reset_index(drop=True)
        y = np.log10(bak["ec50_nM"].values)
        groups = sequence_similarity_groups(
            bak["Sequence"].astype(str).str.strip().tolist(), 0.875)
        ceil = noise_ceiling(bak["log_sd"].values, y)
        print(f"\n{mode}: {len(y)} arms with EC50, {len(set(groups))} clusters, "
              f"{len(fc)} features\n  log10 EC50 mean {y.mean():.2f} sd "
              f"{y.std(ddof=1):.2f}, range {10 ** y.min():.1f} to "
              f"{10 ** y.max():.0f} nM\n  assay-noise ceiling on R2: {ceil:.3f}",
              flush=True)

        for seed in range(args.n_seeds):
            m = evaluate(Xk, y, groups, fc, fgc, seed)
            m.update(baselines(Xk, y, groups, bak["Ligand"].values, seed))
            preds.append(pd.DataFrame(dict(mode=mode, seed=seed,
                                           arm=bak["name"], y=y,
                                           pred=m.pop("pred"))))
            rows.append(dict(mode=mode, n_arms=len(y),
                             n_clusters=len(set(groups)), n_features=len(fc),
                             noise_ceiling_r2=ceil, **m))
        d = pd.DataFrame([r for r in rows if r["mode"] == mode])
        print(f"  R2 {d.r2.mean():+.3f} +/- {d.r2.std():.3f} | "
              f"Spearman {d.spearman.mean():.3f} | "
              f"median error {10 ** d.mae_log10.mean():.2f}-fold\n"
              f"  baselines: ligand-only R2 {d.r2_ligand_only.mean():+.3f}, "
              f"shuffled R2 {d.r2_shuffled.mean():+.3f}", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(f"{args.out_prefix}_per_seed.csv", index=False)
    pd.concat(preds).to_csv(f"{args.out_prefix}_oof.csv", index=False)
    metrics = ["r2", "spearman", "pearson", "mae_log10", "rmse_log10",
               "fold_err_x", "r2_ligand_only", "r2_shuffled"]
    summ = per_seed.groupby("mode")[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.join(per_seed.groupby("mode")[["n_arms", "n_clusters",
                                               "n_features",
                                               "noise_ceiling_r2"]].first())
    summ.to_csv(f"{args.out_prefix}_summary.csv")
    print("\n" + summ.round(4).to_string())


if __name__ == "__main__":
    main()
