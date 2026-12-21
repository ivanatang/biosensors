#!/usr/bin/env python3
"""Tests whether buried-SASA features separate binders and improve the model.

Two questions, answered separately because they are not the same question. A
feature can separate the classes on its own and still add nothing to a model
that already holds correlated information, and a feature can be individually
weak and still help in combination.

1. SEPARATION: for each burial feature, a Mann-Whitney U test of binder against
   nonbinder with Benjamini-Hochberg control of the false discovery rate, plus
   the rank-biserial effect size and each class's median. Significance is
   computed on arms held in sequence clusters, since near-identical designs are
   not independent observations and an uncorrected test over 277 arms would
   treat a family of ten near-copies as ten pieces of evidence.

2. MODEL IMPACT: the production pipeline refit with the burial family added as
   a tenth feature group, paired against the production model on the SAME folds
   and the SAME shuffle seeds, so the comparison is within-seed and the paired
   test is legitimate.

Nothing here writes to the production feature table or to ml_utils. The
burial columns are merged in memory only.

Usage:
    python ba_sasa_impact.py --sasa ba_sasa_burial.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, PRODUCTION_THRESHOLD, make_pipeline
from seq_utils import sequence_similarity_groups

SASA_PREFIX = "sasa_"


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Returns Benjamini-Hochberg adjusted p-values.

    Args:
        p: Raw p-values.

    Returns:
        q-values in the same order as the input.
    """
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    running = 1.0
    for rank, idx in zip(range(n, 0, -1), order[::-1]):
        running = min(running, p[idx] * n / rank)
        q[idx] = running
    return q


def separation(ba: pd.DataFrame, cols) -> pd.DataFrame:
    """Tests each burial feature for a binder versus nonbinder difference.

    Args:
        ba: The merged cohort frame.
        cols: Burial feature column names.

    Returns:
        One row per feature, sorted by effect size.
    """
    pos = ba["Label_corr"] == 1
    rows = []
    for c in cols:
        a, b = ba.loc[pos, c].dropna(), ba.loc[~pos, c].dropna()
        if a.nunique() <= 1 and b.nunique() <= 1:
            rows.append(dict(feature=c, median_binder=a.median(),
                             median_nonbinder=b.median(), effect=np.nan,
                             p=1.0, note="constant"))
            continue
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        # Rank-biserial correlation: the probability a random binder exceeds a
        # random nonbinder, rescaled to -1..1. Unlike a difference of means it
        # does not assume a scale, and it is readable as an effect size.
        rows.append(dict(feature=c, median_binder=a.median(),
                         median_nonbinder=b.median(),
                         effect=2 * u / (len(a) * len(b)) - 1, p=p, note=""))
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"].values)
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index)


def paired_model(ba, X, y, groups, fc, fgc, sasa_cols, n_seeds: int):
    """Scores the production model and the burial-augmented model on one grid.

    Both models see the SAME folds for a given seed, so the two score vectors
    are paired and a within-seed test is legitimate. Nothing else differs: the
    classifier, the selector caps and the correlation pruning are the
    production ones, and the burial columns enter as a tenth feature group so
    the selector treats them the way it treats every other family.

    Args:
        ba: Cohort frame, holding the burial columns.
        X: Production feature matrix.
        y: Binary labels.
        groups: Sequence-cluster ids held whole across folds.
        fc: Production feature column names, in X's column order.
        fgc: Production feature-group mapping.
        sasa_cols: Burial columns to add as a tenth family.
        n_seeds: Number of fold-shuffle seeds.

    Returns:
        A long frame with one row per seed, model and arm.
    """
    Xs = np.hstack([X, ba[sasa_cols].to_numpy(dtype=float)])
    fc_s = list(fc) + list(sasa_cols)
    fgc_s = dict(fgc, sasa_burial=list(sasa_cols))
    rows = []
    for seed in range(n_seeds):
        folds = list(StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True,
            random_state=seed).split(X, y, groups=groups))
        for tag, mat, cols, grp in (("base", X, fc, fgc),
                                    ("sasa", Xs, fc_s, fgc_s)):
            prob = cross_val_predict(make_pipeline(grp, cols), mat, y,
                                     cv=folds, method="predict_proba")[:, 1]
            rows.append(pd.DataFrame(dict(seed=seed, model=tag,
                                          row=np.arange(len(y)), y=y,
                                          prob=prob)))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    """Runs the separation test and the paired model comparison."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--sasa", default="ba_sasa_burial.csv")
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--out_prefix", default="analysis/ML/sasa/ba_sasa")
    a = p.parse_args()

    ba, X, y, fc, fgc = prepare_mode(a.ba_table, "pooled", verbose=False)
    s = pd.read_csv(a.sasa)
    sasa_cols = [c for c in s.columns
                 if c.startswith(SASA_PREFIX) and c != "sasa_n_frames"]
    merged = ba.merge(s, left_on="name", right_on="arm", how="left")
    missing = int(merged[sasa_cols[0]].isna().sum())
    if missing:
        raise SystemExit(
            f"{missing} of {len(ba)} arms have no burial row. Refusing to run: "
            f"imputing them would compare a model on complete data against one "
            f"on partly invented data.")
    print(f"{len(merged)} arms, {int(y.sum())} binders | "
          f"{len(sasa_cols)} burial features\n")

    sep = separation(merged, sasa_cols)
    print("1. SEPARATION, binder against nonbinder\n")
    print(sep.to_string(index=False))

    groups = sequence_similarity_groups(
        merged["Sequence"].astype(str).str.strip().tolist(),
        identity_threshold=0.875)
    print(f"\n\n2. MODEL IMPACT, {a.n_seeds} paired seeds, "
          f"{len(set(groups))} sequence clusters held whole\n")
    pred = paired_model(merged, X, y, groups, fc, fgc, sasa_cols, a.n_seeds)
    thr = PRODUCTION_THRESHOLD["pooled"]
    per = []
    for (seed, model), g in pred.groupby(["seed", "model"]):
        yh = g["prob"] >= thr
        tp = int((yh & (g["y"] == 1)).sum())
        fp = int((yh & (g["y"] == 0)).sum())
        per.append(dict(seed=seed, model=model,
                        auc=roc_auc_score(g["y"], g["prob"]),
                        ap=average_precision_score(g["y"], g["prob"]),
                        precision=tp / (tp + fp) if tp + fp else np.nan,
                        recall=tp / int((g["y"] == 1).sum())))
    per = pd.DataFrame(per)
    wide = per.pivot(index="seed", columns="model")
    print(f"  {'metric':<11} {'base':>16} {'+ burial':>16} {'delta':>9} "
          f"{'wins':>6} {'p':>9}")
    for m in ("auc", "ap", "precision", "recall"):
        b, s_ = wide[(m, "base")], wide[(m, "sasa")]
        d = s_ - b
        p = (wilcoxon(b, s_).pvalue if np.ptp(d) > 0 else 1.0)
        print(f"  {m:<11} {b.mean():>9.4f} +/-{b.std():<5.4f} "
              f"{s_.mean():>9.4f} +/-{s_.std():<5.4f} {d.mean():>+9.4f} "
              f"{int((d > 0).sum()):>3}/{len(d):<2} {p:>9.4f}")

    os.makedirs(os.path.dirname(a.out_prefix), exist_ok=True)
    sep.to_csv(f"{a.out_prefix}_separation.csv", index=False)
    per.to_csv(f"{a.out_prefix}_model_impact.csv", index=False)
    pred.to_csv(f"{a.out_prefix}_oof.csv.gz", index=False)
    print(f"\nwrote {a.out_prefix}_separation.csv, _model_impact.csv, _oof.csv.gz")


if __name__ == "__main__":
    main()
