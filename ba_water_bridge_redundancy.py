#!/usr/bin/env python3
"""Asks whether the legacy water_bridge columns carry information found elsewhere.

A near-zero permutation importance has two very different causes: the family may
hold real signal that other families also hold, or it may hold no signal at all.
Shuffling it costs nothing either way, so that measurement cannot tell them apart.

Three tests here can. Univariate separation says whether the columns track the
label on their own. A five-feature model says what they are worth with nothing to
lean on. Regressing each column on the other families says whether its values are
recoverable from them, which is the literal form of the question: if another group
can reconstruct the column, the information is present there too.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, RANDOM_STATE, make_pipeline
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_orient.csv"
SEEDS = [0, 1, 2]


def grouped_auc(X, cols, fam, y, groups, seed):
    """Returns pooled out-of-fold AUC for a feature subset on grouped folds."""
    p = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        clf = RandomForestClassifier(
            n_estimators=500, max_features="sqrt",
            class_weight="balanced", random_state=seed)
        p[te] = make_pipeline(fam, cols, clf=clf).fit(X[tr], y[tr]) \
            .predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def grouped_r2(Xsrc, target, groups, seed):
    """Returns out-of-fold R-squared for reconstructing target from Xsrc.

    Computed on held-out groups so a high value means the column is genuinely
    recoverable rather than memorized.
    """
    pred = np.zeros(len(target))
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(Xsrc, target, groups):
        reg = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
        pred[te] = reg.fit(Xsrc[tr], target[tr]).predict(Xsrc[te])
    ss_res = float(((target - pred) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def main():
    """Runs the three tests and writes the per-column table."""
    ba, X, y, feat_cols, fgc = prepare_mode(TABLE, "pooled", label_col="Label_corr")
    groups = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(), identity_threshold=0.875)
    lig = ba["Ligand"].to_numpy()
    idx = {c: i for i, c in enumerate(feat_cols)}
    wb = [c for c in fgc["water_bridge"] if c in idx]
    others = {f: [c for c in v if c in idx]
              for f, v in fgc.items() if f != "water_bridge"}

    print(f"water_bridge columns ({len(wb)}): {wb}\n")

    print("=== 1. does each column separate binders on its own? ===")
    print("    (ROC AUC of the raw column; 0.5 is no information)")
    for c in wb:
        v = X[:, idx[c]]
        a_all = roc_auc_score(y, v)
        a_l = roc_auc_score(y[lig == "LCAM"], v[lig == "LCAM"])
        a_s = roc_auc_score(y[lig == "LCA3S"], v[lig == "LCA3S"])
        print(f"  {c:<32} pooled {a_all:.3f}   LCA {a_l:.3f}   LCA-3-S {a_s:.3f}")

    print("\n=== 2. what is the family worth as a model on its own? ===")
    wbX = X[:, [idx[c] for c in wb]]
    a = [grouped_auc(wbX, wb, {"water_bridge": wb}, y, groups, s) for s in SEEDS]
    print(f"  water_bridge only ({len(wb)} features): AUC "
          f"{np.mean(a):.3f} +/- {np.std(a):.3f}")
    rb = others["role_bridge"]
    a2 = [grouped_auc(X[:, [idx[c] for c in rb]], rb, {"role_bridge": rb},
                      y, groups, s) for s in SEEDS]
    print(f"  role_bridge only ({len(rb)} features):  AUC "
          f"{np.mean(a2):.3f} +/- {np.std(a2):.3f}")

    print("\n=== 3. can other families reconstruct each column? ===")
    print("    (out-of-fold R-squared on held-out sequence clusters)")
    all_other = [c for v in others.values() for c in v]
    Xall = X[:, [idx[c] for c in all_other]]
    rows = []
    for c in wb:
        t = X[:, idx[c]]
        r2_all = np.mean([grouped_r2(Xall, t, groups, s) for s in SEEDS])
        per = {}
        for f, v in others.items():
            if not v:
                continue
            per[f] = np.mean([grouped_r2(X[:, [idx[q] for q in v]], t, groups, s)
                              for s in SEEDS])
        best = max(per, key=per.get)
        print(f"  {c:<32} all others R2 {r2_all:+.3f}   "
              f"best single family: {best} ({per[best]:+.3f})")
        rows.append({"column": c, "r2_all_other_families": r2_all,
                     "best_family": best, "r2_best_family": per[best],
                     **{f"r2_{f}": p for f, p in per.items()}})

    pd.DataFrame(rows).to_csv(
        "analysis/ML/ba_water_bridge_redundancy.csv", index=False)
    print("\nwrote analysis/ML/ba_water_bridge_redundancy.csv")


if __name__ == "__main__":
    main()
