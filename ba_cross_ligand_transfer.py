#!/usr/bin/env python3
"""Measures what a feature family costs when the model is asked for a new ligand.

CDCA has no labels, so the only available rehearsal is to train on one bile acid
and predict the other. Sequence clusters are held out at the same time as the
ligand, because 63 designs in this cohort carry both ligand arms and a model that
saw a design's LCA arm would otherwise be scored on its LCA-3-S arm.

Each variant drops families by how much ligand chemistry they need, so the result
says whether trimming to the ligand-agnostic families helps transfer or costs it.
A same-ligand arm of the same split isolates the price of the ligand switch from
the price of the sequence switch.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, RANDOM_STATE, make_pipeline
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_orient.csv"
SEEDS = [0, 1, 2, 3, 4]

# Families grouped by what they need to know about the ligand. "protein" families
# never touch a ligand atom; "whole" families use every heavy atom without caring
# which is which; "chemistry" families derive their atom roles from the bond graph,
# so they already cover CDCA; "named" families resolve atoms by identity and need
# a hand-written pattern per ligand.
PROTEIN = ["hydration_pocket", "gate_latch_rmsd", "rmsf"]
WHOLE = ["dw_pocket", "contact_type"]
CHEMISTRY = ["core_tail_delta", "salt_bridge", "role_bridge"]
NAMED = ["water_bridge"]

VARIANTS = {
    "all": PROTEIN + WHOLE + CHEMISTRY + NAMED,
    "drop_named": PROTEIN + WHOLE + CHEMISTRY,
    "drop_named_delta": PROTEIN + WHOLE + ["salt_bridge", "role_bridge"],
    "protein_only": PROTEIN,
    "role_bridge_only": ["role_bridge"],
}


def rf(seed):
    """Returns the project's forest with a given random state."""
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
    )


def run(Xf, cols, fam_cols, y, lig, clusters, src, dst, seed):
    """Scores one train-ligand to test-ligand direction on cluster-disjoint folds.

    Args:
        Xf: Feature matrix restricted to the variant's columns.
        cols: Column names matching Xf.
        fam_cols: Feature-group mapping restricted to the variant.
        y: Binary labels.
        lig: Per-arm ligand tag.
        clusters: Per-arm sequence-similarity cluster id.
        src: Ligand to train on.
        dst: Ligand to predict.
        seed: Fold shuffle and forest seed.

    Returns:
        Pooled out-of-fold ROC AUC over the arms of dst, or nan if a fold layout
        left either side without both classes.
    """
    uniq = np.unique(clusters)
    prob = np.full(len(y), np.nan)
    for tr_c, te_c in KFold(N_SPLITS, shuffle=True, random_state=seed).split(uniq):
        tr = (lig == src) & np.isin(clusters, uniq[tr_c])
        te = (lig == dst) & np.isin(clusters, uniq[te_c])
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(fam_cols, cols, clf=rf(seed)).fit(Xf[tr], y[tr])
        prob[te] = pipe.predict_proba(Xf[te])[:, 1]
    m = ~np.isnan(prob)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return roc_auc_score(y[m], prob[m])


def main():
    """Runs every variant over every train/test ligand direction."""
    ba, X, y, feat_cols, fgc = prepare_mode(TABLE, "pooled", label_col="Label_corr")
    seqs = ba["Sequence"].astype(str).str.strip().tolist()
    clusters = sequence_similarity_groups(seqs, identity_threshold=0.875)
    lig = ba["Ligand"].to_numpy()
    idx = {c: i for i, c in enumerate(feat_cols)}

    print(f"{len(y)} arms | {len(set(clusters))} clusters | "
          f"LCA {int((lig == 'LCAM').sum())} | LCA-3-S {int((lig == 'LCA3S').sum())}")
    print("is_lca3s is excluded throughout: it is constant when training on one "
          "ligand, and undefined for a third.\n")

    directions = [("LCAM", "LCAM"), ("LCA3S", "LCA3S"),
                  ("LCAM", "LCA3S"), ("LCA3S", "LCAM")]
    rows = []
    for name, fams in VARIANTS.items():
        cols = [c for f in fams for c in fgc[f] if c in idx]
        Xf = X[:, [idx[c] for c in cols]]
        fam_cols = {f: [c for c in fgc[f] if c in idx] for f in fams}
        rec = {"variant": name, "n_features": len(cols)}
        for src, dst in directions:
            vals = [run(Xf, cols, fam_cols, y, lig, clusters, src, dst, s)
                    for s in SEEDS]
            rec[f"{src}->{dst}"] = np.nanmean(vals)
            rec[f"{src}->{dst}_sd"] = np.nanstd(vals)
        rec["cross_mean"] = np.mean([rec["LCAM->LCA3S"], rec["LCA3S->LCAM"]])
        rec["same_mean"] = np.mean([rec["LCAM->LCAM"], rec["LCA3S->LCA3S"]])
        rows.append(rec)
        print(f"{name:<18} n={rec['n_features']:>3}  "
              f"same-ligand {rec['same_mean']:.3f}  "
              f"cross-ligand {rec['cross_mean']:.3f}  "
              f"(LCA->3S {rec['LCAM->LCA3S']:.3f}, 3S->LCA {rec['LCA3S->LCAM']:.3f})")

    pd.DataFrame(rows).to_csv("analysis/ML/ba_cross_ligand_transfer.csv", index=False)
    print("\nwrote analysis/ML/ba_cross_ligand_transfer.csv")


if __name__ == "__main__":
    main()
