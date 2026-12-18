#!/usr/bin/env python3
"""Measures what a feature family costs when the model is asked for a new ligand.

No third ligand has labels, so the only available rehearsal is to train on one
bile acid and predict the other. Sequence clusters are held out at the same time
as the ligand, because 63 designs in this cohort carry both ligand arms and a
model that saw a design's LCA arm would otherwise be scored on its LCA-3-S arm.

Each variant keeps only the families that a given target ligand can actually
supply, so the result is an upper bound on what that target could score. The
variants are cut by what PZQ and TETRAC break, not by what CDCA breaks: CDCA is
a bile acid and supplies every family, while PZQ (neutral, two separate ring
systems, no side chain) and TETRAC (aromatic, iodinated) do not. A same-ligand
arm of the same split isolates the price of the ligand switch from the price of
the sequence switch.

This is a rehearsal with a known weakness: LCA and LCA-3-S differ by one
sulfate on an identical scaffold, so a number here bounds what a ligand at
Tanimoto 0.08 to 0.12 from the training pair could do, and does not predict it.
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

TABLE = "ba_500ns_feat_table_280_persist.csv"
SEEDS = list(range(10))

# Families grouped by what a new ligand has to supply for them to be computable.
#   PROTEIN  never touches a ligand atom, so any ligand supplies it.
#   WHOLE    uses every ligand heavy atom without caring which is which, so any
#            ligand supplies it (the 4 A heavy-atom cutoff is the only caveat:
#            it was calibrated on C, N and O).
#   SCAFFOLD needs the nucleus/tail split, which ligand_roles derives as the
#            largest acyclic component joined to a single fused ring system by a
#            carbon-carbon bond. PZQ has two separate ring systems and returns a
#            2-atom amide linker as its "tail", which is not a terminus at all.
#   CHARGE   needs exactly one deprotonated carboxylate. PZQ has none and
#            salt_bridge_analysis.find_carboxylate raises on it.
#   ROLE     needs the role map, whose "position" coordinate is an index into
#            the MCS of the ligands supplied. Adding PZQ drops that MCS from 26
#            atoms to 7, so the coordinate does not survive the scaffold change.
PROTEIN = ["hydration_pocket", "gate_latch_rmsd", "rmsf"]
WHOLE = ["dw_pocket", "contact_type"]
SCAFFOLD = ["core_tail_delta"]
CHARGE = ["salt_bridge"]
ROLE = ["role_bridge"]

VARIANTS = {
    # The current model, as a ceiling. Only a bile acid can supply it.
    "all": PROTEIN + WHOLE + SCAFFOLD + CHARGE + ROLE,
    # What TETRAC could supply today: it is anionic, so salt_bridge works, but
    # its two aryl rings have no bile-acid side chain and no shared scaffold.
    "tetrac_computable": PROTEIN + WHOLE + CHARGE,
    # What PZQ could supply today: neutral, so even salt_bridge is gone.
    "pzq_computable": PROTEIN + WHOLE,
    # The floor that holds for any ligand whatever, including one that cannot be
    # parameterized the same way.
    "protein_only": PROTEIN,
    # Isolates what the ligand-contact families add on top of the protein ones.
    "whole_only": WHOLE,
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
