#!/usr/bin/env python3
"""Asks which feature set survives being moved to a ligand it was not trained on.

Training on one bile acid and testing on the other is the only rehearsal
available for CDCA, PZQ and TETRAC. It is a generous one, since LCA and LCA-3-S
differ by a single sulfate on an identical scaffold (Morgan Tanimoto 0.755 for
CDCA but 0.122 and 0.085 for TETRAC and PZQ), so treat these numbers as an
upper bound rather than a prediction.

Three feature sets, all the same size:

  bile_acid_specific   core_tail_delta, role_bridge, salt_bridge. Of its 105
                       columns, 62 can be computed for PZQ and 65 for TETRAC.
  chemistry_anchored   the ligand-agnostic replacements, ends ordered by
                       anionic content. All 105 compute for both targets.
  protein_anchored     the same, ends ordered by pocket depth instead.

is_lca3s is excluded throughout: it is constant when training on one ligand and
has no defined value for a third, so including it would flatter every variant
in a way that cannot survive the move to CDCA.

Usage:
    python ba_cross_ligand_v2.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_retrain_eval import prepare_mode
from ml_utils import POCKET_RESIDUES, make_pipeline
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_endanchor.csv"
SEEDS = list(range(10))
PED = [f"ped_{l}_{r}" for r in POCKET_RESIDUES for l in ("D", "W")]
DIRECTIONS = [("LCAM", "LCAM"), ("LCA3S", "LCA3S"),
              ("LCAM", "LCA3S"), ("LCA3S", "LCAM")]


def feature_sets(table: str):
    """Builds the three feature sets over one shared cohort.

    Args:
        table: Feature table carrying old, chemistry-anchored and re-anchored columns.

    Returns:
        tuple: (ba DataFrame, dict of name to feature-group mapping).
    """
    ba, _, _, _, fgc_old = prepare_mode(table, "pooled", label_col="Label_corr",
                                        verbose=True)
    _, _, _, _, fgc_new = prepare_mode(table, "pooled", label_col="Label_corr",
                                       generalizable=True, verbose=False)
    # is_lca3s cannot transfer to a third ligand, so no variant keeps it.
    strip = lambda g: {k: list(v) for k, v in g.items() if k != "ligand"}
    old, new = strip(fgc_old), strip(fgc_new)
    oriented = {k: list(v) for k, v in new.items()}
    oriented["pharm_end_delta"] = ["o" + c for c in PED]
    oriented["pocket_frame"] = ["opf_depth_shallow", "opf_depth_deep",
                                "pf_depth_centroid", "pf_span_axis"]
    return ba, {"bile_acid_specific": old, "chemistry_anchored": new,
                "protein_anchored": oriented}


def run(ba, fgc, y, lig, clusters, src, dst, seed):
    """Trains on one ligand and scores held-out clusters of another.

    Clusters shared between the train and test ligand are removed from training,
    so a near-identical sequence cannot appear on both sides. Without that, a
    cross-ligand score mostly measures sequence memorisation.

    Args:
        ba: Cohort DataFrame.
        fgc: Feature-group mapping for this variant.
        y: Labels.
        lig: Ligand per row.
        clusters: Sequence-cluster id per row.
        src: Training ligand.
        dst: Testing ligand.
        seed: Seed for the forest and the held-out cluster draw.

    Returns:
        float: ROC AUC on the test rows, or NaN if they hold one class.
    """
    cols = [c for cs in fgc.values() for c in cs]
    X = ba[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    te_pool = np.where(lig == dst)[0]
    if src == dst:
        # Same-ligand control: hold out a random third of the clusters.
        cl = np.unique(clusters[te_pool])
        held = set(rng.choice(cl, max(1, len(cl) // 3), replace=False).tolist())
        te = np.array([i for i in te_pool if clusters[i] in held])
        tr = np.array([i for i in np.where(lig == src)[0] if clusters[i] not in held])
    else:
        te = te_pool
        shared = set(clusters[te].tolist())
        tr = np.array([i for i in np.where(lig == src)[0]
                       if clusters[i] not in shared])
    if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
        return np.nan
    pipe = make_pipeline(fgc, cols)
    pipe.set_params(**{k: seed for k in pipe.get_params()
                       if k.endswith("random_state")})
    pipe.fit(X[tr], y[tr])
    return float(roc_auc_score(y[te], pipe.predict_proba(X[te])[:, 1]))


def main():
    """Runs every feature set over every train and test ligand direction."""
    ba, sets = feature_sets(TABLE)
    y = ba["Label_corr"].to_numpy()
    lig = ba["Ligand"].to_numpy()
    clusters = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(), identity_threshold=0.875)
    print(f"\n{len(y)} arms | {len(set(clusters))} clusters | "
          f"LCA {int((lig=='LCAM').sum())} | LCA-3-S {int((lig=='LCA3S').sum())}\n")

    rows = []
    for name, fgc in sets.items():
        n = sum(len(v) for v in fgc.values())
        rec = {"variant": name, "n_features": n}
        for src, dst in DIRECTIONS:
            v = [run(ba, fgc, y, lig, clusters, src, dst, s) for s in SEEDS]
            rec[f"{src}->{dst}"] = float(np.nanmean(v))
            rec[f"{src}->{dst}_sd"] = float(np.nanstd(v))
        rec["cross_mean"] = np.mean([rec["LCAM->LCA3S"], rec["LCA3S->LCAM"]])
        rec["same_mean"] = np.mean([rec["LCAM->LCAM"], rec["LCA3S->LCA3S"]])
        rows.append(rec)
        print(f"{name:<20} n={n:>3}  same-ligand {rec['same_mean']:.3f}  "
              f"cross-ligand {rec['cross_mean']:.3f}  "
              f"(LCA->3S {rec['LCAM->LCA3S']:.3f} +/- {rec['LCAM->LCA3S_sd']:.3f}, "
              f"3S->LCA {rec['LCA3S->LCAM']:.3f} +/- {rec['LCA3S->LCAM_sd']:.3f})")
    out = "analysis/ML/ba_cross_ligand_v2.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
