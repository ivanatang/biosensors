#!/usr/bin/env python3
"""Measures what the 62-column transferable subset costs, and what it buys.

The production model's 106 columns include three families whose definition
needs the ligand to be a bile acid: core_tail_delta needs a steroid nucleus and
a C24 side chain, role_bridge needs positions on the bile acid scaffold, and
salt_bridge needs exactly one deprotonated carboxylate. Together with the
is_lca3s indicator those are 43 of the 106 columns, and for PZQ they have no
value at all, not a poor one. Dropping them leaves 62 columns that compute for
any ligand with no new extraction.

Two measurements, because they disagree and the disagreement is the point:

  within cohort   LCA, LCA-3-S and pooled, paired by seed against the full set.
                  Asks what the subset costs on the ligands that have labels.

  cross-ligand    train on one bile acid, predict the other, with clusters
                  shared between them removed from training. The only rehearsal
                  available for a target the model has never seen, and the one
                  that decides whether the subset is usable for PZQ or TETRAC.

This reproduces on main, from main's own table, the decision recorded in
LIGAND_DEPENDENT_FAMILIES. The ligand-agnostic-features branch reached it by a
longer route that also tested engineered replacements for the 43 columns; those
replacements transferred worse than dropping them, which is why nothing from
that branch is here.

Usage:
    python ba_transferable_subset_check.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_retrain_eval import prepare_mode
from ba_task_perf_eval import evaluate
from ml_utils import make_pipeline
from seq_utils import sequence_similarity_groups

TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]
DIRECTIONS = [("LCAM", "LCAM"), ("LCA3S", "LCA3S"),
              ("LCAM", "LCA3S"), ("LCA3S", "LCAM")]


def transfer_auc(ba, fgc, y, lig, clusters, src, dst, seed) -> float:
    """Trains on one ligand's arms and scores another ligand's.

    Clusters shared between the train and test ligand are removed from
    training. Without that a cross-ligand score mostly measures sequence
    memorisation, since the two cohorts share many near-identical designs.

    Args:
        ba: Cohort DataFrame.
        fgc: Feature-group mapping.
        y: Labels.
        lig: Ligand per row.
        clusters: Sequence-cluster id per row.
        src: Training ligand.
        dst: Testing ligand.
        seed: Seed for the forest and, in the same-ligand control, the held-out
            cluster draw.

    Returns:
        ROC AUC on the test rows, or NaN if either side holds one class.
    """
    cols = [c for cs in fgc.values() for c in cs]
    X = ba[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    te_pool = np.where(lig == dst)[0]
    if src == dst:
        cl = np.unique(clusters[te_pool])
        held = set(rng.choice(cl, max(1, len(cl) // 3), replace=False).tolist())
        te = np.array([i for i in te_pool if clusters[i] in held])
        tr = np.array([i for i in np.where(lig == src)[0]
                       if clusters[i] not in held])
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


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--cross_seeds", type=int, default=10)
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--out_prefix", default="analysis/ML/transferable/ba_transferable")
    return p.parse_args()


def within_cohort(a):
    """Scores both feature sets over every task, paired by seed.

    Args:
        a: Parsed arguments.

    Returns:
        tuple: (per-seed DataFrame, summary DataFrame).
    """
    rows, summ = [], []
    for task in TASKS:
        per = {}
        for name, transferable in (("full", False), ("transferable", True)):
            ba, X, y, cols, fgc = prepare_mode(
                a.ba_table, task, label_col="Label_corr",
                transferable_only=transferable, verbose=False)
            groups = sequence_similarity_groups(
                ba["Sequence"].astype(str).str.strip().tolist(),
                identity_threshold=a.identity_threshold)
            print(f"{name}/{task}: {len(y)} arms, {len(cols)} features, "
                  f"{len(set(groups))} clusters", flush=True)
            got = [dict(variant=name, task=task, seed=s,
                        **evaluate(X, y, groups, cols, fgc, s)[0])
                   for s in range(a.n_seeds)]
            rows += got
            per[name] = pd.DataFrame(got).sort_values("seed")
            if name == "full":
                rec = {"task": task, "n_arms": len(y), "n_binders": int(y.sum()),
                       "n_features_full": len(cols)}
            else:
                rec["n_features_transferable"] = len(cols)
        for met in METRICS:
            fv = per["full"][met].to_numpy()
            tv = per["transferable"][met].to_numpy()
            rec[f"{met}_full"] = float(np.nanmean(fv))
            rec[f"{met}_transferable"] = float(np.nanmean(tv))
            rec[f"{met}_delta"] = float(np.nanmean(tv - fv))
            rec[f"{met}_wins"] = int(np.sum(tv > fv))
            ok = np.isfinite(tv - fv) & (tv != fv)
            rec[f"{met}_p"] = (float(wilcoxon(tv[ok], fv[ok]).pvalue)
                               if ok.sum() >= 3 else np.nan)
        summ.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(summ).set_index("task")


def cross_ligand(a) -> pd.DataFrame:
    """Scores both feature sets training on one ligand only.

    Args:
        a: Parsed arguments.

    Returns:
        DataFrame with one row per feature set.
    """
    rows = []
    for name, transferable in (("full", False), ("transferable", True)):
        ba, _, y, _, fgc = prepare_mode(a.ba_table, "pooled",
                                        label_col="Label_corr",
                                        transferable_only=transferable,
                                        verbose=False)
        # is_lca3s is constant when training on one ligand and undefined for a
        # third, so the full set drops it here too. Keeping it would flatter
        # the full set in a way that cannot survive the move to a new ligand.
        fgc = {k: list(v) for k, v in fgc.items() if k != "ligand"}
        lig = ba["Ligand"].to_numpy()
        clusters = sequence_similarity_groups(
            ba["Sequence"].astype(str).str.strip().tolist(),
            identity_threshold=a.identity_threshold)
        n = sum(len(v) for v in fgc.values())
        rec = {"variant": name, "n_features": n}
        for src, dst in DIRECTIONS:
            v = [transfer_auc(ba, fgc, y, lig, clusters, src, dst, s)
                 for s in range(a.cross_seeds)]
            rec[f"{src}->{dst}"] = float(np.nanmean(v))
            rec[f"{src}->{dst}_sd"] = float(np.nanstd(v))
        rec["cross_mean"] = np.mean([rec["LCAM->LCA3S"], rec["LCA3S->LCAM"]])
        rec["same_mean"] = np.mean([rec["LCAM->LCAM"], rec["LCA3S->LCA3S"]])
        rows.append(rec)
        print(f"{name:<14} n={n:>3}  same {rec['same_mean']:.3f}  "
              f"cross {rec['cross_mean']:.3f}  "
              f"(LCA->3S {rec['LCAM->LCA3S']:.3f}, "
              f"3S->LCA {rec['LCA3S->LCAM']:.3f})", flush=True)
    return pd.DataFrame(rows)


def main():
    """Runs both measurements and writes the tables."""
    a = parse_args()
    outdir = os.path.dirname(a.out_prefix)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    print("=== within cohort, transferable minus full ===")
    per_seed, summ = within_cohort(a)
    per_seed.to_csv(f"{a.out_prefix}_within_per_seed.csv", index=False)
    summ.to_csv(f"{a.out_prefix}_within_summary.csv")
    for task in TASKS:
        r = summ.loc[task]
        print(f"\n{task}  ({int(r.n_arms)} arms, {int(r.n_binders)} binders, "
              f"{int(r.n_features_full)} vs {int(r.n_features_transferable)} features)")
        for met in METRICS:
            print(f"   {met:18} {r[f'{met}_full']:.4f} -> "
                  f"{r[f'{met}_transferable']:.4f}  "
                  f"delta {r[f'{met}_delta']:+.4f}  "
                  f"wins {int(r[f'{met}_wins'])}/{a.n_seeds}  "
                  f"p {r[f'{met}_p']:.4f}")

    print("\n=== cross ligand ===")
    cross = cross_ligand(a)
    cross.to_csv(f"{a.out_prefix}_cross_ligand.csv", index=False)
    print(f"\nwrote {a.out_prefix}_within_summary.csv and "
          f"{a.out_prefix}_cross_ligand.csv")


if __name__ == "__main__":
    main()
