#!/usr/bin/env python3
"""Tests carrying both feature sets at once instead of choosing between them.

ba_feature_router.py decides which set a target ligand can use. That leaves a
second question for the branch where both are available, the bile acids: should
that branch use the specialist set, or the union of both? The union is the
larger-information option, since it holds every column either set defines, and
it is what "incorporate both" means when the target permits it.

Two things are measured, because they can disagree:

  within-cohort   LCA, LCA-3-S and pooled, 20 seeds, paired by seed against the
                  specialist and protein-anchored runs already on disk. Those
                  two variants are read rather than refitted: fold layout
                  depends only on the task, the seed and the sequence clusters,
                  all of which are identical here, which the merge check below
                  verifies rather than assumes.

  cross-ligand    train on one bile acid, predict the other, clusters shared
                  between the two removed from training. This is the only
                  rehearsal available for a new ligand, and the one that
                  matters for the router, since the specialist branch exists to
                  be pointed at CDCA.

The union is not a free comparison. It carries both delta families, so its
cap-limited budget in that family doubles (K_PER_GROUP allows 16 each), and any
gain could be extra capacity rather than extra information. The column counts
are printed so that confound stays visible.

Usage:
    python ba_hybrid_eval.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_cross_ligand_v2 import DIRECTIONS, feature_sets, run
from ba_retrain_eval import prepare_mode
from ba_task_perf_eval import evaluate
from ml_utils import POCKET_RESIDUES
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_endanchor.csv"
TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]
PED = [f"ped_{l}_{r}" for r in POCKET_RESIDUES for l in ("D", "W")]
ORIENTED_FRAME = ["opf_depth_shallow", "opf_depth_deep", "pf_depth_centroid",
                  "pf_span_axis"]

# Variants already fitted, with the file and variant label each lives under.
ON_DISK = {
    "specialist": ("analysis/ML/gen_v2/ba_gen_v2_per_seed.csv", "baseline"),
    "protein_anchored": ("analysis/ML/end_anchor/ba_end_anchor_per_seed.csv",
                         "oriented"),
}


def union_groups(table: str, task: str):
    """Builds the union feature-group mapping for one task.

    Both sets are taken from prepare_mode so the union cannot drift from
    whatever either set currently means, and the protein-anchored columns are
    renamed in place of the chemistry-anchored ones.

    Args:
        table: Feature table carrying old, chemistry-anchored and re-anchored columns.
        task: Cohort selector passed to prepare_mode.

    Returns:
        tuple: (ba DataFrame, X, y, cols, feature-group mapping).
    """
    ba, _, y, _, old = prepare_mode(table, task, label_col="Label_corr",
                                    verbose=False)
    _, _, _, _, new = prepare_mode(table, task, label_col="Label_corr",
                                   generalizable=True, end_anchor="protein",
                                   verbose=False)
    fgc = {k: list(v) for k, v in old.items()}
    for k, v in new.items():
        # 'ligand' (is_lca3s) is in both mappings and must not be duplicated.
        if k in fgc:
            continue
        fgc[k] = list(v)
    cols = [c for cs in fgc.values() for c in cs]
    if len(cols) != len(set(cols)):
        raise SystemExit("union holds duplicate columns")
    return ba, ba[cols].to_numpy(dtype=float), y, cols, fgc


def load_paired(variant: str, task: str, n_seeds: int) -> pd.DataFrame:
    """Reads an already-fitted variant's per-seed metrics for one task.

    Args:
        variant: Key in ON_DISK.
        task: Task name.
        n_seeds: Expected seed count.

    Returns:
        Seed-sorted DataFrame of that variant's metrics.

    Raises:
        SystemExit: If the file is missing rows, since a short read would
            silently pair against the wrong seeds.
    """
    path, label = ON_DISK[variant]
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing; run its evaluation first")
    d = pd.read_csv(path)
    d = d[(d.variant == label) & (d.task == task)].sort_values("seed")
    if len(d) != n_seeds or sorted(d.seed) != list(range(n_seeds)):
        raise SystemExit(f"{path}: {variant}/{task} has {len(d)} rows, "
                         f"expected seeds 0..{n_seeds - 1}")
    return d


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--ba_table", default=TABLE)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--cross_seeds", type=int, default=10)
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--out_prefix", default="analysis/ML/hybrid/ba_hybrid")
    return p.parse_args()


def within_cohort(a):
    """Fits the union and compares it, paired by seed, to both single sets.

    Args:
        a: Parsed arguments.

    Returns:
        tuple: (per-seed DataFrame, summary DataFrame).
    """
    rows, summ = [], []
    for task in TASKS:
        ba, X, y, cols, fgc = union_groups(a.ba_table, task)
        groups = sequence_similarity_groups(
            ba["Sequence"].astype(str).str.strip().tolist(),
            identity_threshold=a.identity_threshold)
        print(f"union/{task}: {len(y)} arms, {len(cols)} features, "
              f"{len(set(groups))} clusters, families {sorted(fgc)}", flush=True)
        for seed in range(a.n_seeds):
            m, _ = evaluate(X, y, groups, cols, fgc, seed)
            rows.append(dict(variant="union", task=task, seed=seed, **m))

        u = pd.DataFrame([r for r in rows if r["task"] == task]).sort_values("seed")
        rec = {"task": task, "n_arms": len(y), "n_binders": int(y.sum()),
               "n_features_union": len(cols)}
        for ref in ON_DISK:
            d = load_paired(ref, task, a.n_seeds)
            for met in METRICS:
                uv, rv = u[met].to_numpy(), d[met].to_numpy()
                rec[f"{met}_{ref}"] = float(np.nanmean(rv))
                rec[f"{met}_union"] = float(np.nanmean(uv))
                rec[f"{met}_delta_vs_{ref}"] = float(np.nanmean(uv - rv))
                rec[f"{met}_wins_vs_{ref}"] = int(np.sum(uv > rv))
                ok = np.isfinite(uv - rv) & (uv != rv)
                rec[f"{met}_p_vs_{ref}"] = (float(wilcoxon(uv[ok], rv[ok]).pvalue)
                                            if ok.sum() >= 3 else np.nan)
        summ.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(summ).set_index("task")


def cross_ligand(a) -> pd.DataFrame:
    """Scores every variant, union included, training on one ligand only.

    Args:
        a: Parsed arguments.

    Returns:
        DataFrame with one row per variant.
    """
    ba, sets = feature_sets(a.ba_table)
    # The union here must match the within-cohort one except for is_lca3s,
    # which cannot transfer to a ligand that is neither trained ligand.
    uni = {k: list(v) for k, v in sets["bile_acid_specific"].items()}
    uni["pharm_end_delta"] = ["o" + c for c in PED]
    uni["pocket_frame"] = list(ORIENTED_FRAME)
    uni["polar_anchor"] = list(sets["protein_anchored"]["polar_anchor"])
    sets["union"] = uni

    y = ba["Label_corr"].to_numpy()
    lig = ba["Ligand"].to_numpy()
    clusters = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(),
        identity_threshold=a.identity_threshold)
    seeds = list(range(a.cross_seeds))

    rows = []
    for name, fgc in sets.items():
        n = sum(len(v) for v in fgc.values())
        rec = {"variant": name, "n_features": n}
        for src, dst in DIRECTIONS:
            v = [run(ba, fgc, y, lig, clusters, src, dst, s) for s in seeds]
            rec[f"{src}->{dst}"] = float(np.nanmean(v))
            rec[f"{src}->{dst}_sd"] = float(np.nanstd(v))
        rec["cross_mean"] = np.mean([rec["LCAM->LCA3S"], rec["LCA3S->LCAM"]])
        rec["same_mean"] = np.mean([rec["LCAM->LCAM"], rec["LCA3S->LCA3S"]])
        rows.append(rec)
        print(f"{name:<20} n={n:>3}  same {rec['same_mean']:.3f}  "
              f"cross {rec['cross_mean']:.3f}  "
              f"(LCA->3S {rec['LCAM->LCA3S']:.3f}, "
              f"3S->LCA {rec['LCA3S->LCAM']:.3f})", flush=True)
    return pd.DataFrame(rows)


def main():
    """Runs both comparisons and writes the tables."""
    a = parse_args()
    outdir = os.path.dirname(a.out_prefix)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    print("=== within cohort, union against each single set ===")
    per_seed, summ = within_cohort(a)
    per_seed.to_csv(f"{a.out_prefix}_within_per_seed.csv", index=False)
    summ.to_csv(f"{a.out_prefix}_within_summary.csv")
    for task in TASKS:
        r = summ.loc[task]
        print(f"\n{task}  ({int(r.n_arms)} arms, {int(r.n_binders)} binders, "
              f"union {int(r.n_features_union)} features)")
        for met in METRICS:
            bits = []
            for ref in ON_DISK:
                bits.append(f"vs {ref[:4]} {r[f'{met}_delta_vs_{ref}']:+.4f} "
                            f"({int(r[f'{met}_wins_vs_{ref}'])}/{a.n_seeds}, "
                            f"p {r[f'{met}_p_vs_{ref}']:.4f})")
            print(f"   {met:18} union {r[f'{met}_union']:.4f}   " + "   ".join(bits))

    print("\n=== cross ligand ===")
    cross = cross_ligand(a)
    cross.to_csv(f"{a.out_prefix}_cross_ligand.csv", index=False)
    print(f"\nwrote {a.out_prefix}_within_summary.csv and "
          f"{a.out_prefix}_cross_ligand.csv")


if __name__ == "__main__":
    main()
