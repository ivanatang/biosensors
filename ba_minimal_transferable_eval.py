#!/usr/bin/env python3
"""Asks whether the ligand-specific columns are worth engineering at all.

The two feature sets share 63 of their 106 columns byte for byte: dw_pocket,
hydration_pocket, gate_latch_rmsd, rmsf, contact_type and is_lca3s are
identical in both, and only three families differ. Every one of those shared
columns is already computable for any ligand, PZQ and TETRAC included, with no
new extraction and no new code.

That makes a third option available, and it is the one that decides whether
the protein-anchored work was necessary: keep only the shared columns and drop
the 43 ligand-specific ones entirely. If that 63-column model performs close to
the 106-column protein-anchored one, then replacing the three bile-acid
families bought little, and the simpler answer to a new ligand is to use the
subset that already transfers. If it performs much worse, the 43 columns carry
real signal and engineering a transferable version of them earns its place.

The specialist set cannot be scored on PZQ or TETRAC at any performance level,
because 43 of its columns have no value there. This is not a weak-performance
problem that a tolerant threshold would solve, so no variant here pretends to
score it.

Usage:
    python ba_minimal_transferable_eval.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_cross_ligand_v2 import DIRECTIONS, feature_sets, run
from ba_hybrid_eval import ON_DISK, load_paired
from ba_retrain_eval import prepare_mode
from ba_task_perf_eval import evaluate
from ml_utils import POCKET_RESIDUES
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_endanchor.csv"
TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]
PED = [f"ped_{l}_{r}" for r in POCKET_RESIDUES for l in ("D", "W")]
# The three families each set replaces. Everything else is shared.
LIGAND_SPECIFIC = {"core_tail_delta", "role_bridge", "salt_bridge",
                   "pharm_end_delta", "pocket_frame", "polar_anchor"}


def shared_groups(table: str, task: str):
    """Builds the feature-group mapping holding only the shared families.

    The shared set is derived by intersecting the two full mappings rather than
    being listed by hand, so it cannot drift if either set gains a family.

    Args:
        table: Feature table carrying both sets' columns.
        task: Cohort selector passed to prepare_mode.

    Returns:
        tuple: (ba DataFrame, X, y, cols, feature-group mapping).

    Raises:
        SystemExit: If the intersection still holds a replaced family, which
            would mean the two sets no longer disagree where expected.
    """
    ba, _, y, _, old = prepare_mode(table, task, label_col="Label_corr",
                                    verbose=False)
    _, _, _, _, new = prepare_mode(table, task, label_col="Label_corr",
                                   generalizable=True, end_anchor="protein",
                                   verbose=False)
    fgc = {}
    for k in set(old) & set(new):
        if set(old[k]) != set(new[k]):
            raise SystemExit(f"family {k} is in both sets but its columns differ")
        fgc[k] = list(old[k])
    if LIGAND_SPECIFIC & set(fgc):
        raise SystemExit(f"shared set still holds {LIGAND_SPECIFIC & set(fgc)}")
    cols = [c for cs in fgc.values() for c in cs]
    return ba, ba[cols].to_numpy(dtype=float), y, cols, fgc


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
    p.add_argument("--out_prefix", default="analysis/ML/minimal/ba_minimal")
    return p.parse_args()


def within_cohort(a):
    """Fits the shared-only set and pairs it against both full sets.

    Args:
        a: Parsed arguments.

    Returns:
        tuple: (per-seed DataFrame, summary DataFrame).
    """
    rows, summ = [], []
    for task in TASKS:
        ba, X, y, cols, fgc = shared_groups(a.ba_table, task)
        groups = sequence_similarity_groups(
            ba["Sequence"].astype(str).str.strip().tolist(),
            identity_threshold=a.identity_threshold)
        print(f"shared/{task}: {len(y)} arms, {len(cols)} features, "
              f"{len(set(groups))} clusters, families {sorted(fgc)}", flush=True)
        for seed in range(a.n_seeds):
            m, _ = evaluate(X, y, groups, cols, fgc, seed)
            rows.append(dict(variant="shared_only", task=task, seed=seed, **m))

        s = pd.DataFrame([r for r in rows if r["task"] == task]).sort_values("seed")
        rec = {"task": task, "n_arms": len(y), "n_binders": int(y.sum()),
               "n_features_shared": len(cols)}
        for ref in ON_DISK:
            d = load_paired(ref, task, a.n_seeds)
            for met in METRICS:
                sv, rv = s[met].to_numpy(), d[met].to_numpy()
                rec[f"{met}_{ref}"] = float(np.nanmean(rv))
                rec[f"{met}_shared"] = float(np.nanmean(sv))
                rec[f"{met}_delta_vs_{ref}"] = float(np.nanmean(sv - rv))
                rec[f"{met}_wins_vs_{ref}"] = int(np.sum(sv > rv))
                ok = np.isfinite(sv - rv) & (sv != rv)
                rec[f"{met}_p_vs_{ref}"] = (float(wilcoxon(sv[ok], rv[ok]).pvalue)
                                            if ok.sum() >= 3 else np.nan)
        summ.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(summ).set_index("task")


def cross_ligand(a) -> pd.DataFrame:
    """Scores the shared-only set beside both full sets across ligands.

    Args:
        a: Parsed arguments.

    Returns:
        DataFrame with one row per variant.
    """
    ba, sets = feature_sets(a.ba_table)
    sets["shared_only"] = {k: list(v)
                           for k, v in sets["bile_acid_specific"].items()
                           if k not in LIGAND_SPECIFIC}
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

    print("=== within cohort, shared-only against each full set ===")
    per_seed, summ = within_cohort(a)
    per_seed.to_csv(f"{a.out_prefix}_within_per_seed.csv", index=False)
    summ.to_csv(f"{a.out_prefix}_within_summary.csv")
    for task in TASKS:
        r = summ.loc[task]
        print(f"\n{task}  ({int(r.n_arms)} arms, {int(r.n_binders)} binders, "
              f"shared {int(r.n_features_shared)} features)")
        for met in METRICS:
            bits = [f"vs {ref[:4]} {r[f'{met}_delta_vs_{ref}']:+.4f} "
                    f"({int(r[f'{met}_wins_vs_{ref}'])}/{a.n_seeds}, "
                    f"p {r[f'{met}_p_vs_{ref}']:.4f})" for ref in ON_DISK]
            print(f"   {met:18} shared {r[f'{met}_shared']:.4f}   " + "   ".join(bits))

    print("\n=== cross ligand ===")
    cross = cross_ligand(a)
    cross.to_csv(f"{a.out_prefix}_cross_ligand.csv", index=False)
    print(f"\nwrote {a.out_prefix}_within_summary.csv and "
          f"{a.out_prefix}_cross_ligand.csv")


if __name__ == "__main__":
    main()
