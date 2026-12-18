#!/usr/bin/env python3
"""Tests anchoring the ligand's end labels in the protein frame, not its chemistry.

pharm_end_delta orders a ligand's two ends by anionic content, which is
ligand-agnostic but not ligand-consistent: end A is the C24 carboxylate for LCA
and the 3-sulfate for LCA-3-S, so one ped_ column means opposite things for the
two ligands. The paired comparison shows exactly the damage that predicts: in
the pooled model, ranking is untouched (ROC AUC +0.0005) while every threshold
metric falls, because the forest can separate the ligands on is_lca3s but the
0.5 cut cannot follow.

The fix tested here orders the ends by where they sit in the pocket instead:
end "shallow" is whichever end lies nearer the site centre along the axis into
the pocket. The pocket is the same for every ligand, so this ordering means the
same thing for CDCA, PZQ and TETRAC as for the bile acids, and it needs nothing
from the ligand's chemistry.

Two variants are evaluated, because re-anchoring has a cost worth measuring:

  oriented      the re-anchored columns alone, same column count as the model
                being compared against. Deliberately discards which chemistry
                end is deeper, which is close to the ligand's pose.
  oriented_pose one extra column holding the signed depth difference between
                the anionic end and the other, restoring pose explicitly. Still
                ligand-agnostic: every ligand has a more-anionic end, including
                PZQ, where neither end is anionic and the column is zero.

The re-anchoring uses the trajectory-averaged depths already extracted rather
than re-deciding per frame, which is what the extractor would do properly. The
approximation is safe for most arms (median separation 1.61 A, 16 of 277 arms
within 0.5 A) but it is an approximation, and an arm whose ligand reorients
mid-trajectory is averaged over rather than followed.

Usage:
    python ba_end_anchor_test.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_retrain_eval import prepare_mode
from ba_task_perf_eval import evaluate
from ml_utils import POCKET_RESIDUES
from seq_utils import sequence_similarity_groups

TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]
PED = [f"ped_{l}_{r}" for r in POCKET_RESIDUES for l in ("D", "W")]


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_generalizable.csv")
    p.add_argument("--out_table", default="ba_500ns_feat_table_280_endanchor.csv")
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--out_prefix", default="analysis/ML/end_anchor/ba_end_anchor")
    return p.parse_args()


def build_oriented(src: str, dst: str) -> str:
    """Writes a table with end labels re-anchored to pocket depth.

    A ped_ column is score(end A) minus score(end B), so swapping the two ends
    negates it. The depth columns are reordered rather than recomputed.

    Args:
        src: Table carrying the chemistry-anchored columns.
        dst: Path to write.

    Returns:
        The path written.
    """
    d = pd.read_csv(src)
    # True where the anionic end (A) is the deeper one, so the labels swap to
    # put the shallow end first.
    swap = (d["pf_depth_A"] > d["pf_depth_B"]).to_numpy()
    sign = np.where(swap, -1.0, 1.0)
    for c in PED:
        d["o" + c] = d[c].to_numpy() * sign
    d["opf_depth_shallow"] = np.where(swap, d["pf_depth_B"], d["pf_depth_A"])
    d["opf_depth_deep"] = np.where(swap, d["pf_depth_A"], d["pf_depth_B"])
    # Signed, so it carries both which end is deeper and by how far. Zero for a
    # ligand with no anionic end, which is a real statement about PZQ rather
    # than a missing value.
    d["opf_anionic_deeper"] = d["pf_depth_A"] - d["pf_depth_B"]
    d.to_csv(dst, index=False)
    print(f"wrote {dst}: re-anchored {int(swap.sum())}/{len(d)} arms")
    return dst


def swap_families(fgc: dict, with_pose: bool) -> dict:
    """Points the two replaced families at the re-anchored columns.

    Args:
        fgc: Feature-group mapping from prepare_mode's generalizable path.
        with_pose: Whether to add the explicit pose column.

    Returns:
        The modified mapping.
    """
    fgc = {g: list(c) for g, c in fgc.items()}
    fgc["pharm_end_delta"] = ["o" + c for c in PED]
    fgc["pocket_frame"] = ["opf_depth_shallow", "opf_depth_deep",
                           "pf_depth_centroid", "pf_span_axis"]
    if with_pose:
        fgc["pocket_frame"].append("opf_anionic_deeper")
    return fgc


def main():
    """Evaluates both re-anchored variants and compares them to the chemistry-anchored one."""
    a = parse_args()
    outdir = os.path.dirname(a.out_prefix)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    table = build_oriented(a.ba_table, a.out_table)

    rows = []
    for task in TASKS:
        ba, X0, y, cols0, fgc0 = prepare_mode(table, task, label_col="Label_corr",
                                              generalizable=True, verbose=False)
        groups = sequence_similarity_groups(
            ba["Sequence"].astype(str).str.strip().tolist(),
            identity_threshold=a.identity_threshold)
        for variant, fgc in (("chemistry_anchored", fgc0),
                             ("oriented", swap_families(fgc0, False)),
                             ("oriented_pose", swap_families(fgc0, True))):
            cols = [c for cs in fgc.values() for c in cs]
            X = ba[cols].to_numpy(dtype=float)
            print(f"{task}/{variant}: {len(cols)} features", flush=True)
            for seed in range(a.n_seeds):
                m, _ = evaluate(X, y, groups, cols, fgc, seed)
                rows.append(dict(task=task, variant=variant, seed=seed,
                                 n_features=len(cols), **m))

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(f"{a.out_prefix}_per_seed.csv", index=False)

    out = []
    for task in TASKS:
        ref = per_seed[(per_seed.task == task) &
                       (per_seed.variant == "chemistry_anchored")].sort_values("seed")
        for variant in ("oriented", "oriented_pose"):
            cur = per_seed[(per_seed.task == task) &
                           (per_seed.variant == variant)].sort_values("seed")
            rec = {"task": task, "variant": variant,
                   "n_features": int(cur.n_features.iloc[0])}
            for met in METRICS:
                rv, cv = ref[met].to_numpy(), cur[met].to_numpy()
                rec[f"{met}_ref"] = float(np.nanmean(rv))
                rec[f"{met}"] = float(np.nanmean(cv))
                rec[f"{met}_delta"] = float(np.nanmean(cv - rv))
                rec[f"{met}_wins"] = int(np.sum(cv > rv))
                ok = np.isfinite(cv - rv) & (cv != rv)
                rec[f"{met}_p"] = (float(wilcoxon(cv[ok], rv[ok]).pvalue)
                                   if ok.sum() >= 3 else np.nan)
            out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(f"{a.out_prefix}_summary.csv", index=False)

    print("\n=== re-anchored minus chemistry-anchored ===")
    for _, r in summ.iterrows():
        print(f"\n{r.task} / {r.variant}  ({int(r.n_features)} features)")
        for met in METRICS:
            print(f"   {met:18} {r[f'{met}_ref']:.4f} -> {r[met]:.4f}  "
                  f"delta {r[f'{met}_delta']:+.4f}  "
                  f"wins {int(r[f'{met}_wins'])}/{a.n_seeds}  "
                  f"p {r[f'{met}_p']:.4f}")
    print(f"\nwrote {a.out_prefix}_summary.csv")


if __name__ == "__main__":
    main()
