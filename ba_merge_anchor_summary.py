#!/usr/bin/env python3
"""Builds a paired summary of the protein-anchored model against the original.

The two runs it reads were produced by different scripts but share seeds,
cohort, clustering and fold layout, so they pair seed for seed. That is checked
rather than assumed: the anchor run's chemistry_anchored arm must reproduce the
comparison run's generalizable arm exactly, and the merge refuses to write if it
does not. Recomputing the baseline instead would cost another 20-seed run for
numbers that already exist.

Usage:
    python ba_merge_anchor_summary.py
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--v2", default="analysis/ML/gen_v2/ba_gen_v2_per_seed.csv")
    p.add_argument("--anchor", default="analysis/ML/end_anchor/ba_end_anchor_per_seed.csv")
    p.add_argument("--v2_summary", default="analysis/ML/gen_v2/ba_gen_v2_summary.csv")
    p.add_argument("--out", default="analysis/ML/gen_v2/ba_gen_v2_protein_summary.csv")
    return p.parse_args()


def main():
    """Writes the protein-anchored summary in the comparison figure's schema.

    Raises:
        SystemExit: If the two runs do not pair seed for seed, since a
            cross-run comparison would then be meaningless.
    """
    a = parse_args()
    v2 = pd.read_csv(a.v2)
    an = pd.read_csv(a.anchor)
    lhs = v2[v2.variant == "generalizable"].sort_values(["task", "seed"])
    rhs = an[an.variant == "chemistry_anchored"].sort_values(["task", "seed"])
    if not np.allclose(lhs[METRICS].to_numpy(), rhs[METRICS].to_numpy(), atol=1e-12):
        raise SystemExit("the two runs do not pair; refusing to merge them")

    old = pd.read_csv(a.v2_summary).set_index("task")
    rows = []
    for task in TASKS:
        base = v2[(v2.variant == "baseline") & (v2.task == task)].sort_values("seed")
        new = an[(an.variant == "oriented") & (an.task == task)].sort_values("seed")
        rec = {"task": task,
               "n_arms": int(old.loc[task, "n_arms"]),
               "n_binders": int(old.loc[task, "n_binders"]),
               "n_clusters": int(old.loc[task, "n_clusters"]),
               "n_features_baseline": int(old.loc[task, "n_features_baseline"]),
               "n_features_generalizable": int(new.n_features.iloc[0])}
        for met in METRICS:
            b, g = base[met].to_numpy(), new[met].to_numpy()
            rec[f"{met}_baseline"] = float(np.nanmean(b))
            rec[f"{met}_baseline_std"] = float(np.nanstd(b))
            rec[f"{met}_generalizable"] = float(np.nanmean(g))
            rec[f"{met}_generalizable_std"] = float(np.nanstd(g))
            rec[f"{met}_delta"] = float(np.nanmean(g - b))
            rec[f"{met}_wins"] = int(np.sum(g > b))
            ok = np.isfinite(g - b) & (g != b)
            rec[f"{met}_p"] = (float(wilcoxon(g[ok], b[ok]).pvalue)
                               if ok.sum() >= 3 else np.nan)
        rows.append(rec)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
