#!/usr/bin/env python3
"""Compares the bile-acid-specific feature set against its ligand-agnostic twin.

Three families were replaced one for one, keeping the column count identical so
the comparison isolates the feature change from any change in model size:

    core_tail_delta (36)  ->  pharm_end_delta (36)
    role_bridge      (4)  ->  pocket_frame     (4)
    salt_bridge      (3)  ->  polar_anchor     (3)

The question is whether LCA and LCA-3-S performance is retained, because the
replacements only matter if they cost nothing on the ligands already in hand.

The design is paired: both feature sets see the same arms, the same sequence
clusters and the same fold layout at every seed, and only the three families
differ. That makes a per-seed difference meaningful and lets a Wilcoxon signed
rank test speak to it, unlike the exclusion comparison, where the cohorts
differed and no pairing was possible.

The 95-sequence task is deliberately absent. Its cohort has no extraction from
ba_generalizable_contacts.py, so it could only ever be run with the old
features, and showing it beside the comparison would invite reading an
unchanged bar as evidence about the change.

Usage:
    python ba_generalizable_v2_eval.py --ba_table ba_500ns_feat_table_280_generalizable.csv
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
from seq_utils import sequence_similarity_groups

TASKS = ["lcam", "lca3s", "pooled"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "auc_oof", "ap_oof"]
VARIANTS = {"baseline": False, "generalizable": True}


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_generalizable.csv")
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--out_prefix", default="analysis/ML/gen_v2/ba_gen_v2")
    return p.parse_args()


def main():
    """Evaluates both feature sets over every task and writes the tables."""
    a = parse_args()
    outdir = os.path.dirname(a.out_prefix)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    rows, meta = [], []
    for variant, gen in VARIANTS.items():
        for task in TASKS:
            ba, X, y, cols, fgc = prepare_mode(
                a.ba_table, task, label_col="Label_corr",
                generalizable=gen, verbose=(variant == "baseline"))
            groups = sequence_similarity_groups(
                ba["Sequence"].astype(str).str.strip().tolist(),
                identity_threshold=a.identity_threshold)
            meta.append(dict(variant=variant, task=task, n_arms=len(y),
                             n_binders=int(y.sum()),
                             n_clusters=len(set(groups)), n_features=len(cols),
                             families=";".join(sorted(fgc))))
            print(f"{variant}/{task}: {len(y)} arms, {len(cols)} features, "
                  f"{len(set(groups))} clusters", flush=True)
            for seed in range(a.n_seeds):
                m, _ = evaluate(X, y, groups, cols, fgc, seed)
                rows.append(dict(variant=variant, task=task, seed=seed, **m))

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(f"{a.out_prefix}_per_seed.csv", index=False)
    pd.DataFrame(meta).to_csv(f"{a.out_prefix}_meta.csv", index=False)

    # Paired summary. The test is over the 20 seed-matched pairs within a task,
    # so it asks whether swapping the families moves this cohort's score, not
    # whether it would move another cohort's.
    out = []
    for task in TASKS:
        b = per_seed[(per_seed.variant == "baseline") & (per_seed.task == task)]
        g = per_seed[(per_seed.variant == "generalizable") & (per_seed.task == task)]
        b, g = b.sort_values("seed"), g.sort_values("seed")
        mt = {m["variant"]: m for m in meta if m["task"] == task}
        rec = {"task": task,
               "n_arms": int(mt["baseline"]["n_arms"]),
               "n_binders": int(mt["baseline"]["n_binders"]),
               "n_clusters": int(mt["baseline"]["n_clusters"]),
               "n_features_baseline": int(mt["baseline"]["n_features"]),
               "n_features_generalizable": int(mt["generalizable"]["n_features"])}
        for met in METRICS:
            bv, gv = b[met].to_numpy(), g[met].to_numpy()
            rec[f"{met}_baseline"] = float(np.nanmean(bv))
            rec[f"{met}_baseline_std"] = float(np.nanstd(bv))
            rec[f"{met}_generalizable"] = float(np.nanmean(gv))
            rec[f"{met}_generalizable_std"] = float(np.nanstd(gv))
            rec[f"{met}_delta"] = float(np.nanmean(gv - bv))
            rec[f"{met}_wins"] = int(np.sum(gv > bv))
            ok = np.isfinite(gv - bv) & (gv != bv)
            rec[f"{met}_p"] = (float(wilcoxon(gv[ok], bv[ok]).pvalue)
                               if ok.sum() >= 3 else np.nan)
        out.append(rec)
    summ = pd.DataFrame(out).set_index("task")
    summ.to_csv(f"{a.out_prefix}_summary.csv")

    print("\n=== paired comparison, generalizable minus baseline ===")
    for task in TASKS:
        r = summ.loc[task]
        print(f"\n{task}  ({int(r.n_arms)} arms, {int(r.n_binders)} binders, "
              f"{int(r.n_features_baseline)} vs {int(r.n_features_generalizable)} features)")
        for met in METRICS:
            print(f"   {met:18} {r[f'{met}_baseline']:.4f} -> "
                  f"{r[f'{met}_generalizable']:.4f}  "
                  f"delta {r[f'{met}_delta']:+.4f}  "
                  f"wins {int(r[f'{met}_wins'])}/{a.n_seeds}  "
                  f"p {r[f'{met}_p']:.4f}")
    print(f"\nwrote {a.out_prefix}_summary.csv")


if __name__ == "__main__":
    main()
