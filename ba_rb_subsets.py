#!/usr/bin/env python3
"""Compares minimal role_bridge subsets against the base and six-column sets.

The per-column ablation showed rb_d_site_tail carries essentially the whole
effect: on pooled auc_oof it is worth +0.0045 alone against +0.0033 for all six,
and the family with it removed scores below the base feature set. But that
ablation only ever tested one column or five, so the best configuration may be a
two- or three-column set it never evaluated. This script fills that gap.

The subsets are built around rb_d_site_tail plus the two columns with any
positive signal left (rb_d_latch, the best single column for LCA on auc_oof, and
rb_d_site_nuc), and each is contrasted against both ends: the base feature set,
which says whether the subset earns its place at all, and the full six, which
says whether dropping four or five columns costs anything.

Every subset sees the same cohort, labels, sequence clusters and seeds, so all
contrasts are paired. The role_bridge family is neither correlation-pruned nor
capped by K_PER_GROUP, so each subset's columns all survive feature selection.

Usage:
    python ba_rb_subsets.py --ba_table ba_500ns_feat_table_280_orient.csv \
        --mode pooled --n_seeds 20 --n_jobs 8
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ba_paired_seed_eval import evaluate, THRESHOLD_METRICS
from ba_rb_ablation import paired_delta
from ba_retrain_eval import prepare_mode
from ml_utils import ROLE_BRIDGE_COLS_ALL, N_SPLITS
from seq_utils import sequence_similarity_groups

METRICS = ["auc_fold", "auc_oof"] + THRESHOLD_METRICS

# Keyed by the short name used in the printed table. None means no role_bridge
# family at all. Ordered smallest first so the printed table reads as a
# progression from no family to the full six.
# The earlier sweep chose tail+latch+nuc out of six geometry columns. Adding the
# three persistence columns changes the question, so the subsets now separate the
# geometry from the persistence and test whether the spanning bridge in
# particular is what the geometry was missing. all6 is spelled out rather than
# taken from ROLE_BRIDGE_COLS because this sweep is what trimmed that constant
# to dist3+both: reading it from ml_utils would make a re-run silently compare
# the winner against itself instead of against the six candidates.
DIST3 = ["rb_d_site_tail", "rb_d_latch", "rb_d_site_nuc"]
PERSIST3 = ["rb_persist_gate", "rb_persist_latch", "rb_persist_both"]

SUBSETS = {
    "base":          None,
    "dist3":         list(DIST3),
    "persist3":      list(PERSIST3),
    "dist3+both":    DIST3 + ["rb_persist_both"],
    "dist3+latch":   DIST3 + ["rb_persist_latch"],
    "all6":          DIST3 + PERSIST3,
}


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--mode", default="pooled", choices=["lcam", "lca3s", "pooled"])
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--n_jobs", type=int, default=1,
                   help="Subsets evaluated in parallel. The classifier itself is "
                        "single-threaded, so this is the only parallelism available.")
    p.add_argument("--out_prefix", default=None)
    return p.parse_args()


def main():
    """Evaluates every subset on shared fold layouts and writes the comparison."""
    args = parse_args()
    prefix = args.out_prefix or f"ba_rb_subsets_{args.mode}"

    prepared = {}
    for name, cols in SUBSETS.items():
        prepared[name] = prepare_mode(args.ba_table, args.mode, args.label_col,
                                      with_role_bridge=(cols is not None),
                                      verbose=(name == "base"),
                                      role_bridge_cols=cols)
    n_feat = {n: len(prepared[n][3]) for n in prepared}
    for name, cols in SUBSETS.items():
        want = n_feat["base"] + (0 if cols is None else len(cols))
        if n_feat[name] != want:
            raise SystemExit(
                f"\nSubset {name!r} has {n_feat[name]} features, expected {want}. "
                "The table is missing some rb_* columns; rebuild it with "
                "build_ba_feat_table.py --role_bridge_csv.")
    print("Subsets: " + ", ".join(f"{n}({n_feat[n]})" for n in SUBSETS))

    ba = prepared["base"][0]
    y = prepared["base"][2]
    sequences = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(sequences,
                                        identity_threshold=args.identity_threshold)
    print(f"Sequence-similarity groups: {len(np.unique(groups))} "
          f"(identity threshold {args.identity_threshold})")

    jobs = [(name, seed) for seed in range(args.n_seeds) for name in SUBSETS]
    print(f"Evaluating {len(jobs)} subset-seeds on {args.n_jobs} worker(s)...")

    def one(name, seed):
        _, X, _, feature_cols, feature_group_cols = prepared[name]
        r = evaluate(X, y, groups, feature_cols, feature_group_cols, seed)
        r.update(seed=seed, variant=name)
        return r

    records = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(one)(name, seed) for name, seed in jobs)
    per_seed = pd.DataFrame(records)
    per_seed.to_csv(f"{prefix}_per_seed.csv", index=False)

    used = sorted(per_seed["auc_folds_used"].unique())
    if len(used) > 1 or used[0] != N_SPLITS:
        print(f"\nFolds contributing to auc_fold: {used} of {N_SPLITS}.")

    middle = [n for n in SUBSETS if n not in ("base", "all6")]
    rows = []
    for metric in METRICS:
        wide = per_seed.pivot(index="seed", columns="variant", values=metric)
        rows.append(paired_delta(wide, "all6", "base", metric))
        for name in middle:
            rows.append(paired_delta(wide, name, "base", metric))
            rows.append(paired_delta(wide, name, "all6", metric))
    summary = pd.DataFrame(rows)
    summary.insert(0, "mode", args.mode)
    summary.to_csv(f"{prefix}_summary.csv", index=False)

    for metric in ("auc_oof", "auc_fold", "recall", "f1"):
        sub = summary[summary["metric"] == metric]
        wide = per_seed.pivot(index="seed", columns="variant", values=metric)
        print(f"\n=== {metric}, paired over {args.n_seeds} seeds ({args.mode}) ===")
        print(f"  {'subset':<18}{'mean':>9}{'vs base':>11}{'wins':>7}"
              f"{'vs all6':>11}{'wins':>7}")
        for name in SUBSETS:
            mean = wide[name].mean()
            if name == "base":
                vb = vb_w = "-"
                va = sub[(sub.treat == "all6") & (sub.ref == "base")].iloc[0]
                va_s = f"{-va['delta']:+.4f}"
                va_w = f"{int(va['n_seeds'] - va['wins'] - va['ties'])}/{int(va['n_seeds'])}"
            elif name == "all6":
                r = sub[(sub.treat == "all6") & (sub.ref == "base")].iloc[0]
                vb, vb_w = f"{r['delta']:+.4f}", f"{int(r['wins'])}/{int(r['n_seeds'])}"
                va_s = va_w = "-"
            else:
                rb = sub[(sub.treat == name) & (sub.ref == "base")].iloc[0]
                ra = sub[(sub.treat == name) & (sub.ref == "all6")].iloc[0]
                vb = f"{rb['delta']:+.4f}"
                vb_w = f"{int(rb['wins'])}/{int(rb['n_seeds'])}"
                va_s = f"{ra['delta']:+.4f}"
                va_w = f"{int(ra['wins'])}/{int(ra['n_seeds'])}"
            print(f"  {name:<18}{mean:>9.4f}{vb:>11}{vb_w:>7}{va_s:>11}{va_w:>7}")

    print(f"\nSaved -> {prefix}_per_seed.csv")
    print(f"Saved -> {prefix}_summary.csv")


if __name__ == "__main__":
    main()
