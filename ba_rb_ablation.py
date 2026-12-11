#!/usr/bin/env python3
"""Ablates the six role_bridge columns to find which ones carry the effect.

The paired 20-seed comparison on 280 arms showed the whole six-column family is
worth about +0.003 pooled AUC and a +0.018 LCA recall gain, while costing
LCA-3-S about -0.005 AUC. Those are small enough that the family could easily be
one or two useful columns plus four that add variance. This script measures each
column two ways on the identical fold layouts:

    add-one    base + that column alone. What the column is worth by itself,
               which answers "could a two-column version do as well".
    leave-one-out  all six minus that column, compared against all six. What the
               column adds on top of the others, which is near zero for a column
               whose information another already carries.

A column that wins on add-one but not on leave-one-out is redundant, not useless,
so both directions are needed: neither alone identifies a minimal subset.

Every variant sees the same seeds, the same cohort and the same sequence
clusters, so all comparisons are paired. The role_bridge family is neither
correlation-pruned nor capped by K_PER_GROUP, so each variant's columns all
survive feature selection and a difference cannot come from the selector.

Usage:
    python ba_rb_ablation.py --ba_table ba_500ns_feat_table_280_orient.csv \
        --mode pooled --n_seeds 20 --n_jobs 8
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ba_paired_seed_eval import evaluate, THRESHOLD_METRICS
from ba_retrain_eval import prepare_mode
from ml_utils import ROLE_BRIDGE_COLS_ALL, N_SPLITS
from seq_utils import sequence_similarity_groups

METRICS = ["auc_fold", "auc_oof"] + THRESHOLD_METRICS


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
                   help="Variants evaluated in parallel. The classifier itself is "
                        "single-threaded, so this is the only parallelism available.")
    p.add_argument("--out_prefix", default=None)
    return p.parse_args()


def build_variants(cols):
    """Names the feature sets to evaluate.

    Args:
        cols: The full list of role_bridge column names.

    Returns:
        dict: Variant name to the role_bridge subset it uses, where None means
        the base feature set with no role_bridge family at all.
    """
    variants = {"base": None, "all6": list(cols)}
    for c in cols:
        variants[f"add__{c}"] = [c]
        variants[f"drop__{c}"] = [x for x in cols if x != c]
    return variants


def paired_delta(wide, treat, ref, metric):
    """Summarises one paired contrast between two variants.

    Args:
        wide: DataFrame indexed by seed with one column per variant.
        treat: Variant whose value is taken as the treatment.
        ref: Variant it is compared against.
        metric: Metric name, carried through to the output row.

    Returns:
        dict: The two means, the mean and SD of the paired difference, and how
        many of the seeds the treatment won. No p-value: this script runs 12
        contrasts per metric per mode, so per-contrast p-values would need a
        multiplicity correction to mean anything and the win count plus the SD
        is the honest summary at this scale.
    """
    from scipy.stats import wilcoxon
    d = (wide[treat] - wide[ref]).dropna()
    if len(d) == 0 or (d == 0).all():
        p = np.nan
    else:
        p = float(wilcoxon(d, zero_method="zsplit").pvalue)
    return {"metric": metric, "contrast": f"{treat} vs {ref}",
            "treat": treat, "ref": ref,
            "treat_mean": wide[treat].mean(), "ref_mean": wide[ref].mean(),
            "delta": d.mean(), "delta_sd": d.std(),
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "n_seeds": len(d), "wilcoxon_p_uncorrected": p}


def main():
    """Runs the add-one and leave-one-out ablations and writes their summaries."""
    args = parse_args()
    prefix = args.out_prefix or f"ba_rb_ablation_{args.mode}"
    variants = build_variants(ROLE_BRIDGE_COLS_ALL)

    # One cohort for every variant: same rows, same labels, same clusters, so
    # only the column set differs and all contrasts are paired.
    prepared = {}
    for name, cols in variants.items():
        prepared[name] = prepare_mode(args.ba_table, args.mode, args.label_col,
                                      with_role_bridge=(cols is not None),
                                      verbose=(name == "base"),
                                      role_bridge_cols=cols)
    n_feat = {n: len(prepared[n][3]) for n in prepared}
    if n_feat["all6"] != n_feat["base"] + len(ROLE_BRIDGE_COLS_ALL):
        raise SystemExit(
            f"\nall6 has {n_feat['all6']} features and base has {n_feat['base']}, "
            f"so the table is missing some of {list(ROLE_BRIDGE_COLS_ALL)}. Rebuild it "
            "with build_ba_feat_table.py --role_bridge_csv.")
    print(f"Variants: {len(variants)}  (base {n_feat['base']} features, "
          f"all6 {n_feat['all6']})")

    ba, _, y = prepared["base"][0], prepared["base"][1], prepared["base"][2]
    sequences = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(sequences,
                                        identity_threshold=args.identity_threshold)
    print(f"Sequence-similarity groups: {len(np.unique(groups))} "
          f"(identity threshold {args.identity_threshold})")

    jobs = [(name, seed) for seed in range(args.n_seeds) for name in variants]
    print(f"Evaluating {len(jobs)} variant-seeds on {args.n_jobs} worker(s)...")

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

    rows = []
    for metric in METRICS:
        wide = per_seed.pivot(index="seed", columns="variant", values=metric)
        rows.append(paired_delta(wide, "all6", "base", metric))
        for c in ROLE_BRIDGE_COLS_ALL:
            rows.append(paired_delta(wide, f"add__{c}", "base", metric))
            # all6 vs drop, so a positive delta always means "the column helps",
            # matching the sign convention of the add-one contrast.
            rows.append(paired_delta(wide, "all6", f"drop__{c}", metric))
    summary = pd.DataFrame(rows)
    summary.insert(0, "mode", args.mode)
    summary.to_csv(f"{prefix}_summary.csv", index=False)

    for metric in ("auc_oof", "auc_fold", "recall", "f1"):
        sub = summary[summary["metric"] == metric]
        print(f"\n=== {metric}, paired over {args.n_seeds} seeds "
              f"({args.mode}) ===")
        full = sub[sub["contrast"] == "all6 vs base"].iloc[0]
        print(f"  all six vs base: {full['ref_mean']:.4f} -> "
              f"{full['treat_mean']:.4f} ({full['delta']:+.4f}, "
              f"{int(full['wins'])}/{int(full['n_seeds'])})")
        print(f"  {'column':<22}{'add-one':>12}{'wins':>7}"
              f"{'marginal':>12}{'wins':>7}")
        for c in ROLE_BRIDGE_COLS_ALL:
            a = sub[sub["treat"] == f"add__{c}"].iloc[0]
            m = sub[sub["ref"] == f"drop__{c}"].iloc[0]
            print(f"  {c:<22}{a['delta']:>+12.4f}"
                  f"{str(int(a['wins'])) + '/' + str(int(a['n_seeds'])):>7}"
                  f"{m['delta']:>+12.4f}"
                  f"{str(int(m['wins'])) + '/' + str(int(m['n_seeds'])):>7}")

    print(f"\nSaved -> {prefix}_per_seed.csv")
    print(f"Saved -> {prefix}_summary.csv")


if __name__ == "__main__":
    main()
