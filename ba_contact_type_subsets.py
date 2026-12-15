#!/usr/bin/env python3
"""Tests whether widening the contact_type family past its three columns helps.

The contact-type table scores six categories of residue in contact with the
ligand (hydrophobic, polar, positively charged, negatively charged, other,
total) with three statistics each, eighteen columns in all, but only the three
negatively charged ones were ever carried into the model. On the 280-arm cohort
the negative category separates best pooled and for LCA-3-S while polar beats it
for LCA, so the current choice is defensible rather than uniquely correct.

A caveat that drives the variant list: contact_type is in neither K_PER_GROUP
nor CORR_PRUNE_GROUPS, so the group-aware selector keeps every column it is
given. Widening the family therefore adds all of it, and the pipeline does not
quietly discard the columns that do not separate. The capped variants exist to
test the other reading, that selection should be left to handle the width.

Every variant sees the same cohort, labels, sequence clusters and seeds, so all
contrasts are paired.

Usage:
    python ba_contact_type_subsets.py --ba_table ba_500ns_feat_table_280_contact.csv \
        --mode pooled --n_seeds 20 --n_jobs 7
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import roc_auc_score

from ba_paired_seed_eval import THRESHOLD_METRICS
from ba_rb_ablation import paired_delta
from ba_retrain_eval import prepare_mode
from ml_utils import (CORR_PRUNE_GROUPS, K_PER_GROUP, N_SPLITS, SCORING,
                      make_pipeline)
from seq_utils import sequence_similarity_groups

METRICS = ["auc_fold", "auc_oof"] + THRESHOLD_METRICS

CATEGORIES = ["hydrophobic", "polar", "pos_charged", "neg_charged", "other", "total"]


def cat_cols(*cats):
    """Names the three contact-type columns of each category.

    Args:
        *cats (str): Category names, e.g. "polar".

    Returns:
        list[str]: mean_n_, std_n_ and occ_n_<cat>_gt0 for each, in order.
    """
    out = []
    for c in cats:
        out += [f"mean_n_{c}", f"std_n_{c}", f"occ_n_{c}_gt0"]
    return out


# cap and prune say how the selector should treat the group, overriding the
# module defaults for this variant only. None leaves the defaults alone, which
# for contact_type means no cap and no pruning.
VARIANTS = {
    "neg3":          dict(cols=cat_cols("neg_charged")),
    "neg3+polar3":   dict(cols=cat_cols("neg_charged", "polar")),
    "all18":         dict(cols=cat_cols(*CATEGORIES)),
    "all18_cap3":    dict(cols=cat_cols(*CATEGORIES), cap=3, prune=True),
    "all18_cap6":    dict(cols=cat_cols(*CATEGORIES), cap=6, prune=True),
}


def evaluate(X, y, groups, feature_cols, feature_group_cols, seed, cap, prune):
    """Cross-validates one variant on one fold layout.

    A local copy of ba_paired_seed_eval.evaluate, which cannot be reused here
    because it has no way to pass a per-group budget to the selector.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster id per row, held together across folds.
        feature_cols (list[str]): Column names matching X's columns.
        feature_group_cols (dict): Feature family mapping for the selector.
        seed (int): CV shuffle seed, which fixes the fold layout.
        cap (int | None): Cap on contact_type columns kept, or None for no cap.
        prune (bool): Whether to correlation-prune contact_type first.

    Returns:
        dict: Metric name to value, including auc_fold, auc_oof and the
        threshold metrics, plus auc_folds_used.
    """
    kpg = dict(K_PER_GROUP)
    if cap is not None:
        kpg["contact_type"] = cap
    cpg = set(CORR_PRUNE_GROUPS) | ({"contact_type"} if prune else set())

    pipe = make_pipeline(feature_group_cols, feature_cols,
                         k_per_group=kpg, corr_prune_groups=cpg)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=SCORING)

    out = {m: float(np.mean(res[f"test_{m}"])) for m in THRESHOLD_METRICS}
    fold_auc = res["test_roc_auc"]
    out["auc_fold"] = float(np.nanmean(fold_auc))
    out["auc_folds_used"] = int(np.sum(~np.isnan(fold_auc)))

    prob = np.zeros(len(y), dtype=float)
    for tr, te in StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                                       random_state=seed).split(X, y, groups):
        p = make_pipeline(feature_group_cols, feature_cols,
                          k_per_group=kpg, corr_prune_groups=cpg).fit(X[tr], y[tr])
        prob[te] = p.predict_proba(X[te])[:, 1]
    out["auc_oof"] = float(roc_auc_score(y, prob))
    return out


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_contact.csv")
    p.add_argument("--mode", default="pooled", choices=["lcam", "lca3s", "pooled"])
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=20)
    p.add_argument("--n_jobs", type=int, default=1)
    p.add_argument("--out_prefix", default=None)
    return p.parse_args()


def main():
    """Evaluates every contact_type width on shared fold layouts."""
    args = parse_args()
    prefix = args.out_prefix or f"ba_contact_subsets_{args.mode}"

    ba, X_base, y, fc_base, fg_base = prepare_mode(
        args.ba_table, args.mode, args.label_col, with_role_bridge=True,
        verbose=True)
    # Build every variant's matrix from the frame prepare_mode returns, not from
    # a fresh read of the table. prepare_mode selects this mode's rows and, for
    # pooled, synthesises the is_lca3s indicator, which exists in no file on
    # disk; re-reading the CSV loses it and silently changes the row set too.
    table = ba

    prepared = {}
    for name, spec in VARIANTS.items():
        cols = spec["cols"]
        miss = [c for c in cols if c not in table.columns]
        if miss:
            raise SystemExit(f"{args.ba_table} is missing {miss}. Rebuild it with the "
                             "full contact-type panel, not just the negative category.")
        fgc = {g: list(v) for g, v in fg_base.items()}
        fgc["contact_type"] = list(cols)
        fcs = [c for cols_ in fgc.values() for c in cols_]
        prepared[name] = (table[fcs].to_numpy(dtype=float), fcs, fgc,
                          spec.get("cap"), spec.get("prune", False))

    print("Variants: " + ", ".join(
        f"{n}({len(prepared[n][1])}" + (f", cap {prepared[n][3]}" if prepared[n][3] else "")
        + ")" for n in VARIANTS))

    groups = sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(),
        identity_threshold=args.identity_threshold)
    print(f"Sequence-similarity groups: {len(np.unique(groups))} "
          f"(identity threshold {args.identity_threshold})")

    jobs = [(name, seed) for seed in range(args.n_seeds) for name in VARIANTS]
    print(f"Evaluating {len(jobs)} variant-seeds on {args.n_jobs} worker(s)...")

    def one(name, seed):
        X, fcs, fgc, cap, prune = prepared[name]
        r = evaluate(X, y, groups, fcs, fgc, seed, cap, prune)
        r.update(seed=seed, variant=name, n_features=len(fcs))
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
        for name in VARIANTS:
            if name == "neg3":
                continue
            rows.append(paired_delta(wide, name, "neg3", metric))
        print(f"\n=== {metric}, paired over {args.n_seeds} seeds ({args.mode}) ===")
        print(f"  {'variant':<14} {'mean':>8} {'vs neg3':>10} {'wins':>6} {'p':>9}")
        print(f"  {'neg3':<14} {wide['neg3'].mean():>8.4f} {'-':>10} {'-':>6} {'-':>9}")
        for name in VARIANTS:
            if name == "neg3":
                continue
            r = rows[-len(VARIANTS) + 1 + list(VARIANTS).index(name) - 1]
            r = [x for x in rows if x["treat"] == name and x["metric"] == metric][0]
            print(f"  {name:<14} {wide[name].mean():>8.4f} {r['delta']:>+10.4f} "
                  f"{r['wins']:>3}/{args.n_seeds:<2} {r['wilcoxon_p_uncorrected']:>9.4f}")

    summ = pd.DataFrame(rows)
    summ.insert(0, "mode", args.mode)
    summ.to_csv(f"{prefix}_summary.csv", index=False)
    print(f"\nSaved -> {prefix}_per_seed.csv\nSaved -> {prefix}_summary.csv")


if __name__ == "__main__":
    main()
