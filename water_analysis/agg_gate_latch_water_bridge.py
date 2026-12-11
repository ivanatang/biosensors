"""Aggregates and tests per-sequence gate-latch-ligand water bridge results.

Combines the per-sequence CSVs from gate_latch_water_bridge.py and tests
whether bridge occupancy differs Binder vs False Positive, following this
repo's established significance-screening convention (Mann-Whitney U,
Cohen's d, rank-AUC, BH-FDR across tested features; see
agg_residue_atom_split.py / core_vs_tail_regions.py for the same pattern
elsewhere in this repo).

Usage:
    python agg_gate_latch_water_bridge.py
    python agg_gate_latch_water_bridge.py --start-ns 40 --end-ns 500 --ligand-region core
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agg_output_guard

out_dir       = "/projects/ivta1597/biosensors/water_analysis"
results_base  = "/scratch/alpine/ivta1597/LCA_boltz_models"

GROUP_A, GROUP_B = "Binder", "False Positive"


def cohens_d(a, b):
    """Computes Cohen's d effect size between two samples.

    Args:
        a: First sample (array-like).
        b: Second sample (array-like).

    Returns:
        float: Standardized mean difference (a - b), pooled SD. 0.0 if
        pooled variance is non-positive.
    """
    na, nb = len(a), len(b)
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if pooled_var <= 0:
        return 0.0
    return (a.mean() - b.mean()) / np.sqrt(pooled_var)


def rank_auc(a, b):
    """Computes the AUC of using the feature value to separate two groups.

    Args:
        a: Sample treated as the positive class (label 1).
        b: Sample treated as the negative class (label 0).

    Returns:
        float: ROC-AUC. 0.5 means no separation, >0.5 means `a` tends
        higher, <0.5 means `b` tends higher.
    """
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    scores = np.r_[a, b]
    return roc_auc_score(y, scores)


def bh_fdr(pvals):
    """Applies a Benjamini-Hochberg FDR correction to a set of p-values.

    Args:
        pvals: Array-like of raw p-values.

    Returns:
        numpy.ndarray: FDR-adjusted q-values, same order as `pvals`.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n)
    out[order] = q
    return out


def load_seq_list(seq_list_path):
    """Loads a seq_ids.txt-style file of seq_id/seq_type/custom_dir rows.

    Mirrors aggregate_r_scores.py's load_seq_list so the same file (two or
    three tab-separated columns) works for both aggregators.

    Args:
        seq_list_path (str): Path to the seq_ids.txt-style file. Blank
            lines and lines starting with "#" are skipped.

    Returns:
        list[tuple]: (seq_id, seq_type, custom_dir_or_None) per row.
    """
    entries = []
    with open(seq_list_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.replace(',', '\t').split('\t')]
            seq_id   = parts[0]
            seq_type = parts[1] if len(parts) > 1 else 'Unknown'
            custom   = parts[2] if len(parts) > 2 else None
            entries.append((seq_id, seq_type, custom))
    return entries


def get_csv_path(seq_id, base, custom_dir, tag, region_tag, suffix):
    """Builds the path to a sequence's water-bridge summary CSV.

    Matches gate_latch_water_bridge.py's own output path exactly (the
    filename carries no suffix, only the containing directory does).

    Args:
        seq_id (str): Sequence ID, used to infer the subdirectory from its
            naming suffix (_binder/_nb/_low_pkt/_fail_gate) when no custom
            directory is given.
        base (str): Root results directory.
        custom_dir (str | None): Explicit base path override from
            seq_ids.txt, used instead of `base`/inferred subdir if set.
        tag (str): Run tag (e.g. "0_500ns").
        region_tag (str): Ligand-region suffix ("" or "_core"/"_tail").
        suffix (str): Run-directory/output suffix (e.g. "_qfix").

    Returns:
        str: Full path to the summary CSV.
    """
    dirname  = f"gate_latch_water_bridge_{tag}{region_tag}{suffix}"
    filename = f"{seq_id}_gate_latch_bridge_{tag}{region_tag}.csv"

    if custom_dir:
        return os.path.join(custom_dir, dirname, filename)

    if seq_id.endswith('_binder'):
        subdir = 'binders'
    elif seq_id.endswith('_nb'):
        subdir = 'nonbinders'
    elif seq_id.endswith('_low_pkt'):
        subdir = 'neg_low_pkt'
    elif seq_id.endswith('_fail_gate'):
        subdir = 'neg_fail_gate'
    else:
        subdir = None

    if subdir:
        return os.path.join(base, subdir, seq_id, dirname, filename)

    return os.path.join(base, seq_id, dirname, filename)


def compare_groups(df, col, group_a=GROUP_A, group_b=GROUP_B, min_n=5):
    """Runs a Mann-Whitney U test between two groups for one column.

    Args:
        df: DataFrame containing `col` and a `seq_type` column.
        col (str): Name of the column to compare.
        group_a: `seq_type` value for the first group (default: GROUP_A).
        group_b: `seq_type` value for the second group (default: GROUP_B).
        min_n (int): Minimum non-NaN samples required per group; returns
            None below this (default: 5).

    Returns:
        dict | None: n, mean, Cohen's d, rank-AUC, and p-value for each
        group, or None if either group has fewer than `min_n` samples.
    """
    a = df.loc[df["seq_type"] == group_a, col].dropna().values
    b = df.loc[df["seq_type"] == group_b, col].dropna().values
    if len(a) < min_n or len(b) < min_n:
        return None
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    return dict(n_binder=len(a), n_fp=len(b), mean_binder=a.mean(), mean_fp=b.mean(),
                cohens_d=cohens_d(a, b), auc=rank_auc(a, b), p=p)


def main():
    """Aggregates water-bridge CSVs and runs the Binder vs FP significance test."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq_list', default="/projects/ivta1597/biosensors/seq_ids_orig.txt")
    parser.add_argument('--start-ns', type=float, default=0.0,
                        help="Default 0, matching gate_latch_water_bridge.py's new default "
                             "(needed for first_appearance_ns to be meaningful).")
    parser.add_argument('--end-ns',   type=float, default=500.0)
    parser.add_argument('--ligand-region', choices=['whole', 'core', 'tail'], default='core')
    parser.add_argument('--suffix', default='',
                        help="Run-directory/output suffix, e.g. '_qfix', matching "
                             "whatever gate_latch_water_bridge.py was run with for "
                             "these sequences (default: '', the standard directory). "
                             "Also appended to this script's own output filenames so "
                             "a _qfix run never overwrites the standard one.")
    parser.add_argument('--base', default=results_base)
    agg_output_guard.add_cohort_arg(parser)
    args = parser.parse_args()

    TAG        = f"{int(args.start_ns)}_{int(args.end_ns)}ns"
    REGION_TAG = "" if args.ligand_region == "whole" else f"_{args.ligand_region}"
    # Window/region/suffix alone don't say WHICH sequence set produced the
    # file, so a second cohort lands on the first one's path. See
    # agg_output_guard for the cohort label and the overwrite check.
    COHORT_TAG = agg_output_guard.cohort_tag(args)

    combined_out = os.path.join(out_dir, f"gate_latch_bridge_all{COHORT_TAG}_{TAG}{REGION_TAG}{args.suffix}.csv")
    stats_out    = os.path.join(out_dir, f"gate_latch_bridge_binder_vs_fp_stats{COHORT_TAG}_{TAG}{REGION_TAG}{args.suffix}.csv")

    print(f"Window      : {args.start_ns:.0f}-{args.end_ns:.0f} ns  (tag: {TAG})")
    print(f"Region      : {args.ligand_region}")
    print(f"Seq list    : {args.seq_list}")

    # Build explicit per-sequence paths from seq_list rather than globbing
    # the results tree, which would also pick up leftover output from any
    # sequence no longer in the current cohort (e.g. seq_ids_orig.txt's
    # superseded 200-sequence list).
    seq_list = load_seq_list(args.seq_list)

    rows    = []
    missing = []
    for seq_id, seq_type, custom_dir in seq_list:
        path = get_csv_path(seq_id, args.base, custom_dir, TAG, REGION_TAG, args.suffix)
        if not os.path.exists(path):
            print(f"  MISSING: {path}")
            missing.append(seq_id)
            continue
        df = pd.read_csv(path)
        df["seq_type"] = seq_type
        rows.append(df)

    print(f"Found {len(rows)} of {len(seq_list)} summary files")
    if not rows:
        raise FileNotFoundError(
            f"No summary CSVs found for any sequence in {args.seq_list}.\n"
            f"Run submit_gate_latch_water_bridge.sh first and wait for jobs to finish."
        )

    combined = pd.concat(rows, ignore_index=True)

    if missing:
        print(f"\nWARNING: {len(missing)} sequences missing water-bridge results: {missing}")
    else:
        print("All sequences accounted for.")

    agg_output_guard.guard_overwrite(combined_out, combined["seq_id"], args.force)
    combined.to_csv(combined_out, index=False)
    print(f"\nSaved combined table: {combined_out}  (shape={combined.shape})")

    # Binder vs False Positive stats. First five features are
    # occupancy/strength (periodic-boundary-corrected); last five are
    # dynamics. Occupancy can be high while still made of many short on/off
    # runs, so both are tested rather than assuming occupancy speaks for
    # dynamics too.
    features = ["gate_bridge_occupancy", "latch_bridge_occupancy",
                "co_occurrence_occupancy", "triple_bridge_occupancy",
                "mean_n_triple_bridge_waters",
                "first_appearance_ns", "n_runs", "n_distinct_waters",
                "mean_run_duration_ns", "median_run_duration_ns"]

    rows = []
    for feat in features:
        result = compare_groups(combined, feat)
        if result is None:
            continue
        result["feature"] = feat
        rows.append(result)

    if not rows:
        print("\nNot enough Binder/False Positive sequences with valid data to test.")
        return

    stats_df = pd.DataFrame(rows)
    stats_df["q"] = bh_fdr(stats_df["p"].values)
    stats_df = stats_df[["feature", "n_binder", "n_fp", "mean_binder", "mean_fp",
                          "cohens_d", "auc", "p", "q"]].sort_values("p")

    stats_df.to_csv(stats_out, index=False)
    print(f"\nGate-latch-ligand water bridge -- Binder vs False Positive:")
    print(stats_df.to_string(index=False))
    print(f"\nSaved stats: {stats_out}")
    print(f"\nReminder: HAB1 is not present in these simulations, so a positive result "
          f"here means the gate-latch-ligand SUB-network can assemble on its own, not "
          f"that it reproduces the full published gate-latch-ligand-HAB1(Trp) network.")


if __name__ == "__main__":
    main()
