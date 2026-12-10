#!/usr/bin/env python3
"""Shared cohort labelling and overwrite protection for the aggregator scripts.

The per-cohort aggregators name their combined output from the analysis
window, ligand region and run suffix only, with nothing identifying which
set of sequences produced it. That is fine while one cohort exists and
silently destructive once a second one does: aggregating the 228-arm bile
acid set wrote over the 95-sequence LCA cohort's
gate_latch_bridge_all_40_500ns_core_qfix.csv, which is an input to
build_qfix_feat_table.py and therefore to the trained model. The loss was
recoverable only because the per-arm CSVs it is built from still existed.

Two layers, because a naming convention alone only works when remembered:

  1. --cohort adds a label to the filename. Default "" reproduces the
     existing names exactly, so re-running the LCA cohort still writes (and
     overwrites) the same files it always did.
  2. guard_overwrite() refuses to write when doing so would drop sequences
     already in the target file, which is what a cohort collision looks
     like regardless of whether --cohort was passed.

The guard permits the harmless cases: rewriting the same cohort, and
growing a cohort by adding sequences. It blocks only an actual loss of rows.
"""
import os
import sys

import pandas as pd


def add_cohort_arg(parser):
    """Adds the --cohort and --force flags to an argument parser.

    Args:
        parser (argparse.ArgumentParser): Parser to extend.
    """
    parser.add_argument(
        "--cohort", default="",
        help="Short label for the sequence set (e.g. 'ba', 'qfix_all95'), "
             "inserted into the output filename so two cohorts cannot write "
             "to the same path. Default: '', the original unlabelled names.")
    parser.add_argument(
        "--force", action="store_true",
        help="Write even if it would drop sequences already present in the "
             "target file. Only use this when the removal is intended.")


def cohort_tag(args):
    """Builds the filename fragment for the cohort label.

    Args:
        args (argparse.Namespace): Parsed args carrying --cohort. A parser
            that never called add_cohort_arg() yields the empty default.

    Returns:
        str: "_<cohort>", or "" when no cohort was given.
    """
    cohort = getattr(args, "cohort", "") or ""
    cohort = cohort.strip().strip("_")
    return f"_{cohort}" if cohort else ""


def guard_overwrite(path, new_seq_ids, force=False, id_column="seq_id"):
    """Aborts if writing `path` would drop sequences it already holds.

    A cohort collision shows up as an existing file whose sequences are
    absent from the incoming set. Rewriting the same cohort, or adding to
    it, leaves nothing behind and is allowed.

    Args:
        path (str): Output path about to be written.
        new_seq_ids: Sequence IDs that are about to be written.
        force (bool): Write anyway, reporting what is being dropped.
        id_column (str): Column holding the sequence IDs.

    Raises:
        SystemExit: The write would drop sequences and `force` is False.
    """
    if not os.path.isfile(path):
        return
    try:
        existing = pd.read_csv(path, usecols=[id_column])
    except (ValueError, pd.errors.EmptyDataError):
        # No usable ID column (an unrelated or truncated file). Nothing can
        # be checked, so say so rather than pretend the write is verified.
        print(f"WARNING: {path} exists but has no '{id_column}' column; "
              f"cannot check for an overwrite.", file=sys.stderr)
        return

    dropped = sorted(set(existing[id_column]) - set(new_seq_ids))
    if not dropped:
        return

    shown = ", ".join(dropped[:5]) + (f", ... (+{len(dropped) - 5} more)"
                                      if len(dropped) > 5 else "")
    message = (
        f"\nRefusing to overwrite {path}\n"
        f"  It holds {len(dropped)} sequence(s) absent from this run: {shown}\n"
        f"  This is what a different cohort writing to a shared filename looks "
        f"like.\n"
        f"  Pass --cohort <label> to write to a separate file, or --force to "
        f"overwrite deliberately.\n")
    if not force:
        raise SystemExit(message)
    print(message.replace("Refusing to overwrite", "FORCED overwrite of"),
          file=sys.stderr)
