#!/usr/bin/env python3
"""Asks how much of the model's skill survives once sequence identity is known.

The top MDI feature, "G163 RMSF", is largely a proxy for which residue the
design placed at position 163: a one-bit lookup, "is residue 163 a glycine",
reaches ROC AUC 0.855 against the full model's 0.887. That raises a fair
question about every MD-derived feature in the table, so this script compares
three feature sets on identical folds:

    seq     one-hot of the positions that vary across the library
    md      the model's own MD-derived features
    md_seq  both together

If md_seq beats seq, the trajectories carry information the sequence does not.
If it does not, the pipeline is an expensive sequence lookup.

A second, stricter test holds sequence nearly fixed by restricting to arms that
share a residue at position 163, where any remaining skill cannot come from
that position at all.

Usage:
    python ba_sequence_control.py
    python ba_sequence_control.py --n_seeds 10
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, make_pipeline
from seq_utils import sequence_similarity_groups


def varying_positions(seqs):
    """Finds the sequence positions that are not constant across the library.

    Args:
        seqs: Sequence strings, all the same length.

    Returns:
        Sorted list of zero-based positions that take more than one residue.
    """
    n = len(seqs[0])
    return [i for i in range(n) if len({s[i] for s in seqs}) > 1]


def one_hot(seqs, positions):
    """One-hot encodes the given sequence positions.

    Args:
        seqs: Sequence strings.
        positions: Zero-based positions to encode.

    Returns:
        Tuple of (matrix, column names).
    """
    cols, names = [], []
    for i in positions:
        col = np.array([s[i] for s in seqs])
        for aa in sorted(set(col)):
            cols.append((col == aa).astype(float))
            names.append(f"seq_{i+1}{aa}")
    return np.column_stack(cols), names


def grouped_oof_auc(X, y, groups, fgc, feat_cols, seeds):
    """Scores a feature set by pooled out-of-fold AUC over several split seeds.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster ids, kept whole across folds.
        fgc: Feature-group mapping for make_pipeline.
        feat_cols: Ordered feature column names.
        seeds: Split seeds to average over.

    Returns:
        Tuple of (mean AUC, SD across seeds, per-seed list).
    """
    out = []
    for seed in seeds:
        oof = np.zeros(len(y), dtype=float)
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            pipe = make_pipeline(fgc, feat_cols)
            pipe.fit(X[tr], y[tr])
            oof[te] = pipe.predict_proba(X[te])[:, 1]
        out.append(roc_auc_score(y, oof))
    return float(np.mean(out)), float(np.std(out)), out


def parse_args():
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--meta", default="ba_arm_metadata_280.csv")
    p.add_argument("--mode", default="pooled")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--out", default="analysis/ML/ba_sequence_control_280.csv")
    return p.parse_args()


def main():
    """Runs the three-way comparison and the fixed-residue subgroup test."""
    args = parse_args()
    seeds = list(range(args.n_seeds))
    ba, Xmd, y, md_cols, fgc = prepare_mode(
        args.ba_table, args.mode, label_col=args.label_col, with_role_bridge=True)
    meta = pd.read_csv(args.meta)[["seq_id", "Sequence"]]
    seqs = (ba[["name"]].merge(meta, left_on="name", right_on="seq_id", how="left")
            ["Sequence"].astype(str).str.strip().tolist())
    if any(s == "nan" for s in seqs):
        raise SystemExit("some arms have no sequence in the metadata table")
    pos = varying_positions(seqs)
    Xseq, seq_cols = one_hot(seqs, pos)
    groups = sequence_similarity_groups(seqs, identity_threshold=args.identity_threshold)
    print(f"{len(y)} arms, {int(y.sum())} binders, {len(set(groups))} clusters")
    print(f"{len(pos)} of {len(seqs[0])} positions vary -> {len(seq_cols)} one-hot columns")

    # The selector prunes and caps per family, so the sequence block is given its
    # own family rather than being folded into an existing one, where the per-group
    # cap would silently discard most of it.
    variants = {
        "seq":    (Xseq, seq_cols, {"sequence": seq_cols}),
        "md":     (Xmd, md_cols, fgc),
        "md_seq": (np.hstack([Xmd, Xseq]), md_cols + seq_cols,
                   {**fgc, "sequence": seq_cols}),
    }
    rows = []
    for name, (X, cols, g) in variants.items():
        mu, sd, per = grouped_oof_auc(X, y, groups, g, cols, seeds)
        rows.append(dict(test="all arms", variant=name, n=len(y), binders=int(y.sum()),
                         n_features=len(cols), auc=mu, sd=sd))
        print(f"  {name:7s} {len(cols):4d} features   AUC {mu:.4f} +/- {sd:.4f}")

    # Stricter test: hold position 163 fixed, so no model can use it.
    aa163 = np.array([s[162] for s in seqs])
    for aa in sorted(set(aa163)):
        m = aa163 == aa
        if m.sum() < 40 or y[m].sum() < 8 or (1 - y[m]).sum() < 8:
            continue
        gsub = np.asarray(groups)[m]
        print(f"\n  position 163 fixed at {aa}: {m.sum()} arms, "
              f"{int(y[m].sum())} binders, {len(set(gsub))} clusters")
        for name, (X, cols, g) in variants.items():
            try:
                mu, sd, _ = grouped_oof_auc(X[m], y[m], gsub, g, cols, seeds)
            except ValueError as e:
                print(f"    {name:7s} skipped: {e}")
                continue
            rows.append(dict(test=f"163 fixed at {aa}", variant=name, n=int(m.sum()),
                             binders=int(y[m].sum()), n_features=len(cols),
                             auc=mu, sd=sd))
            print(f"    {name:7s} AUC {mu:.4f} +/- {sd:.4f}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
