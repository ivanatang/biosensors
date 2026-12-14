#!/usr/bin/env python3
"""Measures how strongly the library's designed positions are linked to each other.

A hold-one-residue-out test only probes extrapolation if the held-out choice is
genuinely unknown to the model. When the designed positions co-vary, the residue
at one position is recoverable from the other fifteen, the sequence model is never
really blind, and the holdout measures interpolation inside a design family rather
than a venture outside it. This script quantifies that recoverability so the
holdout results are read with the right caveat.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from seq_utils import variable_positions

TABLE = "ba_500ns_feat_table_280_orient.csv"


def main():
    """Reports per-position recoverability and writes it alongside the holdouts."""
    ba, _, _, _, _ = prepare_mode(TABLE, "pooled", label_col="Label_corr")
    seqs = ba["Sequence"].astype(str).str.strip().tolist()
    var_pos = variable_positions(seqs, min_entropy=0.1)

    rows = []
    for p in var_pos:
        target = np.array([s[p] for s in seqs])
        others = [q for q in var_pos if q != p]
        design = np.array(
            [
                [1.0 if s[q] == aa else 0.0 for s in seqs]
                for q in others
                for aa in sorted({s[q] for s in seqs})
            ]
        ).T
        acc = cross_val_score(
            RandomForestClassifier(n_estimators=200, random_state=0),
            design,
            target,
            cv=5,
        ).mean()
        majority = max(np.mean(target == a) for a in set(target))
        rows.append(
            {
                "position": p + 1,
                "n_residues": len(set(target)),
                "accuracy_from_other_positions": acc,
                "majority_guess": majority,
                "recoverable": acc > 0.9,
            }
        )
        print(
            f"  position {p + 1:<4} accuracy {acc:.3f}   "
            f"majority-guess {majority:.3f}"
            f"{'   <-- recoverable' if acc > 0.9 else ''}"
        )

    df = pd.DataFrame(rows)
    print(
        f"\n{int(df.recoverable.sum())} of {len(df)} positions are recoverable "
        f"from the other {len(df) - 1} at over 90 percent accuracy."
    )
    df.to_csv("analysis/ML/ba_position_linkage_280.csv", index=False)


if __name__ == "__main__":
    main()
