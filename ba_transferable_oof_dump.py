#!/usr/bin/env python3
"""Dumps out-of-fold probabilities for the pooled transferable-schema model.

The full-schema model's out-of-fold predictions are stored by
ba_task_perf_eval.py, which is what the threshold analysis reads. The
transferable schema (the 62 columns left after dropping the families defined
against bile acid chemistry) had only summary metrics stored, so its operating
point could not be chosen the same way. This writes the same kind of dump for
it, so both schemas in the shipped bundle can be set to comparable thresholds.

Usage:
    python ba_transferable_oof_dump.py --n_seeds 10
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, make_pipeline, sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_persist.csv"
OUT = "analysis/ML/transferable/ba_transferable_oof.csv.gz"


def main():
    """Writes per-seed out-of-fold probabilities for the transferable schema."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    ba, X, y, fcols, fgc = prepare_mode(TABLE, "pooled", transferable_only=True,
                                        verbose=False)
    groups = np.asarray(sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(), identity_threshold=0.875))
    print(f"pooled transferable: {len(y)} arms, {int(y.sum())} binders, "
          f"{len(fcols)} features", flush=True)

    rows = []
    for seed in range(a.n_seeds):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        prob = cross_val_predict(make_pipeline(fgc, fcols), X, y, cv=cv,
                                 groups=groups, method="predict_proba")[:, 1]
        rows.append(pd.DataFrame(dict(task="pooled_transferable", seed=seed,
                                      row=np.arange(len(y)), y=y, prob=prob)))
        print(f"[done] seed {seed}", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
