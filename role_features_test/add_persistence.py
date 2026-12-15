#!/usr/bin/env python3
"""Adds the persistence columns to an existing per-arm role-feature table.

role_features.py now emits persist_latch and n_runs_latch alongside the route
occupancies, but the 280-arm cohort was scored before that, and rescoring would
mean re-reading 280 trajectories to recover a statistic that the stored per-frame
tables already contain. This reads those tables instead and merges the result
into the per-arm summary.

It calls role_features.persistence_row rather than reimplementing the run-length
logic, so a table built this way and one built by a fresh scoring run cannot
disagree.

Usage:
    add_persistence.py --frames DIR [--frames DIR ...] \
        --per_arm role_features_per_arm_280.csv --out updated.csv
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from role_features import PERSIST_ROUTES, persistence_row


def main():
    """Merges persistence columns into a per-arm table and reports coverage."""
    p = argparse.ArgumentParser()
    p.add_argument("--frames", action="append", required=True,
                   help="Directory of {key}_role.csv.gz per-frame tables; repeatable.")
    p.add_argument("--per_arm", required=True,
                   help="Existing per-arm role feature CSV, keyed by 'key'.")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    per_arm = pd.read_csv(a.per_arm)
    want = set(per_arm["key"])

    # Later directories win, so a rescored arm overrides an older copy.
    found = {}
    for d in a.frames:
        for f in sorted(glob.glob(os.path.join(d, "*_role.csv.gz"))):
            key = os.path.basename(f)[: -len("_role.csv.gz")]
            if key in want:
                found[key] = f
    print(f"{len(per_arm)} arms in {a.per_arm}; per-frame tables for {len(found)}")

    missing = sorted(want - set(found))
    if missing:
        print(f"  WARNING: no per-frame table for {len(missing)} arm(s): "
              f"{missing[:6]}{' ...' if len(missing) > 6 else ''}")

    rows = []
    for key, f in sorted(found.items()):
        t = pd.read_csv(f)
        absent = [c for c in PERSIST_ROUTES.values() if c not in t.columns]
        if absent:
            print(f"  WARNING: {key} is missing route column(s) {absent}; "
                  f"those sides stay NaN")
        rows.append({"key": key, **persistence_row(t)})

    add = pd.DataFrame(rows)
    # A gap here means the arm was never scored, so it stays NaN rather than
    # becoming a zero that would read as a route that formed and never held.
    stale = [f"{p}_{s}" for s in PERSIST_ROUTES for p in ("persist", "n_runs")]
    merged = per_arm.drop(columns=[c for c in stale if c in per_arm.columns]) \
                    .merge(add, on="key", how="left")

    print()
    for side in PERSIST_ROUTES:
        col = f"persist_{side}"
        n_gap = int(merged[col].isna().sum())
        n_zero = int((merged[col] == 0).sum())
        print(f"{col}: {len(merged) - n_gap}/{len(merged)} scored, {n_gap} NaN, "
              f"{n_zero} never formed the route")
        ok = merged[col] > 0
        if ok.any():
            q = merged.loc[ok, col].quantile([0.05, 0.5, 0.95])
            print(f"  duration ns: 5th {q.iloc[0]:.2f}  median {q.iloc[1]:.2f}  "
                  f"95th {q.iloc[2]:.2f}   median runs "
                  f"{merged.loc[ok, f'n_runs_{side}'].median():.0f}")

    merged.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}  ({merged.shape[0]} x {merged.shape[1]})")


if __name__ == "__main__":
    main()
