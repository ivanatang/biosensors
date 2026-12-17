#!/usr/bin/env python3
"""Rebuilds the residue-163 panel table that ba_aa163_figure.py plots.

The table existed as a committed CSV with no committed producer, so when three
arms were excluded on 2026-12-17 there was no way to refresh it except by hand.
This script is that producer. It reproduces the original numbers exactly when
run against the unfiltered table, which is how the recipe below was confirmed
to match whatever first wrote the CSV.

Cohort is upright LCA arms only, matching the figure's claim that the panels
differ only in the residue at 163. Orientation comes from the role features'
orient_tail, not from a hardcoded list.

The exemplar per identity is the arm nearest that identity group's median RMSF
at 163, chosen without reference to the binding label so the renders cannot be
cherry-picked. Excluding arms can in principle move an exemplar and so require
a re-render; it did not here, and the script prints the picks so a change is
visible rather than silent.

Usage:
    python pymol_renders/ba_aa163_panel_table.py
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ba_exclusions import read_ba_table  # noqa: E402

ORDER = ["G", "I", "L", "Y", "F"]
RMSF_COL = "G163 RMSF (A)"


def build(ba_table: str, role_csv: str, keep_excluded: bool) -> pd.DataFrame:
    """Computes per-identity statistics at position 163 over upright LCA arms.

    Args:
        ba_table: Feature table path.
        role_csv: Per-arm role features, for orient_tail.
        keep_excluded: Read the table raw, bypassing ba_excluded_arms.csv.
            Only for reproducing a pre-exclusion number.

    Returns:
        DataFrame indexed by one-letter residue code with the exemplar arm,
        its label and RMSF, and the group's size, mean RMSF and binder rate.
    """
    df = (pd.read_csv(ba_table) if keep_excluded
          else read_ba_table(ba_table, verbose=True))
    role = pd.read_csv(role_csv)[["key", "orient_tail"]]
    df = df.copy()
    df["arm"] = df["name"].str.replace(r"_(binder|nb)$", "", regex=True)
    m = df.merge(role, left_on="arm", right_on="key", how="left")
    if m["orient_tail"].isna().any():
        raise SystemExit("orient_tail missing for "
                         f"{int(m['orient_tail'].isna().sum())} arm(s); the "
                         "role table does not cover this cohort")

    up = m[(m["Ligand"] == "LCAM") & (m["orient_tail"] <= 0.5)].copy()
    up["aa"] = up["Sequence"].astype(str).str.strip().str[162]
    print(f"upright LCA arms: {len(up)}")

    rows = []
    for aa, g in up.groupby("aa"):
        if aa not in ORDER:
            continue
        med = g[RMSF_COL].median()
        pick = g.loc[(g[RMSF_COL] - med).abs().idxmin()]
        rows.append(dict(aa=aa, arm=pick["arm"], label=int(pick["Label_corr"]),
                         rmsf=round(float(pick[RMSF_COL]), 3),
                         n_arms=len(g), group_rmsf=g[RMSF_COL].mean(),
                         group_binder_rate=g["Label_corr"].mean()))
    return pd.DataFrame(rows).set_index("aa").loc[ORDER]


def main():
    """Writes the panel table and reports what changed against the old one."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--role_csv",
                   default="role_features_test/role_features_per_arm_280.csv")
    p.add_argument("--out", default="analysis/ML/ba_aa163_panel.csv")
    p.add_argument("--keep_excluded", action="store_true",
                   help="bypass ba_excluded_arms.csv, to reproduce an old table")
    args = p.parse_args()

    new = build(args.ba_table, args.role_csv, args.keep_excluded)
    if os.path.exists(args.out):
        old = pd.read_csv(args.out).set_index("aa")
        moved = [a for a in ORDER
                 if a in old.index and old.loc[a, "arm"] != new.loc[a, "arm"]]
        print("exemplar changes: "
              + (", ".join(f"{a}: {old.loc[a, 'arm']} -> {new.loc[a, 'arm']}"
                           for a in moved) if moved
                 else "none, so the rendered panels stay valid"))
    # The d163 column the figure also reads lives in ba_aa163_distances.csv and
    # is measured per exemplar from its rendered frame, so it only needs
    # rebuilding when an exemplar moves.
    new = new.reset_index()
    new["d163"] = pd.read_csv("analysis/ML/ba_aa163_distances.csv"
                              ).set_index("aa").loc[ORDER, "min_dist_res"].values
    new = new[["aa", "arm", "label", "rmsf", "d163", "n_arms", "group_rmsf",
               "group_binder_rate"]]
    new.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    print(new.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
