#!/usr/bin/env python3
"""Joins the ligand-agnostic families onto the bile-acid feature table.

The new columns are added beside the old ones rather than replacing them, so a
single table builds either model and a comparison between them cannot be
confounded by the two reading different files. Which families a model uses is
decided by prepare_mode's generalizable flag, not by which columns exist.

Usage:
    python ba_build_generalizable_table.py --parts DIR --out TABLE
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_utils import POCKET_FRAME_COLS, POCKET_RESIDUES, POLAR_ANCHOR_COLS


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--parts", required=True,
                   help="Directory of part_*.csv from ba_generalizable_contacts.py.")
    p.add_argument("--out", default="ba_500ns_feat_table_280_generalizable.csv")
    return p.parse_args()


def main():
    """Merges the extraction parts into the base table.

    Raises:
        SystemExit: If a part is missing, an arm appears twice, an arm the model
            needs has no extraction, or a new column arrives empty. Each of
            those would otherwise surface as a silently imputed feature at fit
            time rather than as an error here.
    """
    a = parse_args()
    parts = sorted(glob.glob(os.path.join(a.parts, "part_*.csv")))
    if not parts:
        raise SystemExit(f"no part_*.csv under {a.parts}")
    ext = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    dup = ext["key"][ext["key"].duplicated()].tolist()
    if dup:
        raise SystemExit(f"{len(dup)} arm(s) extracted more than once: {dup[:5]}")

    base = pd.read_csv(a.base)
    new_cols = ([f"ped_{l}_{r}" for r in POCKET_RESIDUES for l in ("D", "W")]
                + list(POCKET_FRAME_COLS) + list(POLAR_ANCHOR_COLS))
    missing_cols = [c for c in new_cols if c not in ext.columns]
    if missing_cols:
        raise SystemExit(f"extraction is missing {len(missing_cols)} column(s): "
                         f"{missing_cols[:6]}")

    # The base table keeps all 280 rows by design; exclusions are applied by
    # read_ba_table downstream. Only the arms the extraction covers are required
    # to be present, and ba_exclusions decides the rest.
    from ba_exclusions import read_ba_table
    need = set(read_ba_table(a.base, verbose=False)["name"])
    absent = sorted(need - set(ext["key"]))
    if absent:
        raise SystemExit(f"{len(absent)} model arm(s) have no extraction: "
                         f"{absent[:5]}")

    keep = ["key", "n_frames", "has_solvent", "minimum_image", "n_endA",
            "n_endB", "n_polar_groups"] + new_cols
    out = base.merge(ext[keep], left_on="name", right_on="key", how="left")
    out = out.drop(columns=["key"])

    sub = out[out["name"].isin(need)]
    bad = {c: int(sub[c].isna().sum()) for c in new_cols if sub[c].isna().any()}
    if bad:
        raise SystemExit(f"NaN in new columns for model arms: {bad}")
    if not (sub["has_solvent"] == 1).all():
        n = int((sub["has_solvent"] != 1).sum())
        raise SystemExit(f"{n} model arm(s) were extracted without solvent, so "
                         f"their ped_W columns are not real occupancies")

    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows, {out.shape[1]} columns "
          f"({len(new_cols)} new)")
    print(f"  model arms {len(sub)}  frames/arm "
          f"{int(sub.n_frames.min())}-{int(sub.n_frames.max())}  "
          f"minimum-image {int(sub.minimum_image.sum())}/{len(sub)}")
    print(f"  end A size {sub.n_endA.min()}-{sub.n_endA.max()}, "
          f"end B {sub.n_endB.min()}-{sub.n_endB.max()}, "
          f"polar groups {sub.n_polar_groups.min()}-{sub.n_polar_groups.max()}")
    for fam, cols in (("pharm_end_delta", new_cols[:36]),
                      ("pocket_frame", POCKET_FRAME_COLS),
                      ("polar_anchor", POLAR_ANCHOR_COLS)):
        v = sub[cols].to_numpy(dtype=float)
        print(f"  {fam:16} {len(cols):2} cols  range {np.nanmin(v):8.3f} to "
              f"{np.nanmax(v):8.3f}  zero-variance cols "
              f"{int((sub[cols].std() == 0).sum())}")


if __name__ == "__main__":
    main()
