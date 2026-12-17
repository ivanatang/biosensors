#!/usr/bin/env python3
"""Writes one representative frame per arm for the binding-mechanism figure.

Rendering a hand-picked frame would let the figure show whatever the author
wanted, so the frame is chosen by rule: of the frames where the ligand's
closest polar group sits within 4 A of the gate-latch site, the one whose
(nucleus distance, tail distance) pair is nearest that arm's own median pair.
That makes the rendered pose typical of the trajectory rather than its best
moment, and the chosen frame's numbers are printed so the claim is checkable.

Distances use the same site definition as role_features.py: the midpoint of the
Pro88 backbone O and the Arg116 backbone N, which is the gate-latch site used
throughout this project.

Usage:
    python pymol_renders/ba_mechanism_frames.py --cache_dir DIR --out_dir DIR \
        --arms lca3s_1047 lcam_1047 lcam_rs0015 lca3s_0739
"""
import argparse
import json
import os
import sys

import MDAnalysis as mda
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "role_features_test"))
from ba_exclusions import assert_not_excluded  # noqa: E402
from role_features import resolve_roles  # noqa: E402

SITE_CUT = 4.0


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", action="append", required=True,
                   help="Explorer cache directory. Repeat to search several.")
    p.add_argument("--map", default="role_features_test/role_map.json")
    p.add_argument("--out_dir", default="pymol_renders/mechanism_frames")
    p.add_argument("--arms", nargs="+", required=True)
    return p.parse_args()


def find_cache(arm: str, dirs) -> str:
    """Locates the directory holding an arm's cached pdb and xtc.

    Args:
        arm: Arm key, e.g. "lcam_rs0015".
        dirs: Directories to search, in order.

    Returns:
        The first directory holding both files.

    Raises:
        SystemExit: If no directory holds them.
    """
    for d in dirs:
        if os.path.exists(f"{d}/{arm}.pdb") and os.path.exists(f"{d}/{arm}.xtc"):
            return d
    raise SystemExit(f"no cache for {arm} in {dirs}")


def representative_frame(arm: str, cache: str, rmap: dict):
    """Finds the frame that best typifies an arm's binding pose.

    Args:
        arm: Arm key.
        cache: Directory holding {arm}.pdb and {arm}.xtc.
        rmap: Parsed role map.

    Returns:
        tuple: (Universe positioned at the chosen frame, frame index, dict of
        that frame's nucleus distance, tail distance and which region is nearer).
    """
    lig = "LCA3S" if arm.startswith("lca3s") else "LCAM"
    u = mda.Universe(f"{cache}/{arm}.pdb", f"{cache}/{arm}.xtc")
    heavy = u.select_atoms("resname LIG and not name H*")
    roles = resolve_roles(heavy, lig, rmap, arm)
    nuc = [a.index for o, a in enumerate(heavy)
           if roles[str(o)]["role"] != "carbon" and roles[str(o)]["region"] == "nucleus"]
    tail = [a.index for o, a in enumerate(heavy)
            if roles[str(o)]["role"] != "carbon" and roles[str(o)]["region"] != "nucleus"]
    p88 = u.select_atoms("protein and resid 88 and name O")[0].index
    r116 = u.select_atoms("protein and resid 116 and name N")[0].index

    dn, dt = [], []
    for ts in u.trajectory:
        mid = (ts.positions[p88] + ts.positions[r116]) / 2
        dn.append(np.linalg.norm(ts.positions[nuc] - mid, axis=1).min())
        dt.append(np.linalg.norm(ts.positions[tail] - mid, axis=1).min())
    dn, dt = np.array(dn), np.array(dt)

    engaged = (np.minimum(dn, dt) <= SITE_CUT)
    pool = np.flatnonzero(engaged) if engaged.any() else np.arange(len(dn))
    mn, mt = np.median(dn[pool]), np.median(dt[pool])
    # Scale each axis by its own spread so the wider-ranging distance does not
    # decide the pick on its own.
    sn, st = max(dn[pool].std(), 1e-6), max(dt[pool].std(), 1e-6)
    cost = ((dn[pool] - mn) / sn) ** 2 + ((dt[pool] - mt) / st) ** 2
    frame = int(pool[int(np.argmin(cost))])
    u.trajectory[frame]
    return u, frame, dict(d_nuc=float(dn[frame]), d_tail=float(dt[frame]),
                          frac_engaged=float(engaged.mean()),
                          nuc_idx=nuc, tail_idx=tail,
                          nearer="tail" if dt[frame] < dn[frame] else "nucleus")


def main():
    """Writes a representative-frame PDB for every requested arm."""
    args = parse_args()
    # The frames this writes feed the mechanism figure's exemplar panels, so
    # an excluded arm is refused at the source rather than one step later.
    assert_not_excluded(args.arms, context="--arms")
    rmap = json.load(open(args.map))
    os.makedirs(args.out_dir, exist_ok=True)
    meta = {}
    for arm in args.arms:
        cache = find_cache(arm, args.cache_dir)
        u, frame, info = representative_frame(arm, cache, rmap)
        out = f"{args.out_dir}/{arm}_rep.pdb"
        # Protein and ligand only. The cached waters are 60 rotating slots, not
        # fixed molecules, so a single frame's water set is not meaningful here.
        #
        # The chemistry role travels in the B-factor column: 1 for a polar atom
        # of the steroid nucleus (the 3-hydroxyl, or the 3-sulfate's S and O),
        # 2 for a polar atom of the tail (the carboxylate). PyMOL can then select
        # them with "b > 0.5" without needing a per-ligand atom-name list, which
        # is the same reason the features are role-based in the first place.
        sel = u.select_atoms("protein or resname LIG")
        sel.universe.add_TopologyAttr("tempfactors")
        sel.atoms.tempfactors = 0.0
        u.atoms[info["nuc_idx"]].tempfactors = 1.0
        u.atoms[info["tail_idx"]].tempfactors = 2.0
        sel.write(out)
        print(f"{arm:14s} frame {frame:5d}  d_nuc {info['d_nuc']:5.2f}  "
              f"d_tail {info['d_tail']:5.2f}  nearer {info['nearer']:7s} "
              f"engaged {info['frac_engaged']:.0%}  -> {out}")
        meta[arm] = {k: v for k, v in info.items() if k.endswith("_idx") is False}
        meta[arm]["frame"] = frame
    with open(f"{args.out_dir}/frames.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {args.out_dir}/frames.json")


if __name__ == "__main__":
    main()
