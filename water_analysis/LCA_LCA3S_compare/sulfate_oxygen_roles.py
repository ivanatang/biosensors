"""Which LCA-3-S sulfate oxygen does what: latch H-bond, or water bridge to the gate?

Runs on the per-arm caches of interactive/LCA_LCA3S_compare/build_explorer_cache.py (40-500 ns,
0.375 ns spacing). H-bonds use 3.5 A and 30 degrees (H-D-A), the criterion of
bridge_atom_analysis.py. Coordinates in the cache are already imaged, so no
minimum-image correction is applied.

The three terminal oxygens are tracked as OS1/OS2/OS3 from the topology. They
are chemically equivalent and can swap places by rotation about the C-O-S
bonds, so a fixed name says nothing on its own: the roles are asked per frame
(is the oxygen bonded to the latch the SAME one that holds the water?).

Outputs: {out}/sulfate_roles_per_arm.csv (one row per arm).

Usage:
    python sulfate_oxygen_roles.py --cache DIR --out DIR --nproc 16
"""
import argparse
import glob
import os
import warnings
from multiprocessing import Pool

import MDAnalysis as mda
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
CUT, ANGLE = 3.5, 30.0


def hb(d: np.ndarray, hs: np.ndarray, a: np.ndarray) -> bool:
    """Tests a donor-H...acceptor H-bond.

    Args:
        d: Donor position.
        hs: Positions of the hydrogens on the donor, shape (n, 3).
        a: Acceptor position.
    """
    v = a - d
    r = np.linalg.norm(v)
    if r > CUT:
        return False
    u = hs - d
    c = (u @ v) / (np.linalg.norm(u, axis=1) * r)
    return bool((np.degrees(np.arccos(np.clip(c, -1, 1))) <= ANGLE).any())


def arm(job: tuple) -> dict:
    """Counts the sulfate oxygen roles in one arm.

    Args:
        job: (cache directory, arm key).
    """
    cache, key = job
    u = mda.Universe(f"{cache}/{key}.pdb", f"{cache}/{key}.xtc", in_memory=False)
    s = u.select_atoms
    os_ = [s(f"resname LIG and name OS{i}")[0].index for i in (1, 2, 3)]
    ester = s("resname LIG and name O1B")[0].index
    s1 = s("resname LIG and name S1")[0].index
    p88 = s("protein and resid 88 and name O")[0].index
    n = {r: s(f"protein and resid {r} and name N")[0].index for r in (116, 117)}
    nh = {}
    for r, i in n.items():
        h = s(f"protein and resid {r} and name H HN H1")
        nh[r] = [h[0].index]
    ow = s("resname SOL and name OW").indices
    hw = {o: [o + 1, o + 2] for o in ow}
    F = u.trajectory.n_frames
    c = dict(n=F, r116=0, v117=0, either=0, both_N_same_O=0, both_N_diff_O=0, both_N=0, ester116or117=0,
             wat_p88=0, wat_p88_ester=0, wat_any=0, wat_p88_and_latch=0, gate_O_is_latch_O=0, gate_O_is_other_O=0,
             gate_O_both=0, wat_p88_and_116=0, p88O_is_116O=0, p88O_not_116O=0, water_also_latch=0, n_wat_p88=0,
             split3=0)
    per = {("116", k): 0 for k in range(3)} | {("117", k): 0 for k in range(3)} | {("w", k): 0 for k in range(3)}
    so = []
    for ts in u.trajectory:
        x = ts.positions
        if ts.frame % 50 == 0:
            so.append([np.linalg.norm(x[o] - x[s1]) for o in os_])
        a116 = {k for k, o in enumerate(os_) if hb(x[n[116]], x[nh[116]], x[o])}
        a117 = {k for k, o in enumerate(os_) if hb(x[n[117]], x[nh[117]], x[o])}
        c["ester116or117"] += any(hb(x[n[r]], x[nh[r]], x[ester]) for r in n)
        latch = a116 | a117
        c["r116"] += bool(a116)
        c["v117"] += bool(a117)
        c["either"] += bool(latch)
        if a116 and a117:
            c["both_N"] += 1
            c["both_N_same_O"] += bool(a116 & a117)
            c["both_N_diff_O"] += not (a116 & a117)
        for k in a116:
            per["116", k] += 1
        for k in a117:
            per["117", k] += 1
        near = [o for o in ow if np.linalg.norm(x[o] - x[p88]) < CUT or min(np.linalg.norm(x[o] - x[q]) for q in os_) < CUT]
        wat, wo_latch, any_w = set(), False, False
        for o in near:
            hp = x[hw[o]]
            lig = {k for k, q in enumerate(os_) if hb(x[o], hp, x[q])}
            any_w |= bool(lig)
            if hb(x[o], hp, x[p88]):
                if lig:
                    wat |= lig
                    c["n_wat_p88"] += 1
                    wo_latch |= any(hb(x[n[r]], x[nh[r]], x[o]) for r in n)
                if hb(x[o], hp, x[ester]):
                    c["wat_p88_ester"] += 1
        c["wat_any"] += any_w
        if wat:
            c["wat_p88"] += 1
            c["water_also_latch"] += wo_latch
            for k in wat:
                per["w", k] += 1
            if latch:
                c["wat_p88_and_latch"] += 1
                same, other = bool(wat & latch), bool(wat - latch)
                c["gate_O_both"] += same and other
                c["gate_O_is_latch_O"] += same and not other
                c["gate_O_is_other_O"] += other and not same
            if a116:
                c["wat_p88_and_116"] += 1
                c["p88O_is_116O"] += bool(wat & a116)
                c["p88O_not_116O"] += not (wat & a116)
            if a116 and a117 and not (a116 & a117) and (wat - latch):
                c["split3"] += 1    # three different oxygens, three partners
    for (w, k), v in per.items():
        c[f"occ_{w}_OS{k + 1}"] = v
    c["SO_len"] = " ".join(f"{v:.3f}" for v in np.mean(so, 0))
    return dict(key=key, **c)


def main():
    """Runs all LCA-3-S arms and writes the table."""
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nproc", type=int, default=16)
    a = p.parse_args()
    keys = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{a.cache}/lca3s_*.xtc"))
    with Pool(a.nproc) as pool:
        rows = list(pool.imap_unordered(arm, [(a.cache, k) for k in keys]))
    pd.DataFrame(rows).sort_values("key").to_csv(f"{a.out}/sulfate_roles_per_arm.csv", index=False)
    print(len(rows), "arms")


if __name__ == "__main__":
    main()
