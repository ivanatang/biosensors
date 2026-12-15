#!/usr/bin/env python3
"""Computes role-based, ligand-agnostic gate-latch features from the explorer caches.

Test implementation. It does not touch
water_analysis/LCA_LCA3S_compare/bridge_atom_analysis.py or its outputs.

Every feature is phrased as a route between the protein and whichever ligand
atoms can do the chemistry, taken from build_role_map.py, rather than as a
named atom. Nothing here mentions O1B, a sulfate or a 3-hydroxyl, so a new bile
acid needs only its SDF, not a code change.

Routes scored per frame, for the gate (Pro88 backbone O) and the latch
(Arg116 and residue 117 backbone N, and the Arg116 side chain separately):

    direct      ligand polar atom H-bonded straight to the protein atom
    water       ligand polar atom and the protein atom H-bonded to one water
    engaged     either route, so "the ligand reaches this partner at all"
    full        one water H-bonded to the ligand, the gate and the latch
    persist     mean time a water route holds once it forms, for the gate side,
                the latch side, and a single water spanning both

Each route is also split by whether the ligand group taking it can donate a
hydrogen. That is the mechanism behind the LCA / LCA-3-S difference: an
acceptor-only group leaves a bound water with no hydrogen for the latch.

Routes are scored for whichever polar group actually occupies the gate-latch
site, with no restriction to the head group. A ligand can sit flipped, tail
carboxylate toward the gate and latch, and that is a predicted binding
orientation rather than a bad pose, so the carboxylate forms the bridge on the
same terms as a 3-hydroxyl or a sulfate. No distance test is needed to require
the group be "at the top" of the pocket: a water H-bonded to the ligand and to
both the gate and the latch already forces that geometry. The "_nuc" and
"_tail" copies record which end did it, and orient_tail says which end faces
the site, so orientation stays visible instead of being assumed.

H-bonds use 3.5 A and 30 degrees either direction, matching
bridge_atom_analysis.py, so the outputs are directly comparable.

Usage:
    python role_features.py --cache DIR --map role_map.json --out DIR --nproc 8
"""
import argparse
import glob
import json
import os
import sys
import warnings
from multiprocessing import Pool

import MDAnalysis as mda
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings("ignore")
CUT, ANGLE = 3.5, 30.0
DONORS = {"hydroxyl", "amide_N"}          # roles that can donate a hydrogen
ACCEPTORS = {"hydroxyl", "anionic", "ester", "amide_N"}

# Routes that need an explicit water. A protein-and-ligand-only trajectory (the
# archived PL_only_40_500ns.xtc, for one) carries no SOL, so these cannot be
# scored and are written as NaN rather than as a zero occupancy that would read
# as "measured, never happened". engaged_* and n_groups_latch are listed because
# they are the union of a direct and a water route, so they too are only partly
# observable without solvent.
WATER_ROUTE_PREFIXES = ("w_gate", "w_latch", "full", "wany_gate", "wany_latch",
                        "fullany", "engaged_gate", "engaged_latch", "n_groups_latch")


def hbond(x: np.ndarray, d: int, a: int, hs: list) -> bool:
    """Tests a donor-H...acceptor H-bond in one frame.

    Args:
        x: Positions of all atoms.
        d: Donor heavy-atom index.
        a: Acceptor heavy-atom index.
        hs: Indices of the hydrogens on the donor.

    Returns:
        True if any hydrogen gives a distance under 3.5 A and an angle under 30 degrees.
    """
    v = x[a] - x[d]
    r = float(np.linalg.norm(v))
    if r > CUT or not hs:
        return False
    u = x[hs] - x[d]
    c = (u @ v) / (np.linalg.norm(u, axis=1) * r)
    return bool((np.degrees(np.arccos(np.clip(c, -1, 1))) <= ANGLE).any())


def resolve_roles(heavy, lig: str, rmap: dict, key: str = "") -> dict:
    """Maps each ligand heavy-atom ordinal in a topology to its chemistry role.

    The stored by_ordinal table only applies to topologies written with the atom
    ordering the role map was built from. Boltz writes the same molecule in
    different orders in different batches: the 95-sequence LCA cohort lists its
    three oxygens first, the 280-arm BA cohort does not, though both are LCA.
    When the element sequence disagrees the ordinals are recovered from the
    molecular graph instead (bonds inferred from one frame, then VF2 isomorphism
    against the reference graph), which needs no per-batch table and is what lets
    a ligand the role map has never been indexed against work unchanged.

    Args:
        heavy: AtomGroup of the ligand's heavy atoms, in topology order.
        lig: Ligand key in the role map, e.g. "LCAM".
        rmap: Parsed role map.
        key: Arm name, used only in error messages.

    Returns:
        Dict keyed by str(ordinal) giving that atom's role record.

    Raises:
        AssertionError: If the topology holds a different number of ligand heavy
            atoms than the role map does.
    """
    entry = rmap["ligands"][lig]
    stored = entry["by_ordinal"]
    assert len(stored) == len(heavy), \
        f"{key}: role map has {len(stored)} atoms, trajectory has {len(heavy)}"
    els = [a.name[0] for a in heavy]
    if all(stored[str(o)]["element"] == e for o, e in enumerate(els)):
        return stored
    from ligand_roles import _ordinal_to_sdf, bonds_from_geometry
    # MDAnalysis reports Angstroms; bonds_from_geometry works in nanometers.
    bonds = bonds_from_geometry(heavy.positions / 10.0, elements=els)
    mapping = _ordinal_to_sdf(els, bonds, lig, rmap)
    by_sdf = entry["by_sdf_index"]
    return {str(o): by_sdf[str(mapping[o])] for o in range(len(els))}


# Routes whose persistence is recorded, as suffix -> per-frame column. The gate
# and the latch are tracked separately and together, because the mechanism is
# two-sided: fullany is a single water H-bonded to the ligand, the gate and the
# latch at once, so it is the bridge the gate-latch model is actually about,
# while wany_gate and wany_latch say whether only one side is being held. An arm
# can hold each side well and still never span them, and only "both" sees that.
#
# The "any" variants are used rather than w_gate / w_latch / full, which count
# only Pro88 O and the backbone N of 116 and 117. The Glu114 carbonyl carries a
# large share of LCA bridges, so the canonical atoms undercount the route.
#
# Saturation is what makes a run length meaningless: one censored run spanning
# the window carries no information, which rules out d_latch (19.3 percent of
# arms above 0.98 occupancy) and engaged_latch (25.0 percent). Rarity does not,
# though it was an earlier reason given here for scoring only the latch. A route
# that seldom forms has a short or zero persistence, and that is a real
# measurement rather than a missing one: fullany sits below 0.02 occupancy on
# 52.5 percent of arms, which says the spanning bridge rarely forms in this
# cohort, and recording it is the point.
PERSIST_ROUTES = {"gate": "wany_gate", "latch": "wany_latch", "both": "fullany"}


def run_persistence(flags: np.ndarray, dt_ns: float) -> tuple:
    """Averages how long a route holds once it forms.

    Occupancy throws stability away: a route present in 40 percent of frames
    looks identical whether it flickers on and off frame by frame or holds once
    for 180 ns. This recovers that distinction, which was the one part of the
    retired mean_run_duration_ns column that the per-residue water occupancies
    could not reconstruct (they recovered the other four at R-squared 0.92+).

    Runs touching either end of the window are right-censored: the route was
    already holding when sampling began, or had not released when it ended, so
    the observed stretch understates the real one. They are dropped whenever an
    interior run remains. When every run touches an edge the observed stretches
    are averaged as they stand, and the returned count makes that visible.

    Args:
        flags: Per-frame presence of the route. All-NaN means the route was
            never scored (a trajectory carrying no solvent), as opposed to
            scored and never formed.
        dt_ns: Spacing between consecutive frames, in nanoseconds.

    Returns:
        Tuple of mean run duration in nanoseconds and the number of runs it was
        averaged over. A route that never formed gives (0.0, 0); a route that
        was never scored gives (nan, 0).
    """
    f = np.asarray(flags, dtype=float)
    if f.size == 0 or np.all(np.isnan(f)):
        return float("nan"), 0
    on = np.nan_to_num(f, nan=0.0) > 0.5
    if not on.any():
        return 0.0, 0

    # Run boundaries from the transitions of the padded signal.
    edges = np.diff(np.concatenate(([0], on.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    lengths = (ends - starts) * dt_ns

    interior = (starts > 0) & (ends < on.size)
    if interior.any():
        lengths = lengths[interior]
    return float(lengths.mean()), int(lengths.size)


def persistence_row(table: pd.DataFrame) -> dict:
    """Builds the persistence summary for one arm's per-frame table.

    Args:
        table: Per-frame route table for a single arm, carrying t_ns and the
            columns named in PERSIST_ROUTES.

    Returns:
        Mapping with persist_<side> (mean run duration in ns) and n_runs_<side>
        for every side in PERSIST_ROUTES. A side whose route column is absent
        from the table is reported as NaN rather than as a zero duration.
    """
    out = {}
    dt = (float(table["t_ns"].iloc[1] - table["t_ns"].iloc[0])
          if len(table) > 1 else float("nan"))
    for side, col in PERSIST_ROUTES.items():
        if col not in table.columns or len(table) < 2:
            out[f"persist_{side}"], out[f"n_runs_{side}"] = float("nan"), 0
            continue
        mean_ns, n_runs = run_persistence(table[col].to_numpy(), dt)
        out[f"persist_{side}"], out[f"n_runs_{side}"] = mean_ns, n_runs
    return out


def arm(job: dict) -> pd.DataFrame:
    """Scores every frame of one arm.

    Args:
        job: Keys top (topology path), traj (trajectory path), key (arm name),
            lig (ligand key), rmap (parsed role map) and stride.

    Returns:
        Per-frame DataFrame of route occupancies. Water-mediated columns are NaN
        when the trajectory carries no solvent.
    """
    key, lig, rmap = job["key"], job["lig"], job["rmap"]
    stride = job.get("stride", 1)
    u = mda.Universe(job["top"], job["traj"])
    heavy = u.select_atoms("resname LIG and not name H*")
    roles = resolve_roles(heavy, lig, rmap, key)

    # Ligand polar atoms, with their hydrogens located once by distance in frame 0.
    u.trajectory[0]
    lig_h = u.select_atoms("resname LIG and name H*")
    pol = []
    for o, a in enumerate(heavy):
        r = roles[str(o)]
        if r["role"] not in ACCEPTORS:
            continue
        d = np.linalg.norm(lig_h.positions - a.position, axis=1)
        pol.append(dict(i=a.index, hs=list(lig_h[d < 1.25].indices), donor=r["role"] in DONORS,
                        group=r["group"], region=r["region"], position=r["position"]))

    p88 = u.select_atoms("protein and resid 88 and name O")[0].index
    r116 = u.select_atoms("protein and resid 116 and name N")[0].index
    latch_bb, latch_sc = [], []
    for resid in (116, 117):
        n = u.select_atoms(f"protein and resid {resid} and name N")[0]
        h = u.select_atoms(f"protein and resid {resid} and name H HN H1")
        latch_bb.append((n.index, list(h.indices)))
    for nm in ("NE", "NH1", "NH2"):
        g = u.select_atoms(f"protein and resid 116 and name {nm}")
        for a in g:
            hs = u.select_atoms(f"protein and resid 116 and name HE HH11 HH12 HH21 HH22")
            d = np.linalg.norm(hs.positions - a.position, axis=1)
            latch_sc.append((a.index, list(hs[d < 1.25].indices)))
    # Every polar atom of the gate and latch, not just the canonical pair. The Glu114
    # carbonyl carries a large share of LCA bridges, so restricting to Pro88 O and the
    # backbone N of 116/117 undercounts the route.
    gate_pol = [(a.index, []) for a in u.select_atoms("protein and resid 84-90 and (name N* or name O*)")]
    latch_pol = [(a.index, []) for a in u.select_atoms("protein and resid 114-118 and (name N* or name O*)")]
    for grp in (gate_pol, latch_pol):
        for n, (i, _) in enumerate(grp):
            hs = u.select_atoms(f"protein and (name H*) and around 1.25 index {i}")
            grp[n] = (i, list(hs.indices))
    wo = u.select_atoms("resname SOL and name OW")

    rows = []
    for ts in u.trajectory[::stride]:
        x = ts.positions
        rec = dict(frame=ts.frame, t_ns=ts.time / 1000)
        # which ligand groups reach the gate / latch, and by which route
        hit = {k: set() for k in ("d_gate", "d_latch", "d_sc", "w_gate", "w_latch", "full",
                                  "wany_gate", "wany_latch", "fullany")}
        for q in pol:
            i, hs = q["i"], q["hs"]
            if hbond(x, i, p88, hs) or hbond(x, p88, i, []):
                hit["d_gate"].add(q["group"])
            for n, nh in latch_bb:
                if hbond(x, n, i, nh) or hbond(x, i, n, hs):
                    hit["d_latch"].add(q["group"])
            for n, nh in latch_sc:
                if hbond(x, n, i, nh) or hbond(x, i, n, hs):
                    hit["d_sc"].add(q["group"])
        # water-mediated routes: one water H-bonded to a ligand polar atom and to the partner
        for w in wo:
            o, whs = w.index, [w.index + 1, w.index + 2]
            to_gate = hbond(x, o, p88, whs)
            to_latch = any(hbond(x, n, o, nh) or hbond(x, o, n, whs) for n, nh in latch_bb)
            any_gate = to_gate or any(hbond(x, o, i, whs) or hbond(x, i, o, hh) for i, hh in gate_pol)
            any_latch = to_latch or any(hbond(x, o, i, whs) or hbond(x, i, o, hh) for i, hh in latch_pol)
            if not (any_gate or any_latch):
                continue
            for q in pol:
                if hbond(x, o, q["i"], whs) or (q["donor"] and hbond(x, q["i"], o, q["hs"])):
                    if to_gate:
                        hit["w_gate"].add(q["group"])
                    if to_latch:
                        hit["w_latch"].add(q["group"])
                    if to_gate and to_latch:
                        hit["full"].add(q["group"])
                    if any_gate:
                        hit["wany_gate"].add(q["group"])
                    if any_latch:
                        hit["wany_latch"].add(q["group"])
                    if any_gate and any_latch:
                        hit["fullany"].add(q["group"])
        don = {q["group"]: q["donor"] for q in pol}
        nuc = {q["group"]: q["region"] == "nucleus" for q in pol}
        for k, v in hit.items():
            rec[k] = int(bool(v))
            rec[k + "_nuc"] = int(any(nuc[g] for g in v))
            rec[k + "_tail"] = int(any(not nuc[g] for g in v))
            rec[k + "_donor"] = int(any(don[g] for g in v))
        # Which end of the ligand faces the gate-latch site. The midpoint of Pro88 O and
        # Arg116 N is the site centre used throughout this project, so the nearer region
        # names the pose: orient_tail is the flipped orientation.
        mid = (x[p88] + x[r116]) / 2
        for nm, reg in (("nuc", "nucleus"), ("tail", "tail")):
            d = [float(np.linalg.norm(x[q["i"]] - mid)) for q in pol if (q["region"] == "nucleus") == (reg == "nucleus")]
            rec["d_site_" + nm] = min(d) if d else np.nan
        rec["orient_tail"] = int(rec["d_site_tail"] < rec["d_site_nuc"]) \
            if np.isfinite([rec["d_site_tail"], rec["d_site_nuc"]]).all() else 0
        rec["engaged_latch"] = int(bool(hit["d_latch"] | hit["w_latch"]))
        rec["engaged_gate"] = int(bool(hit["d_gate"] | hit["w_gate"]))
        rec["n_groups_latch"] = len(hit["d_latch"] | hit["w_latch"])
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(wo) == 0:
        print(f"{key}: no SOL in the trajectory, water-mediated columns written as NaN",
              flush=True)
        for c in out.columns:
            if c.startswith(WATER_ROUTE_PREFIXES):
                out[c] = np.nan
    out.insert(0, "key", key)
    return out


def main():
    """Scores every arm given and writes one table per arm plus a summary."""
    p = argparse.ArgumentParser()
    p.add_argument("--cache", help="Explorer cache directory of {key}.pdb / {key}.xtc pairs.")
    p.add_argument("--arms", help="TSV of key, ligand key, topology path, trajectory path, for "
                                  "arms with no explorer cache (archived runs, say). Exactly "
                                  "one of --cache or --arms.")
    p.add_argument("--map", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=1,
                   help="Keep every STRIDE-th frame. The explorer caches are already strided to "
                        "1227 frames over 40-500 ns, so they need the default of 1; a raw 37.5 ps "
                        "trajectory over the same window needs 10 to match that sampling.")
    p.add_argument("--nproc", type=int, default=4)
    a = p.parse_args()
    if bool(a.cache) == bool(a.arms):
        p.error("give exactly one of --cache or --arms")
    rmap = json.load(open(a.map))
    jobs = []
    if a.cache:
        for k in sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{a.cache}/*.xtc")):
            jobs.append(dict(top=f"{a.cache}/{k}.pdb", traj=f"{a.cache}/{k}.xtc", key=k,
                             lig="LCA3S" if k.startswith("lca3s") else "LCAM",
                             rmap=rmap, stride=a.stride))
    else:
        for line in open(a.arms):
            if not line.strip() or line.startswith("#"):
                continue
            k, lig, top, traj = line.rstrip("\n").split("\t")[:4]
            jobs.append(dict(top=top, traj=traj, key=k, lig=lig, rmap=rmap, stride=a.stride))
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.nproc) as pool:
        tabs = list(pool.imap_unordered(arm, jobs))
    summ = []
    for t in tabs:
        t.to_csv(f"{a.out}/{t.key.iloc[0]}_role.csv.gz", index=False)
        summ.append(dict(key=t.key.iloc[0],
                         **t.drop(columns=["key", "frame", "t_ns"]).mean().to_dict(),
                         **persistence_row(t)))
    pd.DataFrame(summ).sort_values("key").to_csv(f"{a.out}/role_features_per_arm.csv", index=False)
    print(len(tabs), "arms ->", a.out)


if __name__ == "__main__":
    main()
