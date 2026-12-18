#!/usr/bin/env python3
"""Extracts the three ligand-agnostic feature families in one trajectory pass.

Replaces the three families that cannot be computed for a ligand outside the
bile-acid series, keeping the column count unchanged so the model's size does
not move:

    core_tail_delta (36)  ->  pharm_end_delta (36)
    role_bridge      (4)  ->  pocket_frame     (4)
    salt_bridge      (3)  ->  polar_anchor     (3)

What each replacement changes, and why:

pharm_end_delta keeps the question core_tail_delta asks, "which end of the
ligand does residue r see", and changes how the two ends are found. The old
split needed one fused ring system with one acyclic side chain; the new one is
the graph diameter, so it is defined for a molecule with two ring systems and
no side chain. Pharmacophore type cannot do this job, which is why the end
split is topological: LCA's 3-hydroxyl and carboxylate are at opposite ends and
both polar, and LCA-3-S has no H-bond donor at all.

pocket_frame keeps role_bridge's orientation signal and drops its dependence on
a cross-ligand scaffold. role_bridge located atoms by "position", an index into
the maximum common substructure of the ligands supplied, which falls from 26
atoms to 7 when a non-steroid joins. Here the frame is the protein's: the axis
runs from the project's existing site centre, the midpoint of Pro88 O and
Arg116 N, towards the pocket interior, and the ligand is described by where its
two ends and its centroid sit along it.

polar_anchor keeps salt_bridge's three summary statistics and drops its
requirement for exactly one deprotonated carboxylate, which makes
find_carboxylate raise on any neutral ligand. It scores every ligand polar atom
against every pocket polar atom, so a ligand with no ionisable group reports
real H-bond anchoring instead of failing.

Every family comes from the same pass because reading a 1.5 GB solvated
trajectory is the expensive step; the per-residue arithmetic is not.

Usage:
    python ba_generalizable_contacts.py --arms arms.tsv --out DIR
    python ba_generalizable_contacts.py --cache DIR --arms arms.tsv --out DIR
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ligand_pharmacophore import (PHARM_TYPES, POLAR_TYPES, end_split,
                                  pharmacophore_types)
from ml_utils import POCKET_RESIDUES

# Matches R_score_calc.py, so a D or W occupancy from this script is the same
# measurement as the dw_pocket family's and the two can sit in one table.
HEAVY_CUT = 4.0        # A, heavy-atom contact threshold
# Heavy-atom donor-acceptor separation for an H-bond. Looser than a geometric
# criterion with an angle term, but this script never sees ligand hydrogens for
# a ligand it has no role map for, and the project's salt-bridge occupancies use
# a distance criterion too, so the two aggregate comparably.
HBOND_CUT = 3.5        # A
SITE = (("88", "O"), ("116", "N"))   # the project's site centre, as a midpoint


def ligand_graph_match(elements, bonds, mol):
    """Maps trajectory heavy-atom ordinals onto SDF atom indices.

    ligand_roles._ordinal_to_sdf does this but sources the reference graph from
    the role map, which a new ligand has no entry in. This takes the reference
    straight from the SDF, so a ligand needs nothing stored anywhere.

    Args:
        elements: Heavy-atom element symbols in topology order.
        bonds: Iterable of (i, j) ordinal pairs between heavy atoms.
        mol: RDKit molecule for the same ligand, heavy atoms only.

    Returns:
        dict: Ordinal to SDF atom index.

    Raises:
        ValueError: If the two graphs are not isomorphic, meaning the topology
            does not hold this ligand.
    """
    import networkx as nx
    from networkx.algorithms.isomorphism import (GraphMatcher,
                                                 categorical_node_match)
    gt = nx.Graph()
    for o, el in enumerate(elements):
        gt.add_node(o, el=el)
    gt.add_edges_from(bonds)
    gs = nx.Graph()
    for a in mol.GetAtoms():
        gs.add_node(a.GetIdx(), el=a.GetSymbol())
    for b in mol.GetBonds():
        gs.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    gm = GraphMatcher(gt, gs, node_match=categorical_node_match("el", None))
    if not gm.is_isomorphic():
        raise ValueError(
            f"topology graph ({gt.number_of_nodes()} atoms, "
            f"{gt.number_of_edges()} bonds) is not isomorphic to the SDF "
            f"({gs.number_of_nodes()}, {gs.number_of_edges()})")
    return dict(gm.mapping)


def polar_groups(mol, types: dict, ord2sdf: dict) -> dict:
    """Pools equivalent polar atoms of one functional group under a shared id.

    Counting the three sulfate oxygens separately would make an occupancy depend
    on which of them a frame happened to be nearest, so terminal oxygens on a
    common heavy neighbour are pooled, as build_role_map.group_ids does.

    Args:
        mol: Ligand molecule.
        types: Output of pharmacophore_types.
        ord2sdf: Ordinal to SDF index map.

    Returns:
        Map from group id to the list of trajectory ordinals in it.
    """
    want = set(POLAR_TYPES)
    out = {}
    for o, s in ord2sdf.items():
        if not (types[s] & want):
            continue
        a = mol.GetAtomWithIdx(s)
        if a.GetSymbol() == "O" and a.GetDegree() == 1:
            gid = f"grp{a.GetNeighbors()[0].GetIdx()}"
        else:
            gid = f"at{s}"
        out.setdefault(gid, []).append(o)
    return out


def arm(job: dict) -> dict:
    """Computes all three families for one arm.

    Args:
        job: Keys top, traj, key, sdf, and optionally stride and resid_offset.

    Returns:
        Dict of feature name to value, plus bookkeeping columns.

    Raises:
        ValueError: If the topology holds no LIG residue, or its ligand graph
            does not match the SDF.
    """
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array, minimize_vectors
    from rdkit import Chem

    key = job["key"]
    stride = job.get("stride", 1)
    mol = Chem.MolFromMolFile(job["sdf"], removeHs=True)
    if mol is None:
        raise ValueError(f"{key}: cannot read {job['sdf']}")
    types = pharmacophore_types(mol)
    ends = end_split(mol, types)

    u = mda.Universe(job["top"], job["traj"])
    # The families being replaced were all computed over 40-500 ns, so this must
    # use the same window or the comparison would confound a feature change with
    # a window change. The explorer caches are already windowed and start at
    # 40 ns, so their frames all pass the test; a production trajectory starts
    # at 0 and needs it.
    lo, hi = job.get("start_ns", 40.0) * 1000, job.get("end_ns", 500.0) * 1000
    heavy = u.select_atoms("resname LIG and not name H*")
    if len(heavy) == 0:
        raise ValueError(f"{key}: no LIG heavy atoms in the topology")

    # Bonds from one frame's geometry, the same route ligand_roles uses, so the
    # match needs no bond records in the topology.
    from ligand_roles import bonds_from_geometry
    u.trajectory[0]
    els = [a.name[0] for a in heavy]
    bonds = bonds_from_geometry(heavy.positions / 10.0, elements=els)
    ord2sdf = ligand_graph_match(els, bonds, mol)

    # Ordinal index arrays per region. "A"/"B" are the topological ends; the
    # pharmacophore types are carried too so a later refinement can use them
    # without another trajectory pass.
    idx_A = np.array([o for o in ord2sdf if ends[ord2sdf[o]] == "A"], dtype=int)
    idx_B = np.array([o for o in ord2sdf if ends[ord2sdf[o]] == "B"], dtype=int)
    type_idx = {t: np.array([o for o in ord2sdf if t in types[ord2sdf[o]]], dtype=int)
                for t in PHARM_TYPES}
    groups = polar_groups(mol, types, ord2sdf)

    lig_ix = heavy.indices
    site_atoms = [u.select_atoms(f"protein and resid {r} and name {n}")[0].index
                  for r, n in SITE]
    pocket_ca = u.select_atoms(
        "protein and name CA and resid " + " ".join(str(r) for r in POCKET_RESIDUES))
    res_heavy = {r: u.select_atoms(f"protein and resid {r} and not name H*").indices
                 for r in POCKET_RESIDUES}
    # Pocket polar atoms, for the anchor family. Backbone and side chain both
    # count: the gate's Pro88 carbonyl is a backbone acceptor and carries a
    # large share of the bridges in this system.
    res_polar = {r: u.select_atoms(
        f"protein and resid {r} and (name N* or name O*)").indices
        for r in POCKET_RESIDUES}
    # Water oxygen naming differs between the two inputs this script accepts:
    # the production .gro names it "O" (hydrogens "H"), while an explorer cache
    # renames atoms and uses "OW". Selecting only OW silently matched nothing on
    # a production trajectory and wrote all 18 ped_W columns as NaN, which would
    # not have surfaced until the model was fit. Both names are accepted, and
    # the count is checked below rather than trusted.
    wat = u.select_atoms("resname SOL and (name OW or name O)")

    nres = len(POCKET_RESIDUES)
    accD = {tag: np.zeros(nres) for tag in ("A", "B")}
    accW = {tag: np.zeros(nres) for tag in ("A", "B")}
    anchor = {(g, r): 0 for g in groups for r in POCKET_RESIDUES}
    depth_A, depth_B, depth_c, span = [], [], [], []
    nframes, used_box = 0, False

    for ts in u.trajectory[::stride]:
        if not (lo <= ts.time <= hi):
            continue
        x = ts.positions
        lp = x[lig_ix]
        # A production trajectory carries its box and needs minimum-image
        # distances. An explorer cache does not: build_explorer_cache already
        # moved every molecule to the image nearest the pocket and superposed
        # the frame, so its stored distances are already minimum image and it
        # writes no box at all. Passing box=None there is correct, not a
        # fallback, and distance_array would raise "Box is None" if the box were
        # forwarded blindly.
        box_frame = ts.dimensions
        if box_frame is not None and not np.all(box_frame[:3] > 0):
            box_frame = None
        nframes += 1
        used_box = box_frame is not None

        # ---- pocket frame: axis from the site centre into the pocket interior
        centre = (x[site_atoms[0]] + x[site_atoms[1]]) / 2
        axis = pocket_ca.positions.mean(axis=0) - centre
        n = np.linalg.norm(axis)
        axis = axis / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        # Minimum-image displacement of each ligand atom from the site centre,
        # for the same reason the contact distances need the box: the ligand can
        # be stored in a different periodic image from the site atoms, which
        # would put its depth tens of angstroms out.
        disp = (minimize_vectors(lp - centre, box=box_frame) if box_frame is not None
                else lp - centre)
        proj = disp @ axis
        depth_A.append(float(proj[idx_A].max()) if len(idx_A) else np.nan)
        depth_B.append(float(proj[idx_B].max()) if len(idx_B) else np.nan)
        depth_c.append(float(proj.mean()))
        span.append(float(proj.max() - proj.min()))

        # ---- per-residue D and W occupancy, per end
        # distance_array with the box gives minimum-image separations. Plain
        # Euclidean distances are wrong here: GROMACS wraps coordinates into the
        # box, so a water genuinely beside the pocket can be stored in a far
        # periodic image and would be missed. This is the same correction the
        # bridge analysis makes with periodic=True.
        box = box_frame
        wp = x[wat.indices] if len(wat) else np.empty((0, 3), dtype=np.float32)
        if len(wp):
            dWL = distance_array(wp, lp, box=box)
        for k, r in enumerate(POCKET_RESIDUES):
            rp = x[res_heavy[r]]
            dRL = distance_array(rp, lp, box=box)
            for tag, ix in (("A", idx_A), ("B", idx_B)):
                if not len(ix):
                    continue
                if dRL[:, ix].min() < HEAVY_CUT:
                    accD[tag][k] += 1
                if len(wp):
                    near = wp[dWL[:, ix].min(axis=1) < HEAVY_CUT]
                    if len(near) and distance_array(rp, near, box=box).min() < HEAVY_CUT:
                        accW[tag][k] += 1
            # ---- polar anchors at this residue
            pol_ix = res_polar[r]
            if len(pol_ix):
                dRP = distance_array(x[pol_ix], lp, box=box)
                for g, orbs in groups.items():
                    if dRP[:, orbs].min() < HBOND_CUT:
                        anchor[(g, r)] += 1

    if not job.get("allow_no_solvent", False) and len(wat) == 0:
        import collections
        raise ValueError(
            f"{key}: no water oxygens found, so every ped_W column would be "
            f"NaN. Topology resnames: "
            f"{collections.Counter(u.atoms.resnames).most_common(4)}. Pass "
            f"--allow-no-solvent only for a solvent-stripped trajectory.")
    if nframes == 0:
        raise ValueError(
            f"{key}: no frame fell in {lo / 1000:.0f}-{hi / 1000:.0f} ns; the "
            f"trajectory spans {u.trajectory[0].time / 1000:.1f}-"
            f"{u.trajectory[-1].time / 1000:.1f} ns")
    out = {"key": key, "n_frames": nframes,
           "n_heavy": len(heavy), "n_endA": len(idx_A), "n_endB": len(idx_B),
           "n_polar_groups": len(groups), "has_solvent": int(len(wat) > 0),
           "minimum_image": int(used_box)}
    for t in PHARM_TYPES:
        out[f"n_{t}"] = len(type_idx[t])

    # pharm_end_delta: end A occupancy minus end B occupancy, per residue.
    for k, r in enumerate(POCKET_RESIDUES):
        out[f"ped_D_{r}"] = (accD["A"][k] - accD["B"][k]) / nframes
        out[f"ped_W_{r}"] = ((accW["A"][k] - accW["B"][k]) / nframes
                             if len(wat) else np.nan)

    # pocket_frame
    out["pf_depth_A"] = float(np.nanmean(depth_A))
    out["pf_depth_B"] = float(np.nanmean(depth_B))
    out["pf_depth_centroid"] = float(np.mean(depth_c))
    out["pf_span_axis"] = float(np.mean(span))

    # polar_anchor, mirroring salt_bridge's three statistics
    occ = sorted((100.0 * v / nframes for v in anchor.values()), reverse=True)
    out["pa_max_occupancy_pct"] = occ[0] if occ else 0.0
    out["pa_n_anchors_gt50pct"] = int(sum(o > 50 for o in occ))
    out["pa_mean_top3_occupancy_pct"] = float(np.mean(occ[:3])) if occ else 0.0
    return out


def main():
    """Extracts every arm listed and writes one row each."""
    p = argparse.ArgumentParser()
    p.add_argument("--arms", required=True,
                   help="TSV of key, topology, trajectory, sdf (no header).")
    p.add_argument("--out", required=True, help="Output CSV.")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--allow-no-solvent", action="store_true",
                   help="Permit a solvent-stripped trajectory, writing the "
                        "water-mediated columns as NaN.")
    p.add_argument("--start-ns", type=float, default=40.0)
    p.add_argument("--end-ns", type=float, default=500.0)
    a = p.parse_args()

    jobs = []
    for line in open(a.arms):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, top, traj, sdf = line.split("\t")
        jobs.append(dict(key=key, top=top, traj=traj, sdf=sdf, stride=a.stride,
                         start_ns=a.start_ns, end_ns=a.end_ns,
                         allow_no_solvent=a.allow_no_solvent))

    rows, failed = [], []
    for j in jobs:
        try:
            rows.append(arm(j))
            print(f"{j['key']}: ok", flush=True)
        except Exception as e:
            failed.append((j["key"], f"{type(e).__name__}: {e}"))
            print(f"{j['key']}: FAILED {type(e).__name__}: {e}", flush=True)
    if rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"wrote {a.out} ({len(rows)} arms)")
    if failed:
        print(f"\n{len(failed)} arm(s) failed:")
        for k, m in failed:
            print(f"  {k}: {m}")
        sys.exit(1)


if __name__ == "__main__":
    main()
