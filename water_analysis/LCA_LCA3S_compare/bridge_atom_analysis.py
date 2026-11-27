#!/usr/bin/env python3
"""Atom-resolved gate-latch-ligand water bridge for the LCA / LCA-3-S arms.

gate_latch_water_bridge.py answers "is there a water within 4 A of the
ligand, the gate and the latch". It cannot answer which ligand atom that
water touches, and its 4 A cutoff runs over every core heavy atom, carbons
included. That matters for a LCA vs LCA-3-S comparison: the LCA-3-S "core"
contains the sulfate (S plus three terminal oxygens) that LCA does not
have, so a higher LCA-3-S occupancy can come from the larger atom set alone.
This script therefore records, for the same frames:

    legacy   the original definition, reproduced so it can be checked
             against gate_latch_bridge_all_ba_40_500ns_core_qfix.csv;
    common   the same 4 A test restricted to the atoms LCA and LCA-3-S
             share (O3 and the ring carbons), so both ligands are scored
             with an identical atom set;
    polar    water O within 3.5 A of a ligand polar atom, a gate polar atom
             and a latch polar atom (N/O);
    hbond    polar plus H-bond geometry on all three legs (donor-acceptor
             <= 3.5 A and H-D-A angle <= 30 deg);
    site     a water within 3.5 A of both backbone Pro88 O and Arg116 N, the
             position of the conserved "Trp-lock" water, with no ligand
             condition. Combined with the ligand atom (if any) sitting in
             that position, this is what tells displacement apart from the
             bridge simply attaching to a different ligand atom.

Ligand atoms are identified by ordinal, not name: the production .gro uses
bare element names. Heavy-atom order was confirmed identical across all
LCAM and all LCA3S arms from their standalone ligand PDBs. Sulfur cannot be
an H-bond acceptor here (partial charge about +1.7 and no lone-pair model);
it is recorded as its own class so that a water whose nearest ligand atom is
S is reported as S rather than silently pooled with the sulfate oxygens.

HMR note: hydroxyl O in the LCA 3-OH has mass 14.007, so atoms must be
classified by element name, never by mass (mass would call it nitrogen).

Distances are minimum-image with the frame's triclinic box.

Outputs, one set per arm, in --out:
    {key}_events.csv.gz  one row per (frame, water) bridging or in the site
    {key}_frames.csv.gz  one row per frame
    {key}_direct.csv     H-bond occupancy of ligand atoms to protein atoms
    {key}_summary.csv    one row of occupancies

Usage:
    python bridge_atom_analysis.py --arms arms.tsv --out DIR --nproc 16
"""
import argparse
import os
from multiprocessing import Pool

import mdtraj as md
import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import capped_distance, distance_array, minimize_vectors

GATE = set(range(84, 91))
LATCH = set(range(114, 119))
HEAVY_CUT, POLAR_CUT, SITE_CUT = 4.0, 3.5, 3.5
HB_ANGLE = 30.0
STRIDE = 10
START_PS, END_PS = 40000, 500000

# Class of each ligand heavy atom by ordinal; tail = ordinals 0-6.
NAMES = {
    "LCAM": "C21 C20 C22 C23 C24 O4A O4 C17 C16 C15 C14 C13 C12 C11 C9 C8 C7 C6 C5 C10 C1 C2 C3 C4 O1B C19 C18".split(),
    "LCA3S": "C21 C20 C22 C23 C24 O4A O4 C17 C16 C15 C14 C13 C12 C11 C9 C8 C7 C6 C5 C10 C1 C2 C3 C4 O1B S1 OS1 OS2 OS3 C19 C18".split(),
}
TAIL = {"C21", "C20", "C22", "C23", "C24", "O4A", "O4"}


def atom_class(name: str) -> str:
    """Maps a ligand atom name to the class used in the outputs.

    Args:
        name: Standalone-PDB ligand atom name.

    Returns:
        One of "O3" (C3 oxygen), "S", "OS" (sulfate terminal O), "COO",
        "C_core" or "C_tail".

    Raises:
        ValueError: If the atom is not a carbon and matches none of the known
            polar names. Falling through would label it "C_core", silently
            counting a heteroatom as a carbon and dropping it from every polar
            and H-bond feature with no error. A new bile acid is exactly the case
            that triggers this: CDCA's 7-hydroxyl has no entry here.
    """
    if name == "O1B":
        return "O3"
    if name == "S1":
        return "S"
    if name.startswith("OS"):
        return "OS"
    if name in ("O4A", "O4"):
        return "COO"
    if not name.startswith("C"):
        raise ValueError(
            f"unrecognized non-carbon ligand atom {name!r}. Add it to atom_class and to "
            "the polar/core masks before running this ligand, or use the role-based "
            "extractor in role_features_test/, which derives classes from the SDF."
        )
    return "C_tail" if name in TAIL else "C_core"


def bonded_h(top, xyz, box, heavy):
    """Finds the hydrogens bonded to each heavy atom, by distance in frame 0.

    Args:
        top: mdtraj topology.
        xyz (numpy.ndarray): Frame-0 coordinates in A.
        box (numpy.ndarray): Frame-0 box as MDAnalysis dimensions.
        heavy (list[int]): Heavy-atom indices to find hydrogens for.

    Returns:
        dict[int, list[int]]: Hydrogen indices for each heavy atom. Only
        hydrogens in the same residue are considered.
    """
    out = {}
    for i in heavy:
        r = top.atom(i).residue
        hs = [a.index for a in r.atoms if a.element.symbol == "H"]
        if not hs:
            out[i] = []
            continue
        d = distance_array(xyz[[i]], xyz[hs], box=box)[0]
        out[i] = [h for h, x in zip(hs, d) if x < 1.25]
    return out


def is_hbond(xyz, box, don, acc, hs):
    """Tests a donor-H...acceptor H-bond with the 3.5 A / 30 degree criterion.

    Args:
        xyz (numpy.ndarray): Coordinates in A.
        box (numpy.ndarray): MDAnalysis box dimensions.
        don (int): Donor heavy atom.
        acc (int): Acceptor heavy atom.
        hs (list[int]): Hydrogens on the donor.

    Returns:
        bool: True if any hydrogen gives an acceptable geometry.
    """
    if not hs:
        return False
    da = minimize_vectors((xyz[acc] - xyz[don])[None], box)[0]
    r = np.linalg.norm(da)
    if r > POLAR_CUT:
        return False
    dh = minimize_vectors(xyz[hs] - xyz[don], box)
    cos = dh @ da / (np.linalg.norm(dh, axis=1) * r)
    return bool(np.degrees(np.arccos(np.clip(cos, -1, 1))).min() <= HB_ANGLE)


def analyze(job):
    """Runs the analysis for one arm and writes its outputs.

    Args:
        job (tuple): (key, ligand, run directory, output directory).

    Returns:
        str: One-line status.
    """
    key, lig_name, run, out = job
    if os.path.exists(f"{out}/{key}_summary.csv"):
        return f"{key} skip"
    top = md.load_topology(f"{run}/prod_md_500ns.gro")
    el = np.array([a.element.symbol for a in top.atoms])
    lig = [a.index for a in top.atoms if a.residue.name == "LIG" and a.element.symbol != "H"]
    names = NAMES[lig_name]
    got = [el[i] for i in lig]
    if got != [n[0] for n in names]:
        raise ValueError(f"{key}: ligand element order {got} does not match {names}")
    cls = np.array([atom_class(n) for n in names])
    lig = np.array(lig)
    core = np.array([c in ("O3", "S", "OS", "C_core") for c in cls])
    common = np.array([c in ("O3", "C_core") for c in cls])
    polar_lig = np.array([c in ("O3", "OS", "COO") for c in cls])

    prot = [a for a in top.atoms if a.residue.is_protein]
    gate = np.array([a.index for a in prot if a.residue.resSeq in GATE and a.element.symbol != "H"])
    latch = np.array([a.index for a in prot if a.residue.resSeq in LATCH and a.element.symbol != "H"])
    pol = np.array([a.index for a in prot if a.element.symbol in ("N", "O")])
    pol_tag = np.array([f"{top.atom(i).residue.resSeq}{top.atom(i).residue.code or 'X'}:{top.atom(i).name}" for i in pol])
    pol_res = np.array([top.atom(i).residue.resSeq for i in pol])
    g_pol = np.isin(pol_res, list(GATE))
    l_pol = np.isin(pol_res, list(LATCH))
    atom_tag = {i: f"{top.atom(i).residue.resSeq}{top.atom(i).residue.code or 'X'}:{top.atom(i).name}" for i in np.r_[gate, latch]}

    def named(res, nm):
        """Returns the index of a protein atom by residue number and name."""
        return next(a.index for a in prot if a.residue.resSeq == res and a.name == nm)

    p88o, r116n = named(88, "O"), named(116, "N")
    ca88, ca116 = named(88, "CA"), named(116, "CA")
    wo, wres = [], []
    for r in top.residues:
        if r.name in ("HOH", "WAT", "SOL"):
            ids = [a.index for a in r.atoms]
            if len(ids) == 3:
                wo.append(ids[0])
                wres.append(r.resSeq)
    wo, wres = np.array(wo), np.array(wres)

    ev, fr, direct, hyd = [], [], {}, {}
    nf, hmap = 0, None
    for ch in md.iterload(f"{run}/prod_md_500ns.xtc", top=top, chunk=100, stride=STRIDE):
        keep = (ch.time >= START_PS) & (ch.time <= END_PS)
        for k in np.where(keep)[0]:
            xyz = ch.xyz[k].astype(np.float32) * 10
            box = np.r_[ch.unitcell_lengths[k] * 10, ch.unitcell_angles[k]].astype(np.float32)
            if hmap is None:
                hmap = bonded_h(top, xyz, box, list(pol) + list(lig))
            t = float(ch.time[k]) / 1000
            fi = nf
            nf += 1
            # waters near the ligand, and waters in the Pro88 O / Arg116 N site
            pl = capped_distance(xyz[lig], xyz[wo], HEAVY_CUT, box=box, return_distances=False)
            near_l = set(pl[:, 1].tolist()) if len(pl) else set()
            ps = capped_distance(xyz[[p88o]], xyz[wo], SITE_CUT, box=box, return_distances=False)
            pr = capped_distance(xyz[[r116n]], xyz[wo], SITE_CUT, box=box, return_distances=False)
            site = set(ps[:, 1].tolist()) & set(pr[:, 1].tolist())
            cand = np.array(sorted(near_l | site), dtype=int)

            # direct ligand-protein H-bonds
            dlp = distance_array(xyz[lig[polar_lig]], xyz[pol], box=box)
            for a, b in zip(*np.where(dlp <= POLAR_CUT)):
                li, pi = lig[polar_lig][a], pol[b]
                if is_hbond(xyz, box, pi, li, hmap[pi]) or is_hbond(xyz, box, li, pi, hmap[li]):
                    q = (names[int(np.where(lig == li)[0][0])], cls[int(np.where(lig == li)[0][0])], pol_tag[b])
                    direct.setdefault(q, set()).add(fi)
                    # "ANY" pools atoms of one class per frame: the three sulfate oxygens
                    # swap places as the group rotates, so a per-atom tally splits one
                    # continuous interaction into several partial ones
                    direct.setdefault(("ANY",) + q[1:], set()).add(fi)

            mid = xyz[p88o] + minimize_vectors((xyz[r116n] - xyz[p88o])[None], box)[0] / 2
            dmid = distance_array(mid[None].astype(np.float32), xyz[lig], box=box)[0]
            dpo = distance_array(xyz[[p88o]], xyz[lig], box=box)[0]
            drn = distance_array(xyz[[r116n]], xyz[lig], box=box)[0]
            in_site = (dpo <= SITE_CUT) & (drn <= SITE_CUT)
            dgl = distance_array(xyz[gate], xyz[lig], box=box)
            rowf = dict(frame=fi, t_ns=t,
                        ca88_ca116=float(distance_array(xyz[[ca88]], xyz[[ca116]], box=box)[0, 0]),
                        p88o_r116n=float(distance_array(xyz[[p88o]], xyz[[r116n]], box=box)[0, 0]),
                        gate_lig=float(dgl.min()), site_water=len(site),
                        lig_in_site=",".join(np.array(names)[in_site]),
                        lig_nearest_mid=names[int(dmid.argmin())], d_lig_mid=float(dmid.min()),
                        mid_class=cls[int(dmid.argmin())])
            for c in ("O3", "S", "OS"):
                m = cls == c
                rowf[f"d_{c}_p88o"] = float(dpo[m].min()) if m.any() else np.nan
                rowf[f"d_{c}_r116n"] = float(drn[m].min()) if m.any() else np.nan
            # The carboxylate counts here too, for the reason given at the bridge flags
            # above. The "_nuc" copies carry the head-group-only value, so a flipped pose
            # shows up as a direct contact with no head-group contact rather than as zero.
            rowf.update(hb_dir_116N=0, hb_dir_117N=0, hb_dir_116side=0,
                        hb_dir_116N_nuc=0, hb_dir_117N_nuc=0, hb_dir_116side_nuc=0)
            for q, ids in direct.items():
                if q[0] != "ANY" or q[1] not in ("O3", "OS", "COO") or fi not in ids:
                    continue
                tag = q[2].split(":")
                res = int("".join(ch for ch in tag[0] if ch.isdigit()))
                if res == 116 and tag[1] == "N":
                    flag = "hb_dir_116N"
                elif res == 117 and tag[1] == "N":
                    flag = "hb_dir_117N"
                elif res == 116 and tag[1] in ("NE", "NH1", "NH2"):
                    flag = "hb_dir_116side"
                else:
                    continue
                rowf[flag] = 1
                if q[1] in ("O3", "OS"):
                    rowf[flag + "_nuc"] = 1
            flags = dict(legacy=0, common=0, polar=0, hbond=0, hbond_nuc=0, lg=0, ll=0)
            hb_lg = hb_ll = False
            hb_wat = {c: 0 for c in ("O3", "OS", "COO")}

            if len(cand):
                wi = wo[cand]
                dl = distance_array(xyz[wi], xyz[lig], box=box)
                dg = distance_array(xyz[wi], xyz[gate], box=box)
                dt = distance_array(xyz[wi], xyz[latch], box=box)
                dp = distance_array(xyz[wi], xyz[pol], box=box)
                for j, w in enumerate(cand):
                    o = wo[w]
                    hs = [o + 1, o + 2]
                    # H-bonds from this water to the ligand / gate / latch
                    lig_hb = []
                    for a in np.where(polar_lig & (dl[j] <= POLAR_CUT))[0]:
                        as_don = is_hbond(xyz, box, o, lig[a], hs)
                        as_acc = is_hbond(xyz, box, lig[a], o, hmap[lig[a]])
                        if as_don or as_acc:
                            lig_hb.append(names[a] + ("<" if as_don else ">"))
                            hb_wat[cls[a]] += 1
                    prot_hb = []
                    for b in np.where(dp[j] <= POLAR_CUT)[0]:
                        if is_hbond(xyz, box, o, pol[b], hs) or is_hbond(xyz, box, pol[b], o, hmap[pol[b]]):
                            prot_hb.append(b)
                    ghb = [b for b in prot_hb if g_pol[b]]
                    thb = [b for b in prot_hb if l_pol[b]]
                    ng, nt, nl = dg[j].min() < HEAVY_CUT, dt[j].min() < HEAVY_CUT, dl[j].min() < HEAVY_CUT
                    leg = ng and nt and dl[j][core].min() < HEAVY_CUT
                    com = ng and nt and dl[j][common].min() < HEAVY_CUT
                    lp = dl[j][polar_lig].min() <= POLAR_CUT
                    po = lp and (dp[j][g_pol] <= POLAR_CUT).any() and (dp[j][l_pol] <= POLAR_CUT).any()
                    # Any ligand polar atom can carry the bridge, the tail carboxylate
                    # included. A flipped pose that presents the carboxylate to the gate and
                    # latch is a predicted binding orientation, not a QC failure, and in 23
                    # of 228 arms it is the only thing holding the latch. No distance test is
                    # needed to require the group be "at the top" of the pocket: a water
                    # H-bonded to the ligand and to both the gate and the latch already
                    # forces that geometry. hbond_nuc keeps the old head-group-only value so
                    # the two orientations can still be separated downstream.
                    nuc_hb = [x for x in lig_hb if not x.startswith("O4")]
                    hb = bool(lig_hb and ghb and thb)
                    hb_nuc = bool(nuc_hb and ghb and thb)
                    hb_lg |= bool(lig_hb and ghb)
                    hb_ll |= bool(lig_hb and thb)
                    flags["legacy"] += leg
                    flags["common"] += com
                    flags["polar"] += po
                    flags["hbond"] += hb
                    flags["hbond_nuc"] += hb_nuc
                    flags["lg"] += nl and ng
                    flags["ll"] += nl and nt
                    if leg or com or po or hb or w in site:
                        near = int(dl[j].argmin())
                        pn = np.where(polar_lig)[0]
                        npol = pn[dl[j][pn].argmin()]
                        ev.append(dict(
                            frame=fi, t_ns=t, water=int(wres[w]), legacy=int(leg), common=int(com), polar=int(po),
                            hbond=int(hb), in_site=int(w in site), d_lig=float(dl[j].min()), near_lig=names[near],
                            near_class=cls[near], d_polar=float(dl[j][npol]), near_polar=names[npol],
                            d_O3=float(dl[j][cls == "O3"].min()),
                            d_S=float(dl[j][cls == "S"].min()) if (cls == "S").any() else np.nan,
                            d_OS=float(dl[j][cls == "OS"].min()) if (cls == "OS").any() else np.nan,
                            d_Ccore=float(dl[j][cls == "C_core"].min()),
                            lig_hb="|".join(lig_hb), gate_near=atom_tag[gate[dg[j].argmin()]],
                            latch_near=atom_tag[latch[dt[j].argmin()]],
                            gate_hb="|".join(pol_tag[ghb]), latch_hb="|".join(pol_tag[thb]),
                            other_hb="|".join(pol_tag[[b for b in prot_hb if not (g_pol[b] or l_pol[b])]])))
            rowf.update({f"n_{k2}": int(v) for k2, v in flags.items()})
            rowf.update(hb_lg=int(hb_lg), hb_ll=int(hb_ll), **{f"nw_hb_{c}": v for c, v in hb_wat.items()})
            fr.append(rowf)

    frames, events = pd.DataFrame(fr), pd.DataFrame(ev)
    frames.round(3).to_csv(f"{out}/{key}_frames.csv.gz", index=False)
    events.round(3).to_csv(f"{out}/{key}_events.csv.gz", index=False)
    pd.DataFrame([dict(lig_atom=k2[0], lig_class=k2[1], prot_atom=k2[2], occupancy=len(v) / nf)
                  for k2, v in direct.items()]).to_csv(f"{out}/{key}_direct.csv", index=False)
    s = dict(key=key, ligand=lig_name, n_frames=nf)
    for k2 in ("legacy", "common", "polar", "hbond", "hbond_nuc", "lg", "ll"):
        s[f"{k2}_occ"] = (frames[f"n_{k2}"] > 0).mean()
        s[f"{k2}_mean_n"] = frames[f"n_{k2}"].mean()
    pd.DataFrame([s]).to_csv(f"{out}/{key}_summary.csv", index=False)
    return f"{key} ok {nf} frames, {len(events)} events, legacy {s['legacy_occ']:.4f} hbond {s['hbond_occ']:.4f}"


def safe(job):
    """Runs analyze() and reports, rather than raises, a failure.

    Args:
        job (tuple): See analyze().

    Returns:
        str: One-line status.
    """
    try:
        return analyze(job)
    except Exception as e:  # one bad arm should not kill the other 227
        return f"{job[0]} FAILED {type(e).__name__}: {e}"


def main():
    """Parses arguments and runs every arm in the list."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", required=True, help="TSV: key, ligand (LCAM|LCA3S), run directory")
    p.add_argument("--out", required=True)
    p.add_argument("--nproc", type=int, default=1)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [tuple(l.rstrip("\n").split("\t")) + (a.out,) for l in open(a.arms) if l.strip()]
    with Pool(a.nproc) as pool:
        for msg in pool.imap_unordered(safe, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
