#!/usr/bin/env python
"""Scans basic-residue sidechains for salt-bridge contact with the ligand
carboxylate.

Scans all basic (chargeable) residue sidechains for proximity to the LCA
carboxylate, with no assumption about which position participates. Outputs
per-residue occupancy across the analysis window, plus distance time
series for the top-N most-contacted residues.

Usage:
    python salt_bridge_analysis.py <config.yaml> <seq_id> <seq_type>
        [--start-ns START] [--end-ns END]
"""
import os
import re
import sys
import argparse
import numpy as np
import pandas as pd
import MDAnalysis as mda
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("config_path")
parser.add_argument("seq_id")
parser.add_argument("seq_type")
parser.add_argument("--start-ns", type=float, default=40.0,
                     help="Start of analysis window in ns (default: 40)")
parser.add_argument("--end-ns", type=float, default=500.0,
                     help="End of analysis window in ns (default: 500)")
args = parser.parse_args()

config_path, seq_id, seq_type = args.config_path, args.seq_id, args.seq_type

# ── Analysis window ────────────────────────────────────────────────
START_NS = args.start_ns
END_NS   = args.end_ns
START_PS = START_NS * 1000
END_PS   = END_NS   * 1000
TAG      = f"{int(START_NS)}_{int(END_NS)}ns"   # e.g. "40_250ns", "40_500ns"

with open(config_path) as f:
    cfg = yaml.safe_load(f)

# ── Resolve paths ──────────────────────────────────────────────────────────────
base   = os.path.expandvars(cfg["paths"]["base"])
runrel = cfg["paths"]["runrel"]
type_subdir = cfg["paths"]["type_subdir"]

rundir = os.path.join(base, type_subdir[seq_type], seq_id, runrel)

gro = os.path.join(rundir, cfg["trajectory"]["tpr"])
xtc = os.path.join(rundir, cfg["trajectory"]["xtc"])

u = mda.Universe(gro, xtc)

# ── Ligand carboxylate ─────────────────────────────────────────────────────────
# Identified from connectivity + partial charge, NOT a fixed atom index.
# Atom ordering in the exported topology depends on which structure-
# prediction batch produced the source PDB, not just which ligand it is --
# a hardcoded index (formerly config.yaml's ligand.carboxylate_indices)
# silently picked up the wrong atoms for structures from a different batch
# than the one the index was derived from, even for the same ligand. See
# find_carboxylate() below.
lig_resname = cfg["ligand"]["resname"]
lig = u.select_atoms(f"resname {lig_resname}")


# Two-letter elements present in these systems (counterions and the Sage
# ligand set). Anything else parsed from a name falls back to one letter.
TWO_LETTER_ELEMENTS = {"Cl", "Na", "Br", "Mg", "Zn", "Ca", "Fe"}


def atom_element(atom):
    """Returns an atom's chemical element symbol.

    Prefers the topology's own `element` attribute and falls back to parsing
    the atom name. Matching on the raw name works only while the ligand .itp
    uses OpenFF's generic per-element names ("C", "O", "S"); a topology
    carrying unique names ("O41", "C44", ...) would match none of them and
    silently yield an empty candidate set, so the element is what the
    chemistry checks should key on.

    The name fallback takes a two-letter prefix only when it spells an
    element this project actually encounters, otherwise the first letter: a
    sulfate-ester oxygen named "OS3" starts with the letters of osmium, and
    taking the longest alphabetic run would call it Os and drop it from the
    oxygen search.

    Args:
        atom (MDAnalysis.core.groups.Atom): Atom to identify.

    Returns:
        str: Element symbol, capitalized (e.g. "C", "O", "S").
    """
    element = getattr(atom, "element", "")
    if not element:
        letters = re.match(r"[A-Za-z]+", atom.name).group(0)
        two = letters[:2].capitalize()
        element = two if two in TWO_LETTER_ELEMENTS else letters[0]
    return element.capitalize()


def find_carboxylate(atomgroup):
    """Locates a deprotonated carboxylate group by structural signature.

    Looks for -C(=O)[O-]: a carbon bonded to exactly two oxygens that each
    have no other bonds (no H, which distinguishes a deprotonated
    carboxylate/O- from a protonated -COOH or a plain hydroxyl -OH; the
    "bonded to C, not S" check excludes e.g. a sulfate ester's terminal
    oxygens), with near-equal, strongly negative partial charges
    (resonance-delocalized between the two oxygens).

    Args:
        atomgroup (MDAnalysis.AtomGroup): Ligand atoms to search.

    Returns:
        MDAnalysis.AtomGroup: The two carboxylate oxygen atoms.

    Raises:
        ValueError: Not exactly one carbon with two terminal oxygens was
            found, or the candidate oxygens' charges don't look like a
            resonance-delocalized carboxylate.
    """
    candidates = {}  # carbon atom index -> list of its terminal O atoms
    for atom in atomgroup:
        if atom_element(atom) != "O":
            continue
        bonded = atom.bonded_atoms
        if len(bonded) != 1:
            continue  # has an H (hydroxyl) or otherwise isn't terminal
        neighbor = bonded[0]
        if atom_element(neighbor) != "C":
            continue  # e.g. a sulfate ester's O, bonded to S not C
        candidates.setdefault(neighbor.index, []).append(atom)

    carboxyl_carbons = {c: os for c, os in candidates.items() if len(os) == 2}
    if len(carboxyl_carbons) != 1:
        raise ValueError(
            f"Expected exactly 1 carbon with 2 terminal (deprotonated) "
            f"oxygens in the ligand, found {len(carboxyl_carbons)}. Ligand "
            f"may not be a deprotonated carboxylic acid, or bonds weren't "
            f"read correctly from the topology.")
    o_pair = list(carboxyl_carbons.values())[0]
    charges = [o.charge for o in o_pair]
    if abs(charges[0] - charges[1]) > 0.15 or max(charges) > -0.3:
        raise ValueError(
            f"Candidate carboxylate oxygens don't look like a resonance- "
            f"delocalized carboxylate: charges={charges} (expected both "
            f"strongly negative and nearly equal).")
    return mda.AtomGroup(o_pair)


carbox = find_carboxylate(lig)

# ── Build candidate atom selection from config (no position assumption) ───────
sb_cfg     = cfg["salt_bridge"]
CUTOFF     = sb_cfg["cutoff_angstrom"]
MIN_OCC    = sb_cfg["min_occupancy_pct"]
N_TOP      = sb_cfg["n_top_for_timeseries"]

selections = []
for entry in sb_cfg["basic_residues"]:
    atom_str = " ".join(entry["atoms"])
    sel = f"resname {entry['resname']} and name {atom_str}"
    selections.append(sel)

candidate_sel = u.select_atoms(" or ".join(f"({s})" for s in selections))
print(f"{seq_id}: scanning {len(candidate_sel)} candidate basic atoms "
      f"across {candidate_sel.n_residues} residues")

if len(candidate_sel) == 0:
    print(f"{seq_id}: no basic residue atoms found — skipping")
    sys.exit(0)

# ── Group candidate atoms by residue for per-residue min-distance ─────────────
residues = list(candidate_sel.residues)
n_res    = len(residues)
res_atom_idx = [candidate_sel.select_atoms(f"resid {r.resid} and resname {r.resname}")
                for r in residues]

# ── Single pass over trajectory: per-residue min distance to carboxylate ──────
# dist_matrix is sized only to in-window frames — leaving out-of-window rows
# as NaN would silently dilute occupancy, since `NaN < CUTOFF` evaluates to
# False (not NaN) and nanmean() would then count those frames as "no contact".
n_frames_total = len(u.trajectory)
dist_rows = []
for ts in u.trajectory:
    if not (START_PS <= ts.time <= END_PS):
        continue
    carbox_pos = carbox.positions  # (2, 3)
    row = np.full(n_res, np.nan)
    for r_i, atoms in enumerate(res_atom_idx):
        if len(atoms) == 0:
            continue
        d = np.linalg.norm(
            carbox_pos[:, None, :] - atoms.positions[None, :, :], axis=-1
        )
        row[r_i] = d.min()
    dist_rows.append(row)

dist_matrix = np.array(dist_rows) if dist_rows else np.zeros((0, n_res))
n_frames = dist_matrix.shape[0]
print(f"{seq_id}: time window {START_NS:.0f}-{END_NS:.0f} ns "
      f"({n_frames} of {n_frames_total} frames retained)")

# ── Per-residue occupancy summary ──────────────────────────────────────────────
rows = []
for r_i, res in enumerate(residues):
    d = dist_matrix[:, r_i]
    if np.all(np.isnan(d)):
        continue
    occ = np.nanmean(d < CUTOFF) * 100
    rows.append({
        "seq_id":        seq_id,
        "resid":         res.resid,
        "resname":       res.resname,
        "mean_dist_A":   round(np.nanmean(d), 4),
        "min_dist_A":    round(np.nanmin(d), 4),
        "occupancy_pct": round(occ, 2),
    })

occ_df = pd.DataFrame(rows).sort_values("occupancy_pct", ascending=False)
occ_df_filtered = occ_df[occ_df["occupancy_pct"] >= MIN_OCC]

print(f"{seq_id}: {len(occ_df_filtered)}/{len(occ_df)} residues "
      f"≥ {MIN_OCC}% occupancy")
if len(occ_df_filtered) > 0:
    print(occ_df_filtered.head(N_TOP).to_string(index=False))

# ── Save occupancy table ───────────────────────────────────────────────────────
# Default window (40-500ns) keeps writing to the original, untagged directory
# so existing 500ns outputs are never disturbed; any other window gets its own
# tagged subdirectory so it can never collide with the 500ns results.
DEFAULT_TAG = "40_500ns"
subdir = sb_cfg["output_subdir"] if TAG == DEFAULT_TAG else f"{sb_cfg['output_subdir']}_{TAG}"
out_dir = os.path.join(rundir, subdir)
os.makedirs(out_dir, exist_ok=True)
occ_df_filtered.to_csv(
    os.path.join(out_dir, sb_cfg["output_files"]["occupancy"]), index=False)

# ── Save distance time series for top-N residues ──────────────────────────────
top_idx = occ_df.head(N_TOP).index.tolist()
ts_df = pd.DataFrame({"frame": np.arange(n_frames)})
for idx in top_idx:
    res = residues[occ_df.index.get_loc(idx)] if idx in occ_df.index else None
for r_i in range(n_res):
    res = residues[r_i]
    label = f"resid{res.resid}_{res.resname}"
    if occ_df.loc[occ_df["resid"] == res.resid, "occupancy_pct"].values[0] >= \
       occ_df.head(N_TOP)["occupancy_pct"].min():
        ts_df[label] = dist_matrix[:, r_i]

ts_df.to_csv(
    os.path.join(out_dir, sb_cfg["output_files"]["timeseries"]), index=False)

print(f"{seq_id}: done. Outputs written to {out_dir}")
