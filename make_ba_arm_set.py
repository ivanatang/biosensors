#!/usr/bin/env python3
"""Converts an approved holo handoff roster into md_arm_set.csv's schema.

The 2026-11-20 handoff delivers its roster as approved_holo_arms.csv, which
names the same facts differently from orig_data/md_arm_set.csv: role rather
than class, matched_negative rather than nonbinder, and a delivery_pdb path
relative to the handoff package. make_ba_seq_ids.py and
build_ba_feat_table.py both read the md_arm_set schema, so this translates
once here instead of teaching both readers a second layout.

What the handoff does not carry. The previous roster came from a Boltz-2 QC
sweep and held per-arm pose and geometry diagnostics; this package is a
selection roster and carries only three of those sixteen columns
(plddt_ligand, plddt_protein, affinity_probability_binary). The remaining
thirteen QC and co-folding names are emitted empty rather than dropped,
because make_ba_seq_ids.py indexes them by name and would otherwise raise.
Nothing currently reads them: ba_ml_classification.py, the co-folding
baseline they were kept for, does not exist in the repo, and
needs_restrained_min appears only in a comment in em_PYR1_BA.sh (the
restrained stage runs on every arm by design, so no arm depends on the
flag). They are left blank rather than back-filled from the previous
delivery: for the 60 reseeded arms the old diagnostics describe a structure
that is no longer the starting point.

Columns are never remapped across a change of meaning. n_gate_passing is
kept under its own name rather than written into n_valid_seeds, because
"passed the geometry gate" and "was a valid seed" are different counts.

Usage:
    python make_ba_arm_set.py \
        --handoff orig_data/LCA_LCA3S_20261120 \
        --out orig_data/md_arm_set_20261120.csv
"""
import argparse
import os

import pandas as pd

# Handoff column -> md_arm_set column, where the two mean the same thing.
RENAME = {
    "plddt_protein": "binary_plddt_protein",
    "affinity_probability_binary": "binary_affinity_probability_binary",
    "confidence_score": "binary_confidence_score",
}

# QC and co-folding names make_ba_seq_ids.py indexes by name. Any not
# supplied by the handoff are emitted empty; see the module docstring.
REQUIRED_EMPTY = [
    "plddt_pocket", "geometry_score", "iptm", "ligand_iptm", "binary_iptm",
    "binary_ligand_iptm", "binary_n_interface_unsatisfied",
    "binary_binding_mode", "needs_restrained_min", "pose_rmsd_spread",
    "seed_agreement", "flipped_fraction", "min_steric", "min_polar",
    "n_valid_seeds", "hbond_distance",
]

ROLE_TO_CLASS = {"binder": "binder", "matched_negative": "nonbinder"}

LEAD = ["sequence_id", "ligand", "class", "manifest_label",
        "binds_this_ligand", "pocket_sequence", "protein_sequence", "pdb"]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--handoff", default="orig_data/LCA_LCA3S_20261120",
                   help="Vendored handoff directory holding "
                        "approved_holo_arms.csv and pdbs/")
    p.add_argument("--roster", default="approved_holo_arms.csv",
                   help="Roster filename inside the handoff directory")
    p.add_argument("--out", default="orig_data/md_arm_set_20261120.csv")
    return p.parse_args()


def main():
    """Writes the translated arm set."""
    args = parse_args()
    src = pd.read_csv(os.path.join(args.handoff, args.roster))

    unknown = set(src["role"]) - set(ROLE_TO_CLASS)
    if unknown:
        raise SystemExit(f"unmapped role values: {sorted(unknown)}")

    out = src.rename(columns=RENAME).copy()
    out["class"] = src["role"].map(ROLE_TO_CLASS)
    out["binds_this_ligand"] = (src["role"] == "binder").astype(int)
    # The previous roster's manifest_label was the collaborator's free-text
    # call. This package states the same thing in evidence, which is a
    # controlled vocabulary, so it is carried through under both names
    # rather than invented.
    out["manifest_label"] = src["evidence"]
    # Point at the vendored copy, not the handoff-relative path, so every
    # downstream reader resolves it from the repo root.
    pdb_dir = os.path.join(args.handoff, "pdbs")
    out["pdb"] = src["delivery_pdb"].map(
        lambda p: os.path.join(pdb_dir, os.path.basename(p)))

    for c in REQUIRED_EMPTY:
        if c not in out.columns:
            out[c] = ""

    missing = [p for p in out["pdb"] if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"{len(missing)} roster rows have no vendored PDB, "
                         f"first: {missing[0]}")

    out = out[LEAD + [c for c in out.columns if c not in LEAD]]
    out.to_csv(args.out, index=False)

    n_bind = int(out["binds_this_ligand"].sum())
    print(f"{len(out)} arms -> {args.out}")
    print(f"  {n_bind} binder, {len(out) - n_bind} nonbinder")
    print(f"  by ligand: {dict(out['ligand'].value_counts())}")
    print(f"  populated from handoff: {sorted(RENAME.values())}")
    print(f"  emitted empty: {sorted(c for c in REQUIRED_EMPTY if (out[c] == '').all())}")


if __name__ == "__main__":
    main()
