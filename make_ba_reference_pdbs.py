#!/usr/bin/env python3
"""Writes the per-arm protein_<prefix><id>.pdb reference structures for the BA set.

rmsd_to_ref/extract_gate_latch_rmsd_feats.py measures gate and latch RMSD
against each sequence's predicted starting structure, which it finds by
globbing protein_*.pdb in the arm's directory. The LCA cohort got those files
from its parameterization step, which split the Boltz-2 complex into protein
and ligand before building the system. The BA arms were parameterized from
the complexes in orig_data/LCA_LCA3S/ without that split being kept, so the
references are absent and the script would silently return None for every arm
(giving NaN gate/latch columns for all 228).

This regenerates them from the same source complexes, matching the LCA
cohort's convention exactly: chain A ATOM records only, no hydrogens (the
Boltz-2 output has none), named protein_<prefix><id>.pdb.

Usage:
    python make_ba_reference_pdbs.py --seq_list seq_ids_ba.txt \
        --config config_ba.yaml --src orig_data/LCA_LCA3S
"""
import argparse
import os
import re

import pandas as pd
import yaml

# Controls are named POS_<name>__<LIG>.pdb in the source set; every other arm
# is BA_PYR1_<4-digit id>__<LIG>.pdb.
CONTROL_IDS = {"G0", "seq26"}
LIGAND_FOR_PREFIX = {"lcam": "LCAM", "lca3s": "LCA3S"}

SEQ_ID_RE = re.compile(r"^(lcam|lca3s)_(.+)_(binder|nb)$")


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq_list", default="seq_ids_ba.txt")
    p.add_argument("--config", default="config_ba.yaml")
    p.add_argument("--src", default="orig_data/LCA_LCA3S",
                   help="Directory holding the Boltz-2 complexes; used only "
                        "when --meta is not given")
    p.add_argument("--meta", default=None,
                   help="ba_arm_metadata CSV to read each arm's source "
                        "complex from. Required for handoffs after the "
                        "original delivery, whose filenames carry a seed "
                        "field and cannot be rebuilt from a seq_id")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be written without writing it")
    return p.parse_args()


def source_pdb(src_dir, prefix, arm_id):
    """Builds the path to an arm's source Boltz-2 complex.

    Only valid for the original 228-arm delivery, whose filenames are
    exactly <design>__<LIG>.pdb over two design namespaces. Later handoffs
    add a __seed<N> field and further namespaces, so their filenames cannot
    be rebuilt from a seq_id; pass --meta instead and the path is read from
    the metadata rather than guessed.

    Args:
        src_dir (str): Directory holding the complexes.
        prefix (str): 'lcam' or 'lca3s'.
        arm_id (str): BA_PYR1 number, or a control name ('G0', 'seq26').

    Returns:
        str: Path to the complex PDB.
    """
    stem = f"POS_{arm_id}" if arm_id in CONTROL_IDS else f"BA_PYR1_{arm_id}"
    return os.path.join(src_dir, f"{stem}__{LIGAND_FOR_PREFIX[prefix]}.pdb")


def pdb_by_seq_id(meta_csv):
    """Maps seq_id to its source complex, as recorded at roster build time.

    Args:
        meta_csv (str): A ba_arm_metadata CSV from make_ba_seq_ids.py.

    Returns:
        dict: seq_id to the complex PDB path.

    Raises:
        SystemExit: The file lacks the seq_id or pdb column.
    """
    meta = pd.read_csv(meta_csv)
    missing = {"seq_id", "pdb"} - set(meta.columns)
    if missing:
        raise SystemExit(f"{meta_csv} lacks column(s) {sorted(missing)}")
    return dict(zip(meta["seq_id"], meta["pdb"]))


def chain_a_protein_lines(pdb_path):
    """Extracts the chain A protein ATOM records from a complex PDB.

    The ligand is a separate chain, so filtering on record type and chain ID
    is enough; no resname list is needed.

    Args:
        pdb_path (str): Path to the complex PDB.

    Returns:
        list[str]: ATOM lines for chain A, in file order.

    Raises:
        ValueError: No chain A ATOM records were found.
    """
    lines = []
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[21:22] == "A":
                lines.append(line)
    if not lines:
        raise ValueError(f"No chain A ATOM records in {pdb_path}")
    return lines


def main():
    """Writes one reference PDB per arm and reports the totals."""
    args = parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    base = cfg["paths"]["base"]
    type_subdir = cfg["paths"]["type_subdir"]
    seq_labels = cfg["seq_labels"]

    pdb_map = pdb_by_seq_id(args.meta) if args.meta else None

    written = skipped = 0
    for raw in open(args.seq_list):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split("\t")
        seq_id = parts[0]
        label = parts[1] if len(parts) > 1 else "Binder"

        m = SEQ_ID_RE.match(seq_id)
        if not m:
            raise ValueError(f"Unrecognized seq_id format: {seq_id}")
        prefix, arm_id, suffix = m.groups()

        src = (pdb_map[seq_id] if pdb_map is not None
               else source_pdb(args.src, prefix, arm_id))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"[{seq_id}] source complex not found: {src}")

        arm_dir = os.path.join(base, seq_labels.get(label, type_subdir[suffix]), seq_id)
        if not os.path.isdir(arm_dir):
            raise FileNotFoundError(f"[{seq_id}] arm directory not found: {arm_dir}")

        # Matches the LCA cohort's protein_pair3101.pdb style: prefix and id
        # concatenated with the separating underscore dropped.
        out_path = os.path.join(arm_dir, f"protein_{prefix}{arm_id}.pdb")
        lines = chain_a_protein_lines(src)

        if args.dry_run:
            print(f"  would write {out_path}  ({len(lines)} atoms)")
            skipped += 1
            continue

        with open(out_path, "w") as fh:
            fh.writelines(lines)
            fh.write("TER\nEND\n")
        written += 1

    print(f"\nWrote {written} reference PDBs" + (f", {skipped} dry-run" if skipped else ""))


if __name__ == "__main__":
    main()
