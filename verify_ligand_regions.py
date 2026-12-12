#!/usr/bin/env python3
"""Regression check that retiring LIGAND_PATTERNS did not move the core/tail split.

ligand_regions.py used to carry a hardcoded LIGAND_PATTERNS table mapping each
ligand's exact heavy-atom element sequence to the ordinal positions of its C17
side chain. It was replaced on 2026-12-11 by ligand_roles.py, which derives the
same split from the molecular graph. Because core_tail_delta and water_bridge
are built from that split, any disagreement would silently change 41 of the
model's feature columns, so the equivalence is asserted here rather than assumed.

RETIRED_TAIL_ORDINALS below is copied verbatim from the deleted table. It is
frozen on purpose: it records what the pipeline did before the change, and is
the only remaining copy.

With --topology, the check runs against a real production topology, which also
exercises the bond records the graph route actually reads at analysis time. Run
it with no arguments for the SDF-only check, which needs nothing from Alpine.

Usage:
    python verify_ligand_regions.py
    python verify_ligand_regions.py --topology run.tpr --seq_id lcam_rs0007
"""
import argparse
import os
import sys

from ligand_roles import (load_role_map, side_chain_sdf_indices,
                          side_chain_positions, tail_ordinals)

# Verbatim from the retired LIGAND_PATTERNS table, keyed by the label it used.
RETIRED_TAIL_ORDINALS = {
    "LCA (original 95-seq cohort)": {0, 1, 3, 4, 7, 9, 19},
    "LCA (new-ligand test batch)": {0, 1, 2, 3, 4, 5, 6},
    "CDCA (new-ligand test batch)": {0, 1, 2, 3, 4, 5, 6},
    "GLCA (new-ligand test batch, tail includes glycine conjugate)":
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
    "LCA3S (new-ligand test batch)": {0, 1, 2, 3, 4, 5, 6},
    "LCAM (BA 228-arm set)": {0, 1, 2, 3, 4, 5, 6},
    "LCA3S (BA 228-arm set)": {0, 1, 2, 3, 4, 5, 6},
}

# The two orderings the 280-arm cohort actually uses, which are the ones whose
# equivalence decides whether the committed feature table is still valid.
BA_SET = {"LCAM": "LCAM (BA 228-arm set)", "LCA3S": "LCA3S (BA 228-arm set)"}


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default=None,
                   help="Production topology (.tpr or .gro) to check against.")
    p.add_argument("--seq_id", default="", help="Arm id, to infer the ligand.")
    return p.parse_args()


def check_sdf_route(rmap):
    """Checks the graph route against each ligand's own SDF.

    Args:
        rmap: Parsed role map.

    Returns:
        bool: True if every ligand's graph-derived side chain matches the
        component found directly on its SDF.
    """
    try:
        from rdkit import Chem
    except ImportError:
        print("== graph route, ligand SDF as topology: SKIPPED (no RDKit) ==")
        return True
    ok = True
    print("== graph route, ligand SDF as topology ==")
    for key, v in rmap["ligands"].items():
        # .sdf is gitignored, so the Alpine checkout has no ligand structures.
        # The runtime does not need them (the graph is cached in the role map);
        # only this local cross-check against the original files does.
        if not os.path.exists(v["sdf"]):
            print(f"  {key:<6} SKIPPED, {v['sdf']} not present here")
            continue
        mol = Chem.MolFromMolFile(v["sdf"], removeHs=True)
        elements = [a.GetSymbol() for a in mol.GetAtoms()]
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        got = tail_ordinals(elements, bonds=bonds, ligand_key=key)
        want = side_chain_sdf_indices(mol)
        ok &= got == want
        els = "".join(sorted(elements[i] for i in got))
        print(f"  {key:<6} {len(got):>2} tail atoms ({els})   {got == want}")
    return ok


def check_stored_route(rmap):
    """Checks the stored-ordering route against the retired table's ordinals.

    Args:
        rmap: Parsed role map.

    Returns:
        bool: True if both BA-set ligands reproduce their retired ordinals.
    """
    ok = True
    print("\n== stored ordering vs the retired LIGAND_PATTERNS ==")
    for key, label in BA_SET.items():
        entry = rmap["ligands"][key]
        elements = [entry["by_ordinal"][str(o)]["element"]
                    for o in range(len(entry["by_ordinal"]))]
        got = tail_ordinals(elements, ligand_key=key)
        want = RETIRED_TAIL_ORDINALS[label]
        ok &= got == want
        print(f"  {key:<6} {sorted(got)} == {sorted(want)}   {got == want}")
    return ok


def check_topology(path, seq_id, rmap):
    """Checks the graph route against a real production topology.

    Args:
        path: Topology file readable by mdtraj.
        seq_id: Arm id, used to infer the ligand.
        rmap: Parsed role map.

    Returns:
        bool: True if the topology's own bond records give the retired ordinals.
    """
    import mdtraj as md
    from ligand_regions import heavy_atom_bonds
    from ligand_roles import bonds_from_geometry, ligand_key_from_seq_id

    top = md.load(path).topology if not path.endswith(".tpr") else None
    if top is None:
        raise SystemExit("\nPass a .gro or .pdb; mdtraj cannot read a .tpr alone.")
    heavy = [a for a in top.atoms
             if a.residue.name == "LIG" and a.element.symbol != "H"]
    if not heavy:
        raise SystemExit(f"\nNo LIG residue in {path}.")
    elements = [a.element.symbol for a in heavy]
    bonds = heavy_atom_bonds(top, heavy)
    key = ligand_key_from_seq_id(seq_id)
    print(f"\n== real topology {path} ==")
    print(f"  ligand {key} | {len(heavy)} heavy atoms | {len(bonds)} bonds "
          f"from the topology")
    ok = True

    # The production path loads a .gro, which carries no bond section, so the
    # geometric fallback is the one that actually runs there. Check it reproduces
    # the recorded bonds exactly rather than only that it gives the right answer.
    traj = md.load(path)
    xyz = traj.xyz[0, [a.index for a in heavy]]
    box = None if traj.unitcell_vectors is None else traj.unitcell_vectors[0]
    geo = bonds_from_geometry(xyz, box=box)
    print(f"  unit cell vectors: {'none' if box is None else box.round(2).tolist()}")
    if bonds:
        same = {tuple(sorted(b)) for b in bonds} == {tuple(sorted(b)) for b in geo}
        ok &= same
        print(f"  geometric inference: {len(geo)} bonds, identical to the "
              f"topology's: {same}")
    got_geo = tail_ordinals(elements, bonds=geo, ligand_key=key, seq_id=seq_id)
    want = RETIRED_TAIL_ORDINALS[BA_SET[key]]
    ok &= got_geo == want
    print(f"  graph route (geometric bonds) {sorted(got_geo)} == retired "
          f"{sorted(want)}   {got_geo == want}")
    if bonds:
        got = tail_ordinals(elements, bonds=bonds, ligand_key=key, seq_id=seq_id)
        ok &= got == want
        print(f"  graph route (topology bonds) {sorted(got)} == retired "
              f"{sorted(want)}   {got == want}")
    return ok


def main():
    """Runs every available equivalence check and exits non-zero on mismatch."""
    args = parse_args()
    rmap = load_role_map()
    ok = check_sdf_route(rmap) and check_stored_route(rmap)

    print("\n== ligands the retired table could not reach without a new entry ==")
    for key in ("CDCA", "GLCA"):
        n = len(side_chain_positions(key, rmap))
        rec = rmap["ligands"][key]["by_sdf_index"]
        pos = side_chain_positions(key, rmap)
        n_atoms = sum(1 for r in rec.values() if r["position"] in pos)
        print(f"  {key:<6} side chain {n_atoms} atoms over {n} scaffold positions, "
              f"stored ordering: {'by_ordinal' in rmap['ligands'][key]}")

    if args.topology:
        ok &= check_topology(args.topology, args.seq_id, rmap)

    print("\nEQUIVALENT: the split is unchanged" if ok else "\nMISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
