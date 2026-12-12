#!/usr/bin/env python3
"""Bakes each ligand's bond graph and side-chain positions into role_map.json.

ligand_roles.py originally read every ligand's SDF at runtime to rebuild its
bond graph and find the C17 side chain. That does not deploy: .sdf is in
.gitignore, so the Alpine checkout has no ligand structures and every analysis
script that needs the core/tail split fails there with "Bad input file". It also
put RDKit on the critical path of scripts that otherwise need only mdtraj.

This writes the two derived facts into the role map itself, so the map becomes
self-contained and the runtime needs neither the SDFs nor RDKit:

    bonds                  heavy-atom bonds as SDF index pairs, the graph the
                           topology is matched against
    side_chain_positions   the shared-scaffold positions making up the tail

Run it locally, where the SDFs live, and commit the updated map. Re-run it after
adding a ligand to build_role_map.py.

Usage:
    python cache_role_map_graphs.py [--role_map role_features_test/role_map.json]
"""
import argparse
import json
import os

from rdkit import Chem

from ligand_roles import ROLE_MAP_PATH, side_chain_sdf_indices


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--role_map", default=ROLE_MAP_PATH)
    return p.parse_args()


def main():
    """Adds bonds and side_chain_positions to every ligand in the role map."""
    args = parse_args()
    with open(args.role_map) as fh:
        rmap = json.load(fh)

    root = os.path.dirname(os.path.abspath(__file__))
    for key, entry in rmap["ligands"].items():
        sdf = entry["sdf"]
        path = sdf if os.path.isabs(sdf) else os.path.join(root, sdf)
        mol = Chem.MolFromMolFile(path, removeHs=True)
        if mol is None:
            raise SystemExit(f"\nCould not read the {key} SDF at {path}.")
        rec = entry["by_sdf_index"]
        if mol.GetNumAtoms() != len(rec):
            raise SystemExit(
                f"\n{key}: the SDF has {mol.GetNumAtoms()} heavy atoms but the "
                f"role map records {len(rec)}. Rebuild the map with "
                "role_features_test/build_role_map.py.")
        chain = side_chain_sdf_indices(mol)
        entry["bonds"] = sorted(
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
            for b in mol.GetBonds())
        entry["elements"] = [a.GetSymbol() for a in mol.GetAtoms()]
        entry["side_chain_positions"] = sorted(
            {rec[str(i)]["position"] for i in chain})
        n_tail = sum(1 for r in rec.values()
                     if r["position"] in entry["side_chain_positions"])
        print(f"  {key:<6} {len(entry['bonds']):>3} bonds | side chain "
              f"{n_tail:>2} atoms at {entry['side_chain_positions']}")

    with open(args.role_map, "w") as fh:
        json.dump(rmap, fh, indent=1)
    print(f"\nSaved -> {args.role_map}")


if __name__ == "__main__":
    main()
