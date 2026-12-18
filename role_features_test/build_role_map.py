#!/usr/bin/env python3
"""Derives a ligand-agnostic atom role map for the bile-acid ligands.

Replaces the hardcoded per-ligand atom-name lists in
water_analysis/LCA_LCA3S_compare/bridge_atom_analysis.py. Each heavy atom of a
ligand is described by two things that carry across ligands:

    role      what the atom can do chemically: hydroxyl (donor and acceptor),
              anionic (acceptor only, formally charged), ester (acceptor only,
              neutral), amide_N, carbon.
    position  where it sits on the shared bile-acid scaffold, as an index into
              the maximum common substructure (MCS) of every ligand supplied.
              A substituent takes the position of the scaffold atom it hangs
              off, so the LCA 3-hydroxyl and the LCA-3-S 3-sulfate share a
              position while differing in role.

Chemistry and scaffold come from the ligand SDF, which carries bond orders and
formal charges. The GROMACS .itp supplies the simulation's atom order, which
differs from the SDF order, so the two are matched by graph isomorphism on the
heavy-atom connectivity rather than by atom name or ordinal.

Equivalent atoms within a group (the three sulfate oxygens, the two carboxylate
oxygens) share a group id so occupancies can be pooled; counting them
separately would make a result depend on arbitrary atom numbering.

Usage:
    python build_role_map.py --out role_map.json
"""
import argparse
import json
import os
import sys

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match
from rdkit import Chem
from rdkit.Chem import rdFMCS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ligand_roles import side_chain_sdf_indices

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Ligand key -> (SDF with bond orders and charges, GROMACS topology giving the simulation atom order).
# A topology is only needed for a ligand that has been simulated.
LIGANDS = {
    "LCAM": ("binders/lca_001_binder/ligand_lca001.sdf", "role_features_test/lig/lcam_1392_binder.itp"),
    "LCA3S": ("binders/lca3s_001_binder/ligand_lca3s001.sdf", "role_features_test/lig/lca3s_1392_binder.itp"),
    "CDCA": ("binders/cdca_001_binder/ligand_cdca001.sdf", None),
    "GLCA": ("binders/glca_001_binder/ligand_glca001.sdf", None),
}


def atom_role(a: Chem.Atom) -> str:
    """Classifies a heavy atom by what it can do in an H-bond.

    The distinction that matters mechanistically is whether the atom can donate.
    A sulfate oxygen and a hydroxyl oxygen both accept, but only the hydroxyl
    donates, which is why a water bound to sulfate has no hydrogen left for the
    latch.

    Args:
        a: RDKit atom from a molecule with explicit or implicit hydrogens.

    Returns:
        One of "hydroxyl", "anionic", "ester", "amide_N", "carbon", "other".
    """
    # includeNeighbors is required: GetTotalNumHs() alone counts only implicit
    # and property hydrogens, so an SDF written with explicit H atoms reports 0
    # and every hydroxyl would be classified "ester" (acceptor only, no donor)
    # with nothing raising. The repo's own SDFs carry no explicit H, which is
    # why this was latent, but a ligand prepared by another tool would hit it.
    nh = a.GetTotalNumHs(includeNeighbors=True)
    s = a.GetSymbol()
    if s == "C":
        return "carbon"
    if s == "N":
        return "amide_N" if nh else "other"
    if s != "O":
        return "other"
    if nh:
        return "hydroxyl"
    # An oxygen of a formally charged group: the charge may sit on either oxygen
    # of a resonance pair, so look at the whole group, not this atom alone.
    for nb in a.GetNeighbors():
        if nb.GetSymbol() in ("S", "C", "P"):
            os_ = [x for x in nb.GetNeighbors() if x.GetSymbol() == "O"]
            if any(x.GetFormalCharge() < 0 for x in os_) and len(os_) > 1:
                return "anionic" if a.GetDegree() == 1 else "ester"
    return "ester"


def group_ids(mol: Chem.Mol) -> dict:
    """Assigns equivalent atoms of one functional group a shared id.

    Args:
        mol: Ligand molecule.

    Returns:
        Map from atom index to group id. Terminal oxygens on a common heavy
        neighbour share an id; every other atom is its own group.
    """
    g = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "O" and a.GetDegree() == 1 and not a.GetTotalNumHs():
            g[a.GetIdx()] = f"grp{a.GetNeighbors()[0].GetIdx()}"
        else:
            g[a.GetIdx()] = f"at{a.GetIdx()}"
    return g


def regions(mol: Chem.Mol) -> dict:
    """Splits a ligand into nucleus and tail in this molecule's atom indexing.

    role_features.py reads a "region" field for every atom and this module did
    not write one, so regenerating the role map by its documented usage line
    produced a file the extractor raised a KeyError on. The split itself is the
    one ligand_roles already derives from the bond graph, reused here rather
    than restated so the two cannot drift apart.

    The heavy-atom copy is what gets split, because an explicit hydrogen is
    acyclic and would otherwise join its parent's component and be returned as
    a tail atom. RemoveHs keeps the surviving atoms in their relative order, so
    atom i of the copy is heavy[i] of the original.

    Args:
        mol: Ligand molecule, with or without explicit hydrogens.

    Returns:
        Map from atom index to "nucleus" or "tail".

    Raises:
        ValueError: Propagated from side_chain_sdf_indices when the molecule has
            no acyclic component joined to the ring system by a carbon-carbon
            bond, so the split is undefined for it.
    """
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() != "H"]
    tail = {heavy[i] for i in side_chain_sdf_indices(Chem.RemoveHs(mol))}
    return {a.GetIdx(): ("tail" if a.GetIdx() in tail else "nucleus")
            for a in mol.GetAtoms()}


def graph_from_sdf(mol: Chem.Mol) -> nx.Graph:
    """Builds a heavy-atom graph from an RDKit molecule.

    Args:
        mol: Ligand molecule.
    """
    g = nx.Graph()
    for a in mol.GetAtoms():
        g.add_node(a.GetIdx(), el=a.GetSymbol())
    for b in mol.GetBonds():
        g.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    return g


def graph_from_itp(path: str) -> nx.Graph:
    """Builds the heavy-atom graph in simulation atom order from a GROMACS topology.

    Hydrogens are dropped and the remaining atoms are renumbered by their order
    among heavy atoms, which is the ordinal the trajectory analysis uses.

    Args:
        path: Ligand .itp file.

    Returns:
        Graph whose nodes are heavy-atom ordinals, with an "el" element attribute.
    """
    el, bonds, sec = {}, [], None
    for line in open(path):
        line = line.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            sec = line.strip("[] ").strip()
            continue
        f = line.split()
        if sec == "atoms" and len(f) >= 5:
            el[int(f[0])] = f[4]
        elif sec == "bonds" and len(f) >= 2:
            bonds.append((int(f[0]), int(f[1])))
    heavy = [i for i in sorted(el) if el[i] != "H"]
    order = {i: k for k, i in enumerate(heavy)}
    g = nx.Graph()
    for i in heavy:
        g.add_node(order[i], el=el[i])
    for i, j in bonds:
        if i in order and j in order:
            g.add_edge(order[i], order[j])
    return g


def main():
    """Writes the role map for every ligand that has an SDF."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(HERE, "role_map.json"))
    a = p.parse_args()

    mols = {k: Chem.MolFromMolFile(os.path.join(ROOT, v[0]), removeHs=False) for k, v in LIGANDS.items()}
    mcs = rdFMCS.FindMCS(list(mols.values()), ringMatchesRingOnly=True, completeRingsOnly=True, timeout=60)
    core = Chem.MolFromSmarts(mcs.smartsString)
    print("MCS atoms", mcs.numAtoms, mcs.smartsString)

    out = {"mcs_smarts": mcs.smartsString, "ligands": {}}
    for key, (sdf, itp) in LIGANDS.items():
        mol = mols[key]
        match = mol.GetSubstructMatch(core)                 # core atom i of the MCS -> ligand atom index
        pos_of = {at: i for i, at in enumerate(match)}      # ligand atom -> shared scaffold position
        grp = group_ids(mol)
        reg = regions(mol)
        rec = {}
        for at in mol.GetAtoms():
            i = at.GetIdx()
            if i in pos_of:
                pos = f"P{pos_of[i]}"
            else:
                # A substituent takes the position of the nearest scaffold atom it hangs off.
                seen, front, pos = {i}, [i], "tail"
                while front:
                    nxt = []
                    for u in front:
                        for v in [x.GetIdx() for x in mol.GetAtomWithIdx(u).GetNeighbors()]:
                            if v in pos_of:
                                pos, front = f"P{pos_of[v]}", []
                                break
                            if v not in seen:
                                seen.add(v)
                                nxt.append(v)
                        else:
                            continue
                        break
                    else:
                        front = nxt
                        continue
                    break
            rec[i] = dict(role=atom_role(at), position=pos, group=grp[i],
                          element=at.GetSymbol(), region=reg[i])
        entry = {"sdf": sdf, "by_sdf_index": rec}
        if itp:
            gi, gs = graph_from_itp(os.path.join(ROOT, itp)), graph_from_sdf(mol)
            gm = GraphMatcher(gi, gs, node_match=categorical_node_match("el", None))
            assert gm.is_isomorphic(), f"{key}: topology and SDF graphs differ"
            # ordinal in the trajectory (heavy atoms only) -> SDF atom index
            entry["by_ordinal"] = {str(o): rec[s] for o, s in gm.mapping.items()}
        out["ligands"][key] = entry
    json.dump(out, open(a.out, "w"), indent=1)
    for key, e in out["ligands"].items():
        r = e.get("by_ordinal", e["by_sdf_index"])
        pol = {k: v for k, v in r.items() if v["role"] != "carbon"}
        print(f"\n{key}: {len(r)} heavy atoms, {len(pol)} polar")
        for k, v in sorted(pol.items(), key=lambda z: z[1]["position"]):
            print(f"   idx {k:>3}  {v['element']}  role={v['role']:<9} position={v['position']:<5} group={v['group']}")


if __name__ == "__main__":
    main()
