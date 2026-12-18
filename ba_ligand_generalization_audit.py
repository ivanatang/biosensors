#!/usr/bin/env python3
"""Audits which ligand-side assumptions the feature pipeline makes, per ligand.

The model was trained on two bile acids. Three targets are now in view: CDCA
(another bile acid), praziquantel (PZQ, a neutral fused-ring drug) and
tetraiodothyroacetic acid (TETRAC, an iodinated diaryl ether). This script
asks, for each one, which of the pipeline's ligand-side requirements it meets,
so a feature family is classified as transferable or blocked by measurement
rather than by inspection of its name.

Each check targets one concrete requirement in the code:

    nucleus/tail   ligand_roles.side_chain_sdf_indices needs the largest
                   acyclic component joined to a single fused ring system by a
                   carbon-carbon bond. Reported with the ring-system count,
                   because the function cannot tell two separate ring systems
                   from one and silently returns a linker as the "tail".
    MCS position   build_role_map indexes every atom into the maximum common
                   substructure of the ligands supplied, so "position" only
                   means anything inside a chemical series. The MCS is
                   recomputed with each candidate added to show what survives.
    role vocab     build_role_map.atom_role classifies an atom as hydroxyl,
                   anionic, ester, amide_N, carbon or other. Atoms falling to
                   "other" are invisible to every role-based feature.
    carboxylate    salt_bridge_analysis.find_carboxylate requires exactly one
                   deprotonated carboxylate and raises otherwise.
    contact cutoff dw_pocket and core_tail_delta use a flat 4 A heavy-atom
                   cutoff. The slack that leaves over van der Waals contact is
                   element dependent, so a heavy halogen is held to a tighter
                   effective criterion than a carbon.

Protonation matters to two of these: a carboxylic acid drawn neutral fails the
carboxylate check that the same molecule passes when drawn as the carboxylate
it is at pH 7.4, so every candidate is given in its simulation-ready form.

Usage:
    python ba_ligand_generalization_audit.py
"""
import collections
import os
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFMCS
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem import rdMolDescriptors as rd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "role_features_test"))
from build_role_map import atom_role
from ligand_roles import side_chain_sdf_indices

RDLogger.DisableLog("rdApp.*")

# Ligands the model was trained on, read from the SDFs the pipeline itself uses.
TRAINED = {
    "LCAM": "binders/lca_001_binder/ligand_lca001.sdf",
    "LCA3S": "binders/lca3s_001_binder/ligand_lca3s001.sdf",
}
# Prospective targets. CDCA and GLCA have SDFs already; PZQ and TETRAC do not,
# so they are given as SMILES in the protonation state a pH 7.4 simulation
# would use. PZQ is chiral at C11b and sold as the racemate, so an enantiomer
# has to be chosen before it can be parameterized at all; (R) is used here
# only to make the structure well defined, not as a claim about which to run.
TARGET_SDF = {
    "CDCA": "binders/cdca_001_binder/ligand_cdca001.sdf",
    "GLCA": "binders/glca_001_binder/ligand_glca001.sdf",
}
TARGET_SMILES = {
    "PZQ": "O=C1CN(C(=O)C2CCCCC2)C[C@H]3c4ccccc4CCN13",
    "TETRAC": "[O-]C(=O)Cc1cc(I)c(Oc2cc(I)c(O)c(I)c2)c(I)c1",
}
# Published molecular formulae, used to verify the hand-written SMILES rather
# than trusting them. A transposed ring closure usually changes the formula.
FORMULA = {"PZQ": "C19H24N2O2", "TETRAC": "C14H7I4O4-"}

ORDER = ["LCAM", "LCA3S", "CDCA", "GLCA", "TETRAC", "PZQ"]


def load() -> dict:
    """Loads every ligand, verifying the SMILES-defined ones by formula.

    Returns:
        Map from ligand key to an RDKit molecule with implicit hydrogens, which
        is how the repo's SDFs are written and what atom_role expects.

    Raises:
        SystemExit: If a SMILES fails to parse or its formula disagrees with
            the published one, which would make every downstream count wrong.
    """
    mols = {}
    for k, p in {**TRAINED, **TARGET_SDF}.items():
        m = Chem.MolFromMolFile(p, removeHs=True)
        if m is None:
            raise SystemExit(f"{k}: could not read {p}")
        mols[k] = m
    for k, smi in TARGET_SMILES.items():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise SystemExit(f"{k}: SMILES does not parse")
        got = rd.CalcMolFormula(m)
        if got != FORMULA[k]:
            raise SystemExit(f"{k}: formula {got} != published {FORMULA[k]}")
        mols[k] = m
    return mols


def ring_systems(m) -> int:
    """Counts connected ring systems, which the nucleus/tail split assumes is one.

    Args:
        m: RDKit molecule.

    Returns:
        Number of connected components among ring atoms.
    """
    ring = {a.GetIdx() for a in m.GetAtoms() if a.IsInRing()}
    seen, n = set(), 0
    for start in ring:
        if start in seen:
            continue
        n += 1
        stack = [start]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            stack += [x.GetIdx() for x in m.GetAtomWithIdx(i).GetNeighbors()
                      if x.GetIdx() in ring and x.GetIdx() not in seen]
    return n


def n_carboxylates(m) -> int:
    """Counts groups matching find_carboxylate's structural signature.

    Mirrors salt_bridge_analysis.find_carboxylate: a carbon carrying exactly two
    terminal oxygens with no hydrogens. The partial-charge test that function
    also applies cannot be reproduced without a topology, so this is an upper
    bound on what it would accept.

    Args:
        m: RDKit molecule.

    Returns:
        Number of candidate carboxylate carbons.
    """
    n = 0
    for a in m.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        term = [x for x in a.GetNeighbors() if x.GetSymbol() == "O"
                and x.GetDegree() == 1 and x.GetTotalNumHs() == 0]
        if len(term) == 2:
            n += 1
    return n


def main():
    """Prints the per-ligand audit."""
    mols = load()
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    fp = {k: gen.GetFingerprint(m) for k, m in mols.items()}

    print("=" * 78)
    print("1. Chemical distance from the two TRAINED ligands (Morgan r=2 Tanimoto)")
    print("=" * 78)
    print(f"  {'ligand':8} {'vs LCAM':>9} {'vs LCA3S':>9} {'nearest':>9}")
    for k in ORDER[2:]:
        a = DataStructs.TanimotoSimilarity(fp[k], fp["LCAM"])
        b = DataStructs.TanimotoSimilarity(fp[k], fp["LCA3S"])
        print(f"  {k:8} {a:9.3f} {b:9.3f} {max(a, b):9.3f}")

    print("\n" + "=" * 78)
    print("2. Property space")
    print("=" * 78)
    cols = ("ligand", "heavy", "MW", "charge", "HBD", "HBA", "aromR", "alipR",
            "ringSys", "TPSA", "cLogP", "fCsp3")
    print("  " + " ".join(f"{c:>8}" for c in cols))
    for k in ORDER:
        m = mols[k]
        row = (k, m.GetNumHeavyAtoms(), f"{Descriptors.MolWt(m):.0f}",
               f"{Chem.GetFormalCharge(m):+d}", rd.CalcNumHBD(m), rd.CalcNumHBA(m),
               rd.CalcNumAromaticRings(m), rd.CalcNumAliphaticRings(m),
               ring_systems(m), f"{rd.CalcTPSA(m):.0f}",
               f"{Descriptors.MolLogP(m):.2f}", f"{rd.CalcFractionCSP3(m):.2f}")
        print("  " + " ".join(f"{str(v):>8}" for v in row))
    print("  elements:")
    for k in ORDER:
        print(f"    {k:8} {sorted({a.GetSymbol() for a in mols[k].GetAtoms()})}")

    print("\n" + "=" * 78)
    print("3. nucleus/tail split (core_tail_delta, 36 features)")
    print("=" * 78)
    for k in ORDER:
        m = mols[k]
        try:
            tail = side_chain_sdf_indices(m)
            els = collections.Counter(m.GetAtomWithIdx(i).GetSymbol() for i in tail)
            res = f"tail = {len(tail):2} atoms {dict(els)}"
        except ValueError as e:
            res = f"ValueError: {str(e)[:50]}"
        flag = "" if ring_systems(m) == 1 else "   <- NOT one ring system"
        print(f"  {k:8} ringSys={ring_systems(m)}  {res}{flag}")

    print("\n" + "=" * 78)
    print("4. MCS scaffold, which role_bridge's 'position' indexes into")
    print("=" * 78)
    opts = dict(ringMatchesRingOnly=True, completeRingsOnly=True, timeout=60)
    base = ["LCAM", "LCA3S", "CDCA", "GLCA"]
    for extra in ([], ["TETRAC"], ["PZQ"], ["PZQ", "TETRAC"]):
        keys = base + extra
        r = rdFMCS.FindMCS([mols[k] for k in keys], **opts)
        lbl = "bile acids only" if not extra else "bile acids + " + "+".join(extra)
        print(f"  {lbl:32} MCS = {r.numAtoms:2} atoms")

    print("\n" + "=" * 78)
    print("5. atom_role vocabulary coverage")
    print("=" * 78)
    for k in ORDER:
        c = collections.Counter(atom_role(a) for a in mols[k].GetAtoms())
        oth = collections.Counter(a.GetSymbol() for a in mols[k].GetAtoms()
                                  if atom_role(a) == "other")
        print(f"  {k:8} {dict(c)}")
        if oth:
            print(f"  {'':8} invisible ('other'): {dict(oth)}")

    print("\n" + "=" * 78)
    print("6. salt_bridge requirement: exactly one deprotonated carboxylate")
    print("=" * 78)
    for k in ORDER:
        n = n_carboxylates(mols[k])
        print(f"  {k:8} found {n} -> {'OK' if n == 1 else 'find_carboxylate RAISES'}")

    print("\n" + "=" * 78)
    print("7. Slack left by the flat 4.0 A heavy-atom contact cutoff")
    print("=" * 78)
    pt = Chem.GetPeriodicTable()
    print(f"  {'ligand atom':12} {'vs C':>7} {'vs N':>7} {'vs O':>7}   (A beyond vdW contact)")
    for lx in ("C", "N", "O", "S", "I"):
        vals = [4.0 - (pt.GetRvdw(lx) + pt.GetRvdw(px)) for px in ("C", "N", "O")]
        print(f"  {lx:12}" + "".join(f"{v:7.2f}" for v in vals))


if __name__ == "__main__":
    main()
