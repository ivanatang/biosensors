#!/usr/bin/env python3
"""Routes a target ligand to the bile-acid-specific or the ligand-agnostic features.

Two feature sets now exist for the same 105 columns. The bile-acid-specific set
transfers better inside the bile acid series (cross-ligand mean AUC 0.770
against 0.694, ba_cross_ligand_v2.csv) because its nucleus/tail split means the
same thing for every steroid with a C24 side chain. It cannot be computed at
all for a ligand outside that series: only 62 of its 105 columns exist for PZQ
and 65 for TETRAC. The protein-anchored set computes for every ligand tested
but gives up that series-wide consistency.

So the choice is not a preference, it is a property of the target, and this
module decides it from the target's structure. The decision has two gates,
applied in this order:

  1. Computability. Each bile-acid-specific family has a structural
     prerequisite (below). A target failing any of them cannot use the
     specialist set, whatever its similarity. This gate is hard: a NaN column
     is not a modelling choice.

  2. Similarity. A target can satisfy every prerequisite and still be nothing
     like a bile acid, in which case the split is computable but its meaning no
     longer corresponds to the trained one. Abscisic acid, PYR1's own native
     ligand, is the clearest case: one ring system, one carboxylate, an acyclic
     side chain, and a Morgan Tanimoto near 0.05 to either trained ligand. The
     prerequisites would wave it through. This gate stops it.

The similarity floor cannot be calibrated from performance here, because two
trained ligands give exactly one cross-ligand pair. It is set to 0.40, which
sits in the empty space between the bile acids (0.60 and above) and everything
else measured (0.13 and below); see the printed table. Treat it as a boundary
drawn through a gap, not as a fitted threshold, and revisit it once a third
ligand has labels.

Prerequisites, one per bile-acid-specific family:

    core_tail_delta (36)  exactly one connected ring system, and a largest
                          acyclic side chain that side_chain_sdf_indices can
                          find, since the 18 delta columns are core minus tail.
    salt_bridge      (3)  exactly one deprotonated carboxylate, which the
                          occupancy columns are defined against.
    role_bridge      (4)  a nucleus that the bile acid MCS scaffold covers, so
                          a position index means the same atom it did in
                          training.

Usage:
    python ba_feature_router.py
"""
import argparse
import os
import sys

from rdkit import Chem, RDLogger
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem import rdMolDescriptors as rd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_ligand_generalization_audit import load as load_reference_ligands
from ba_ligand_generalization_audit import ring_systems
from ligand_roles import load_role_map, side_chain_sdf_indices

RDLogger.DisableLog("rdApp.*")

TRAINED_KEYS = ["LCAM", "LCA3S"]
SIMILARITY_FLOOR = 0.40

# Probes exist to test the router, not to be screened. Each is chosen to make a
# specific gate fire, so a change that silently disables a gate shows up here
# rather than on a real target. ABA is PYR1's native ligand and is the reason
# the similarity gate exists at all.
PROBES = {
    "ABA (native)": "CC1=CC(=O)CC(C)(C)[C@@]1(O)/C=C/C(C)=C/C(=O)[O-]",
    "ibuprofen": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)[O-]",
    "progesterone": "CC(=O)[C@H]1CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3CC[C@]12C",
}


def max_similarity(mol, trained_fp, gen) -> tuple:
    """Finds the closest trained ligand by Morgan Tanimoto.

    Args:
        mol: Candidate molecule.
        trained_fp: Map from trained ligand key to its fingerprint.
        gen: Fingerprint generator, shared so every molecule is encoded alike.

    Returns:
        tuple: (best similarity, key of the closest trained ligand).
    """
    fp = gen.GetFingerprint(mol)
    sims = {k: DataStructs.TanimotoSimilarity(fp, v) for k, v in trained_fp.items()}
    best = max(sims, key=sims.get)
    return sims[best], best


def check_prerequisites(mol, scaffold) -> dict:
    """Tests each bile-acid-specific family's structural prerequisite.

    Args:
        mol: Candidate molecule.
        scaffold: MCS query molecule from the trained bile acids, or None to
            skip the role_bridge check.

    Returns:
        Map from family name to None when satisfied, or a short reason string
        naming what is missing.
    """
    out = {}

    nrs = ring_systems(mol)
    if nrs != 1:
        out["core_tail_delta"] = f"{nrs} ring systems, needs exactly 1"
    else:
        try:
            tail = side_chain_sdf_indices(mol)
            out["core_tail_delta"] = None if tail else "no acyclic side chain"
        except ValueError as e:
            out["core_tail_delta"] = str(e)[:44]

    n_coo = len(mol.GetSubstructMatches(
        Chem.MolFromSmarts("[CX3](=O)[OX1H0-]")))
    out["salt_bridge"] = (None if n_coo == 1 else
                          f"{n_coo} deprotonated carboxylates, needs 1")

    if scaffold is None:
        out["role_bridge"] = "no scaffold available"
    else:
        out["role_bridge"] = (None if mol.HasSubstructMatch(scaffold)
                              else "nucleus not covered by the bile acid MCS")
    return out


def route(mol, trained_fp, gen, scaffold, floor: float = SIMILARITY_FLOOR) -> dict:
    """Chooses the feature set for one target ligand.

    Args:
        mol: Candidate molecule.
        trained_fp: Map from trained ligand key to fingerprint.
        gen: Shared fingerprint generator.
        scaffold: MCS query molecule from the trained bile acids.
        floor: Minimum Morgan Tanimoto to a trained ligand for the specialist
            set. Defaults to SIMILARITY_FLOOR.

    Returns:
        Map with keys 'feature_set' ('bile_acid_specific' or
        'protein_anchored'), 'similarity', 'nearest', 'blocked' (the families
        whose prerequisites failed) and 'reason'.
    """
    sim, near = max_similarity(mol, trained_fp, gen)
    pre = check_prerequisites(mol, scaffold)
    blocked = {k: v for k, v in pre.items() if v is not None}

    if blocked:
        reason = "cannot compute " + ", ".join(sorted(blocked))
    elif sim < floor:
        reason = f"computable but Tanimoto {sim:.3f} < {floor:.2f}"
    else:
        reason = f"Tanimoto {sim:.3f} to {near}, all families computable"
    return {"feature_set": ("protein_anchored" if (blocked or sim < floor)
                            else "bile_acid_specific"),
            "similarity": sim, "nearest": near, "blocked": blocked,
            "reason": reason}


def route_per_family(mol, trained_fp, gen, scaffold,
                     floor: float = SIMILARITY_FLOOR) -> dict:
    """Chooses a feature set one family at a time instead of all or nothing.

    Whole-set routing throws away a computable specialist family because a
    sibling failed. TETRAC is the case in point: its single deprotonated
    carboxylate makes salt_bridge perfectly well defined, yet whole-set routing
    discards it because the nucleus/tail split is not. Per-family routing keeps
    each specialist family the target can support and substitutes the
    replacement for the rest, at the same 105 columns either way.

    This is where the similarity gate earns its place. Whole-set routing never
    reaches the gate, because matching the 26-atom steroid scaffold already
    implies a high Tanimoto, so computability decides everything. Per-family
    routing does reach it: abscisic acid can compute core_tail_delta and
    salt_bridge while matching nothing about a bile acid, and only the floor
    stops a nucleus/tail split whose trained meaning does not carry over.

    Untested on a mixed target. No ligand in hand needs a mixed set, so this
    reduces to route() for every bile acid and has no evaluation behind it for
    anything else. It is here as the defined behaviour for a target that lands
    between the two sets, not as a validated recommendation.

    Args:
        mol: Candidate molecule.
        trained_fp: Map from trained ligand key to fingerprint.
        gen: Shared fingerprint generator.
        scaffold: MCS query molecule from the role map.
        floor: Minimum Morgan Tanimoto for any specialist family. Defaults to
            SIMILARITY_FLOOR.

    Returns:
        Map from specialist family name to the set providing it, plus
        'similarity' and 'n_specialist'.
    """
    sim, _ = max_similarity(mol, trained_fp, gen)
    pre = check_prerequisites(mol, scaffold)
    out = {}
    for fam, miss in pre.items():
        if sim < floor:
            out[fam] = "replacement (below similarity floor)"
        elif miss is None:
            out[fam] = "specialist"
        else:
            out[fam] = f"replacement ({miss})"
    out["similarity"] = sim
    out["n_specialist"] = sum(1 for k, v in out.items()
                              if k in pre and v == "specialist")
    return out


def bile_acid_scaffold():
    """Loads the scaffold that role_bridge's position indices are defined on.

    This is role_map.json's own mcs_smarts, not a freshly computed MCS. The
    production map was built across all four mapped bile acids, so an MCS
    recomputed from the two trained ligands alone is stricter than what the
    features actually require: it pins the C24 carboxylate, which GLCA replaces
    with a glycine amide, and so rejects a bile acid the specialist features
    already handle.

    Returns:
        An RDKit query molecule.

    Raises:
        SystemExit: If the map holds no mcs_smarts, since the alternative is
            silently routing on a scaffold the features do not use.
    """
    smarts = load_role_map().get("mcs_smarts")
    if not smarts:
        raise SystemExit("role_map.json has no mcs_smarts")
    q = Chem.MolFromSmarts(smarts)
    if q is None:
        raise SystemExit("role_map.json mcs_smarts does not parse")
    return q


def parse_args():
    """Parses the command line.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--floor", type=float, default=SIMILARITY_FLOOR)
    p.add_argument("--smiles", nargs="*", default=[],
                   help="Extra targets as name=SMILES, routed alongside the "
                        "reference ligands.")
    return p.parse_args()


def main():
    """Routes every reference ligand and probe, printing the decision table."""
    a = parse_args()
    mols = load_reference_ligands()
    for spec in a.smiles:
        name, _, smi = spec.partition("=")
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise SystemExit(f"{name}: SMILES does not parse")
        mols[name] = m
    for name, smi in PROBES.items():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise SystemExit(f"{name}: probe SMILES does not parse")
        mols[name] = m

    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    trained_fp = {k: gen.GetFingerprint(mols[k]) for k in TRAINED_KEYS}
    scaffold = bile_acid_scaffold()
    print(f"bile acid MCS scaffold: "
          f"{scaffold.GetNumAtoms() if scaffold else 'unavailable'} atoms  "
          f"| similarity floor {a.floor:.2f}\n")

    hdr = f"  {'ligand':14} {'formula':14} {'Tc':>6} {'near':>6}  {'routed to':20} why"
    print(hdr)
    print("  " + "-" * (len(hdr) + 8))
    for name, m in mols.items():
        r = route(m, trained_fp, gen, scaffold, a.floor)
        tag = "specialist" if r["feature_set"] == "bile_acid_specific" else "generalist"
        print(f"  {name:14} {rd.CalcMolFormula(m):14} {r['similarity']:6.3f} "
              f"{r['nearest']:>6}  {tag:20} {r['reason']}")

    base = DataStructs.TanimotoSimilarity(trained_fp["LCAM"], trained_fp["LCA3S"])
    print(f"\n  the trained pair's own separation is Tanimoto {base:.3f}, and that")
    print(f"  pair's measured cross-ligand AUC is 0.770 (specialist) / 0.694")
    print(f"  (protein-anchored). A target closer than {base:.3f} to a trained")
    print("  ligand sits inside the regime those numbers were measured in.")
    for name, m in mols.items():
        if name in TRAINED_KEYS:
            continue
        sim, near = max_similarity(m, trained_fp, gen)
        tier = ("inside the rehearsed regime" if sim >= base else
                "computable, but further out than anything rehearsed"
                if sim >= a.floor else "outside: no measured number transfers")
        print(f"    {name:14} {sim:6.3f} to {near:<6} {tier}")

    print("\n  per-family prerequisites (blank = satisfied)")
    for name, m in mols.items():
        pre = check_prerequisites(m, scaffold)
        cells = " ".join(f"{k.split('_')[0]}:{'ok' if v is None else 'NO'}"
                         for k, v in pre.items())
        pf = route_per_family(m, trained_fp, gen, scaffold, a.floor)
        print(f"    {name:14} {cells}   per-family keeps "
              f"{pf['n_specialist']}/3 specialist")


if __name__ == "__main__":
    main()
