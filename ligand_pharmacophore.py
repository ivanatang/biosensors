#!/usr/bin/env python3
"""Types a ligand's heavy atoms by what they can do, not by where they sit.

The feature pipeline's ligand-side vocabulary is bile-acid anatomy: atoms are
"nucleus" or "tail" (ligand_roles) and roles are hydroxyl, anionic, ester,
amide_N or carbon (build_role_map.atom_role). Both break outside a steroid
series. The nucleus/tail split assumes one fused ring system with one acyclic
side chain, and praziquantel has two ring systems and no side chain. The role
vocabulary has no halogen or aromatic category, so all four iodines of
tetraiodothyroacetic acid and both nitrogens of praziquantel fall through to
"other" and are invisible to every role-based feature.

This module types atoms by interaction capability instead, which is defined for
any molecule and means the same thing across scaffolds: "residue 122 contacts an
aromatic atom" is as well posed for a diaryl ether as for a steroid, where
"residue 122 contacts the tail" is not.

Typing is read off the SDF, which carries bond orders and formal charges, rather
than off the simulation topology, which carries neither: a bare element-plus-
connectivity graph cannot separate a carbonyl oxygen from a hydroxyl. Ordinals
in a trajectory are recovered from the SDF by the graph isomorphism route that
ligand_roles and role_features already use, so atom order never matters.

An atom may carry several types, which is the point. A carboxylate oxygen is
both an anion and an acceptor; an aromatic carbon bearing an iodine is both
aromatic and (through its halogen) part of a sigma-hole donor. Types describe
capability, and capabilities overlap.

It also supplies the end split that replaces nucleus/tail. Pharmacophore type
alone cannot do that job: LCA's 3-hydroxyl and its carboxylate sit at opposite
ends and are both polar, so a polar/apolar contrast destroys the very
discrimination core_tail_delta provides, and an acceptor/donor contrast is
fully degenerate for LCA-3-S, which is sulfated and has no donor at all. The
split here is topological instead, from the molecular graph, so it needs
neither a scaffold nor a type vocabulary and is defined for any connected
molecule.

Usage:
    from ligand_pharmacophore import pharmacophore_types, end_split, PHARM_TYPES
    types = pharmacophore_types(Chem.MolFromMolFile("ligand.sdf"))
"""
import collections

from rdkit import Chem

# Ordered so feature columns come out in a stable order across ligands and runs.
PHARM_TYPES = ("anion", "cation", "hbd", "hba", "halogen", "aromatic", "hydrophobe")

# One SMARTS per type, matched on heavy atoms. Each is written to put the type on
# the atom that carries the capability, which is why several use a recursive
# environment: the sigma hole belongs to the halogen, not to the carbon it hangs
# off, and the negative charge of a carboxylate is delocalised over both oxygens
# whichever one RDKit happens to have drawn it on.
_SMARTS = {
    # Terminal oxygens and sulfurs of a formally charged group. The second and
    # third branches catch the resonance partner that carries no formal charge,
    # so a carboxylate, sulfate or phosphate contributes all of its oxygens
    # rather than only the one the SDF drew the minus sign on.
    "anion": "[$([O,S;-]),"
             "$([OX1]=[CX3][OX1-]),$([OX1]=[SX4][OX1-]),$([OX1]=[PX4][OX1-]),"
             "$([OX1]~[SX4](~[OX1])~[OX1-]),$([OX1]~[PX4](~[OX1])~[OX1-])]",
    # Protonated amines and the whole guanidinium, which is where an arginine
    # mimic or a basic drug would carry its charge.
    "cation": "[$([NX4+]),$([NX3+]),$([nX3+]),"
              "$([NX3][CX3](=[NX2])[NX3]),$([NX2]=[CX3]([NX3])[NX3])]",
    # Donors: an O, N or S carrying at least one hydrogen. includeNeighbors is
    # implicit in the H1/H2/H3 primitives, so this is correct whether the SDF
    # was written with explicit or implicit hydrogens, unlike the GetTotalNumHs
    # test this module deliberately avoids.
    "hbd": "[$([O;H1,H2]),$([S;H1]),$([N;H1,H2,H3])]",
    # Acceptors: carbonyl, sulfonyl and phosphoryl oxygens, ethers and esters,
    # hydroxyls (which both donate and accept), and pyridine-type nitrogens.
    # Amide nitrogen is excluded: its lone pair is delocalised into the
    # carbonyl and it is a poor acceptor in practice.
    "hba": "[$([OX1]=[#6,#7,#15,#16]),$([OX2;!$([OX2][#6]=[OX1])]),$([O;H1]),"
           "$([nX2]),$([NX1]#[#6]),$([NX2]=[#6;!$([#6][NX3])])]",
    # Halogen-bond donors. F is excluded: it has no sigma hole worth modelling.
    # The strength ordering is I > Br > Cl, which this type does not express;
    # a later refinement could weight them.
    "halogen": "[Cl,Br,I;X1][#6]",
    "aromatic": "[a]",
    # Apolar carbon and thioether sulfur: carbon not double bonded to a
    # heteroatom and not bonded to O or N. This is the greasy surface that
    # packs against the pocket's hydrophobic lining.
    "hydrophobe": "[$([C;!$(C=[O,N,S]);!$(C[O,N])]),$([S;X2][#6])]",
}

# Types whose contact with the protein is polar in character. Used to build the
# polar-minus-apolar contrast that replaces the core-minus-tail one: a steroid's
# "which end faces this residue" becomes "which face faces this residue", which
# survives a scaffold change.
POLAR_TYPES = ("anion", "cation", "hbd", "hba")
APOLAR_TYPES = ("hydrophobe", "aromatic", "halogen")

_COMPILED = None


def _patterns() -> dict:
    """Compiles the SMARTS once, on first use.

    Returns:
        Map from type name to a compiled RDKit query molecule.

    Raises:
        RuntimeError: If a SMARTS in this module fails to compile, which would
            otherwise silently type zero atoms for that category.
    """
    global _COMPILED
    if _COMPILED is None:
        out = {}
        for k, s in _SMARTS.items():
            q = Chem.MolFromSmarts(s)
            if q is None:
                raise RuntimeError(f"pharmacophore SMARTS for {k!r} does not compile")
            out[k] = q
        _COMPILED = out
    return _COMPILED


def pharmacophore_types(mol: Chem.Mol) -> dict:
    """Assigns each heavy atom the set of pharmacophore types it can act as.

    The halogen pattern matches a halogen-carbon pair, so only the halogen
    itself is typed; every other pattern is single atom and types its match.

    Args:
        mol: Ligand molecule with bond orders and formal charges, i.e. read from
            an SDF or built from SMILES, not inferred from a topology graph.

    Returns:
        Map from heavy-atom index to a frozenset of names drawn from
        PHARM_TYPES. Hydrogens are omitted. An atom with no capability, such as
        a carbonyl carbon, maps to an empty set rather than being absent.
    """
    pats = _patterns()
    hit = {a.GetIdx(): set() for a in mol.GetAtoms() if a.GetSymbol() != "H"}
    for name, q in pats.items():
        for match in mol.GetSubstructMatches(q):
            # The halogen query is two atoms; the capability is the first.
            idx = match[0]
            if idx in hit:
                hit[idx].add(name)
    return {i: frozenset(v) for i, v in hit.items()}


def region_mask(types: dict, region: str) -> set:
    """Selects the atom indices belonging to one named ligand region.

    Args:
        types: Output of pharmacophore_types.
        region: "polar", "apolar", "whole", or any single name in PHARM_TYPES.

    Returns:
        Set of atom indices in that region.

    Raises:
        ValueError: If region is not a recognised name, so a typo selects
            nothing rather than silently producing an empty region.
    """
    if region == "whole":
        return set(types)
    if region == "polar":
        want = set(POLAR_TYPES)
    elif region == "apolar":
        want = set(APOLAR_TYPES)
    elif region in PHARM_TYPES:
        want = {region}
    else:
        raise ValueError(
            f"unknown ligand region {region!r}; expected whole, polar, apolar "
            f"or one of {PHARM_TYPES}")
    return {i for i, t in types.items() if t & want}


def summary(mol: Chem.Mol) -> dict:
    """Counts heavy atoms per type, for logging and for the audit script.

    Args:
        mol: Ligand molecule.

    Returns:
        Map from type name to atom count, plus "untyped" and "heavy".
    """
    t = pharmacophore_types(mol)
    out = {k: sum(1 for v in t.values() if k in v) for k in PHARM_TYPES}
    out["untyped"] = sum(1 for v in t.values() if not v)
    out["heavy"] = len(t)
    return out


def _hop_distances(adj: dict, start: int) -> dict:
    """Breadth-first shortest-path lengths in bonds from one atom.

    Args:
        adj: Heavy-atom adjacency, index to list of neighbour indices.
        start: Atom to measure from.

    Returns:
        Map from atom index to bond count, omitting unreachable atoms.
    """
    d = {start: 0}
    q = collections.deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in d:
                d[v] = d[u] + 1
                q.append(v)
    return d


def end_split(mol: Chem.Mol, types: dict = None) -> dict:
    """Splits a ligand into two ends along its longest chain of bonds.

    This is the ligand-agnostic replacement for ligand_roles' nucleus/tail
    split. The two ends are the endpoints of the graph diameter, the most
    separated pair of heavy atoms measured in bonds, and every atom joins
    whichever endpoint it is nearer to. Nothing here refers to a ring system, a
    side chain or a scaffold, so praziquantel (two separate ring systems, no
    side chain) and tetraiodothyroacetic acid (a diaryl ether) split as readily
    as a steroid does. The split is topological, so it is identical in every
    frame and in every prediction batch whatever the atom ordering.

    The sign convention is chemical, because an arbitrary one would make the
    feature mean different things in different arms: end "A" is the end holding
    more anionic atoms, with ties broken by acceptor count, then donor count,
    then lowest atom index. Note what that implies across the training pair: for
    LCA the anionic end is the C24 carboxylate, which is the C17 side chain, and
    for LCA-3-S it is the 3-sulfate, which is on the ring nucleus. The two
    ligands therefore put opposite anatomical ends in A. That is deliberate.
    "The more anionic end" carries the same chemical meaning in both, and in
    CDCA, PZQ and TETRAC, where "the end the steroid numbering calls C17" does
    not exist at all.

    Args:
        mol: Ligand molecule with bond orders and formal charges.
        types: Output of pharmacophore_types, computed if not supplied.

    Returns:
        Map from heavy-atom index to "A" or "B".

    Raises:
        ValueError: If the heavy-atom graph is disconnected, which would make a
            diameter ill defined; a ligand should never be.
    """
    if types is None:
        types = pharmacophore_types(mol)
    heavy = sorted(types)
    # Ties are broken by canonical rank, never by atom index. An index-based
    # tie-break reintroduces exactly the atom-order dependence this split exists
    # to remove: GLCA, whose glycine conjugate gives the graph two equally far
    # endpoints, returned a different answer from a renumbered copy of itself
    # until this was canonical. breakTies=True makes the ranking a total order.
    rank = dict(zip(range(mol.GetNumAtoms()),
                    Chem.CanonicalRankAtoms(mol, breakTies=True)))
    pos = {a: rank[a] for a in heavy}
    adj = {a: [] for a in heavy}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in adj and j in adj:
            adj[i].append(j)
            adj[j].append(i)
    if len(_hop_distances(adj, heavy[0])) != len(heavy):
        raise ValueError("ligand heavy-atom graph is disconnected; "
                         "an end split is undefined for it")

    # Double sweep: the atom farthest from any start is a diameter endpoint, and
    # the atom farthest from that one is the other. Exact on a tree and, on the
    # fused rings here, agrees with the all-pairs diameter; ties are resolved by
    # lowest index so the answer never depends on iteration order.
    def farthest(src):
        d = _hop_distances(adj, src)
        return min((a for a in heavy if d[a] == max(d.values())), key=pos.get), d

    # The sweep must start from a canonical atom, not from the lowest index.
    # A double sweep is exact on a tree but not on a cyclic graph, so on these
    # fused-ring ligands the endpoint it finds depends on where it starts, and
    # starting at heavy[0] made the partition change under renumbering.
    u, _ = farthest(min(heavy, key=lambda a: pos[a]))
    v, du = farthest(u)
    _, dv = farthest(v)

    side = {}
    for a in heavy:
        # A tie goes to u's side, which only moves atoms equidistant from both
        # ends and so cannot change which end a terminal group lands in.
        side[a] = "u" if du[a] <= dv[a] else "v"

    def score(tag):
        grp = [a for a in heavy if side[a] == tag]
        return (sum("anion" in types[a] for a in grp),
                sum("hba" in types[a] for a in grp),
                sum("hbd" in types[a] for a in grp),
                -min(pos[a] for a in grp))

    tag_a = "u" if score("u") >= score("v") else "v"
    return {a: ("A" if side[a] == tag_a else "B") for a in heavy}
