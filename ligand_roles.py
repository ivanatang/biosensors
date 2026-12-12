#!/usr/bin/env python3
"""Derives a ligand's core/tail heavy-atom split from chemistry, not atom order.

This replaces the hand-maintained LIGAND_PATTERNS table in ligand_regions.py,
which identified the C17 side chain by its 0-indexed ordinal positions in the
topology. That table needed a new entry for every ligand AND every Boltz-2
prediction batch, because the same molecule comes out in a different atom order
from different batches (the 228-arm BA set puts the C3 oxygen at ordinal 24, the
earlier test batch at ordinal 17). A sequence matching no stored pattern raised
rather than falling back, so a new ligand stopped the pipeline until someone
derived its ordinals by hand.

The split here is computed from the molecular graph instead:

    nucleus  the fused steroid ring system, the angular methyls, and the
             substituents bonded to the rings through a non-carbon atom
             (LCA's 3-hydroxyl, LCA-3-S's 3-sulfate ester).
    tail     the C17 side chain: the largest acyclic component attached to the
             ring system by a carbon-carbon bond, which for a conjugated bile
             acid extends through the amide into the conjugate (GLCA's glycine).

Only the ring perception and the bond graph are used, so the answer does not
depend on atom order and a ligand the pipeline has never seen needs no new code.

Verified value-preserving on the ligands the old table covered: for both LCAM
and LCA3S in the BA 228-arm set this returns exactly {0, 1, 2, 3, 4, 5, 6}, the
same ordinals LIGAND_PATTERNS hardcoded, so features rebuilt through this module
are numerically identical to those built before it. On CDCA it returns the same
7-atom side chain and on GLCA the 11-atom conjugated one, neither of which
needed an entry anywhere.

Usage:
    from ligand_roles import tail_ordinals
    tail = tail_ordinals(elements, bonds=topology_bonds, ligand_key="LCAM")
"""
import json
import os

ROLE_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "role_features_test", "role_map.json")

_CACHE = {}


def load_role_map(path: str = None) -> dict:
    """Loads and caches role_map.json.

    Args:
        path: Role map location. Defaults to role_features_test/role_map.json
            beside this module.

    Returns:
        The parsed role map, with an "mcs_smarts" key and a "ligands" key
        holding one entry per ligand.

    Raises:
        SystemExit: If the file is missing, since every caller needs it and a
            silent fallback to atom ordinals is what this module exists to remove.
    """
    p = path or ROLE_MAP_PATH
    if p not in _CACHE:
        if not os.path.exists(p):
            raise SystemExit(
                f"\nRole map not found at {p}. Rebuild it with "
                "role_features_test/build_role_map.py, which derives the shared "
                "bile-acid scaffold by RDKit MCS over the ligand SDFs.")
        with open(p) as fh:
            _CACHE[p] = json.load(fh)
    return _CACHE[p]


def side_chain_sdf_indices(mol) -> set:
    """Finds the C17 side-chain atoms of one bile acid in SDF index space.

    Args:
        mol: An RDKit molecule with explicit ring perception, heavy atoms only.

    Returns:
        SDF atom indices of the side chain.

    Raises:
        ValueError: If no acyclic component is attached to the ring system by a
            carbon-carbon bond, which means the molecule is not a steroid and
            the nucleus/tail split is undefined for it.
    """
    ring = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    acyclic = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in ring]
    aset = set(acyclic)

    seen, components = set(), []
    for start in acyclic:
        if start in seen:
            continue
        stack, comp = [start], []
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            comp.append(i)
            stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
                         if n.GetIdx() in aset)
        components.append(comp)

    def carbon_attached(comp):
        """True if this component joins the ring system by a carbon-carbon bond."""
        for i in comp:
            if mol.GetAtomWithIdx(i).GetSymbol() != "C":
                continue
            for n in mol.GetAtomWithIdx(i).GetNeighbors():
                if n.GetIdx() in ring and n.GetSymbol() == "C":
                    return True
        return False

    # The carbon-carbon test is what separates the side chain from the 3-position
    # substituent: LCA's hydroxyl and LCA-3-S's sulfate ester both hang off the
    # nucleus through an oxygen, so neither can be mistaken for the tail however
    # many atoms it has (the sulfate is 5, larger than either angular methyl).
    candidates = [c for c in components if carbon_attached(c)]
    if not candidates:
        raise ValueError(
            "No acyclic component is bonded to the ring system through a "
            "carbon-carbon bond, so this molecule has no bile-acid side chain.")
    return set(max(candidates, key=len))


def _entry(ligand_key: str, role_map: dict = None) -> dict:
    """Returns one ligand's role-map entry.

    Args:
        ligand_key: Ligand name in the role map.
        role_map: Parsed role map. Loaded from the default path when omitted.

    Returns:
        The entry dict for that ligand.

    Raises:
        SystemExit: If the ligand is absent, since guessing the split is exactly
            what this module exists to remove.
    """
    rmap = role_map or load_role_map()
    if ligand_key not in rmap["ligands"]:
        raise SystemExit(
            f"\n{ligand_key!r} is not in the role map (has "
            f"{sorted(rmap['ligands'])}). Add its SDF to "
            "role_features_test/build_role_map.py, rebuild the map, then run "
            "cache_role_map_graphs.py.")
    return rmap["ligands"][ligand_key]


def _ligand_graph(ligand_key: str, role_map: dict = None):
    """Returns a ligand's heavy-atom elements and bonds in SDF index space.

    Read from the role map, which cache_role_map_graphs.py bakes them into. The
    SDFs are in .gitignore and so are absent from the Alpine checkout, and the
    analysis scripts that need this otherwise require only mdtraj, so reading a
    structure file or importing RDKit here would break deployment.

    Args:
        ligand_key: Ligand name in the role map.
        role_map: Parsed role map. Loaded from the default path when omitted.

    Returns:
        tuple: (elements, bonds) with bonds as (i, j) SDF index pairs.

    Raises:
        SystemExit: If the cached graph is missing from the map.
    """
    entry = _entry(ligand_key, role_map)
    if "bonds" not in entry or "elements" not in entry:
        raise SystemExit(
            f"\nThe role map has no cached bond graph for {ligand_key}. Run "
            "cache_role_map_graphs.py where the ligand SDFs are available and "
            "commit the updated role_map.json.")
    return list(entry["elements"]), [tuple(b) for b in entry["bonds"]]


def side_chain_positions(ligand_key: str, role_map: dict = None) -> set:
    """Returns the shared-scaffold positions that make up a ligand's side chain.

    Positions are the role map's cross-ligand coordinate: an index into the
    MCS scaffold, with a substituent inheriting the position of the scaffold
    atom it hangs off. Working in position space rather than SDF index space is
    what lets one answer carry across ligands and atom orderings.

    Args:
        ligand_key: Ligand name in the role map, for example "LCAM" or "CDCA".
        role_map: Parsed role map. Loaded from the default path when omitted.

    Returns:
        The set of position labels belonging to the side chain.

    Raises:
        SystemExit: If the ligand is absent, or the map has no cached side chain.
    """
    entry = _entry(ligand_key, role_map)
    if "side_chain_positions" not in entry:
        raise SystemExit(
            f"\nThe role map has no cached side chain for {ligand_key}. Run "
            "cache_role_map_graphs.py where the ligand SDFs are available and "
            "commit the updated role_map.json.")
    return set(entry["side_chain_positions"])


def _ordinal_to_sdf(elements, bonds, ligand_key, rmap):
    """Maps trajectory heavy-atom ordinals onto SDF atom indices by graph match.

    Args:
        elements: Heavy-atom element symbols in topology order.
        bonds: Iterable of (i, j) ordinal pairs for bonds between heavy atoms.
        ligand_key: Ligand name in the role map.
        rmap: Parsed role map.

    Returns:
        dict: Ordinal to SDF atom index.

    Raises:
        ValueError: If the topology and SDF graphs are not isomorphic, which
            means the topology is not this ligand.
    """
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match

    sdf_elements, sdf_bonds = _ligand_graph(ligand_key, rmap)

    g_top = nx.Graph()
    for o, el in enumerate(elements):
        g_top.add_node(o, el=el)
    g_top.add_edges_from(bonds)

    g_sdf = nx.Graph()
    for i, el in enumerate(sdf_elements):
        g_sdf.add_node(i, el=el)
    g_sdf.add_edges_from(sdf_bonds)

    gm = GraphMatcher(g_top, g_sdf, node_match=categorical_node_match("el", None))
    if not gm.is_isomorphic():
        raise ValueError(
            f"topology graph ({len(elements)} heavy atoms, {len(bonds)} bonds) "
            f"is not isomorphic to the {ligand_key} reference graph "
            f"({len(sdf_elements)} atoms, {len(sdf_bonds)} bonds)")
    return dict(gm.mapping)


BOND_CUTOFF_NM = 0.19


def bonds_from_geometry(positions, elements=None, cutoff_nm: float = BOND_CUTOFF_NM,
                        box=None):
    """Infers heavy-atom bonds from one frame's coordinates.

    GROMACS .gro files carry no bond section, and mdtraj only builds bonds from
    its standard-residue templates, which do not cover a LIG residue. A ligand
    loaded from a production .gro therefore arrives with zero bonds, which would
    push every run back onto stored atom orderings and defeat the point of
    deriving the split from chemistry. Coordinates are always available, so the
    graph is recovered from them instead.

    The cutoff is safe for a bile acid because every heavy-atom bond here is
    short (C-C 0.154 nm, C-O 0.143, C-N 0.147, S-O 0.145) while the shortest
    non-bonded heavy-atom distance in a saturated ring is the 1-3 separation at
    roughly 0.25 nm, so 0.19 nm sits in a wide gap. It is still validated
    against the real bond records in verify_ligand_regions.py rather than
    trusted on that argument alone.

    A molecule that straddles a periodic boundary has its two halves at opposite
    edges of the box, so plain distances put them tens of nanometres apart and
    the graph comes out in pieces. This is not rare: of the two production
    frames first checked, the LCA-3-S one was split. Passing `box` applies the
    minimum-image convention, which stitches it back together without needing
    the trajectory unwrapped first.

    These systems are solvated in a rhombic dodecahedron (box angles 60/60/90),
    so the per-axis wrap that works for a rectangular cell is wrong here: it
    silently lost three ring bonds on the first production frame tried, turning
    a four-ring steroid into a one-ring graph. Pass the full 3x3 cell vectors
    and the search below covers the neighbouring images properly.

    Args:
        positions: (n_atoms, 3) coordinates in nanometres, one frame.
        elements: Unused, accepted so callers can pass what they already have.
        cutoff_nm: Maximum separation counted as a bond.
        box: Optional unit cell in nanometres, either (3,) lengths for a
            rectangular cell or (3, 3) cell vectors as rows, which is what any
            non-rectangular cell needs. Supply it whenever it is available;
            without it a ligand split across a periodic boundary raises.

    Returns:
        list[tuple[int, int]]: Bonds as ordinal pairs, i < j.

    Raises:
        ValueError: If any atom ends up with no bond at all, which means the
            coordinates are not a single intact molecule (a periodic-image split
            with no box supplied, or the wrong atom selection).
    """
    import numpy as np

    x = np.asarray(positions, dtype=float)
    delta = x[:, None, :] - x[None, :, :]
    if box is not None:
        b = np.asarray(box, dtype=float)
        if b.shape == (3,):
            b = np.diag(b)
        if b.shape != (3, 3):
            raise ValueError(f"box must be (3,) lengths or (3, 3) vectors, got {b.shape}")
        # Try every neighbouring image and keep the shortest separation. A direct
        # per-axis wrap is only valid for a rectangular cell; this is correct for
        # any cell, and 27 candidates is nothing for a 30-atom ligand.
        shifts = np.array([[i, j, k] for i in (-1, 0, 1)
                           for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ b
        cand = delta[None, :, :, :] - shifts[:, None, None, :]
        delta = np.take_along_axis(
            cand, np.linalg.norm(cand, axis=-1).argmin(0)[None, :, :, None], axis=0)[0]
    d = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(d, np.inf)
    i, j = np.where(d < cutoff_nm)
    bonds = sorted({(int(a), int(b)) for a, b in zip(i, j) if a < b})
    degree = np.zeros(len(x), dtype=int)
    for a, b in bonds:
        degree[a] += 1
        degree[b] += 1
    orphans = [int(k) for k in np.where(degree == 0)[0]]
    if orphans:
        hint = ("" if box is not None else
                " Pass box=<unit-cell vectors> so the minimum-image convention "
                "can reconnect a molecule split across a periodic boundary.")
        raise ValueError(
            f"atoms {orphans} have no bond within {cutoff_nm} nm, so these "
            f"coordinates are not one intact molecule.{hint}")
    return bonds


def tail_ordinals(elements, bonds=None, ligand_key=None, seq_id="", role_map=None):
    """Returns the 0-indexed ordinals of a ligand's tail heavy atoms.

    Drop-in replacement for ligand_regions.get_tail_ordinals. Two routes:

    With `bonds`, the topology's own graph is matched against the ligand SDF, so
    any atom ordering works and a ligand never seen before needs no new entry.
    This is the route to use for a new ligand or a new prediction batch.

    Without `bonds`, the role map's stored by_ordinal table is used, which only
    covers orderings already recorded there. This exists so callers that cannot
    reach a bond list still work, not as the preferred path.

    Args:
        elements: Heavy-atom element symbols in topology order.
        bonds: Optional (i, j) ordinal pairs for heavy-atom bonds.
        ligand_key: Ligand name in the role map. Inferred from seq_id when omitted.
        seq_id: Arm or sequence id, used to infer the ligand and in error messages.
        role_map: Parsed role map. Loaded from the default path when omitted.

    Returns:
        set[int]: Ordinal positions of the tail heavy atoms.

    Raises:
        ValueError: If the ligand cannot be identified, if the topology does not
            match the ligand's SDF, or if no stored ordering matches and no bonds
            were supplied to derive one.
    """
    rmap = role_map or load_role_map()
    key = ligand_key or ligand_key_from_seq_id(seq_id)
    if key is None:
        raise ValueError(
            f"[{seq_id}] Cannot tell which ligand this arm carries. Pass "
            f"ligand_key explicitly, one of {sorted(rmap['ligands'])}.")
    positions = side_chain_positions(key, rmap)

    if bonds is not None:
        o2s = _ordinal_to_sdf(elements, bonds, key, rmap)
        rec = rmap["ligands"][key]["by_sdf_index"]
        return {o for o, s in o2s.items() if rec[str(s)]["position"] in positions}

    entry = rmap["ligands"][key]
    if "by_ordinal" not in entry:
        raise ValueError(
            f"[{seq_id}] The role map has no stored atom ordering for {key}, and "
            "no bond list was passed to derive one. Pass bonds=<heavy-atom bond "
            "pairs> from the topology.")
    by_ord = entry["by_ordinal"]
    if len(by_ord) != len(elements):
        raise ValueError(
            f"[{seq_id}] {key} has {len(by_ord)} heavy atoms in the role map but "
            f"{len(elements)} in this topology.")
    stored = [by_ord[str(o)]["element"] for o in range(len(elements))]
    if stored != list(elements):
        raise ValueError(
            f"[{seq_id}] This topology's element order does not match the "
            f"ordering stored for {key}, so it is a different prediction batch. "
            "Pass bonds=<heavy-atom bond pairs> to derive the split from the "
            "graph instead.")
    return {o for o in range(len(elements))
            if by_ord[str(o)]["position"] in positions}


def ligand_key_from_seq_id(seq_id: str):
    """Guesses the ligand a sequence carries from its id prefix.

    Args:
        seq_id: Arm or sequence id, for example "lca3s_0088_nb".

    Returns:
        str | None: The ligand key, or None when the prefix says nothing. LCA is
        the fallback only for the legacy ids that predate the ligand prefix,
        since every arm in those cohorts carried LCA.
    """
    s = (seq_id or "").lower()
    for prefix, key in (("lca3s", "LCA3S"), ("lcam", "LCAM"),
                        ("cdca", "CDCA"), ("glca", "GLCA")):
        if s.startswith(prefix):
            return key
    if s.startswith(("pair_", "bind_", "nonb_", "seq")):
        return "LCAM"
    return None
