#!/usr/bin/env python3
"""Shared ligand core/tail heavy-atom split for the bile-acid feature scripts.

Single entry point for the four feature families that need to know which ligand
heavy atoms are the C17 side chain: water_analysis/R_score_calc.py (the
core_tail_delta family), water_analysis/gate_latch_water_bridge.py (the
water_bridge family), LIG_contacts/contact_type_analysis.py and
LIG_contacts/residue_atom_split_contact.py.

A hardcoded LIGAND_PATTERNS table used to live here, listing each ligand's tail
as 0-indexed ordinal positions keyed by its exact heavy-atom element sequence.
It was retired on 2026-12-11. The table needed one entry per ligand per Boltz-2
prediction batch, because the same molecule comes out in a different atom order
from different batches: it held seven entries for four chemical species, and the
BA 228-arm set needed its own pair because the C3 oxygen moved from ordinal 17
to 24. A ligand matching no entry raised rather than falling back, so CDCA could
not be analysed until someone derived its ordinals by hand.

ligand_roles.py now derives the split from the molecular graph: the tail is the
largest acyclic component bonded to the steroid ring system through a
carbon-carbon bond, which excludes the 3-hydroxyl and the 3-sulfate ester
(both attached through an oxygen) however large they are. Nothing depends on
atom order, and a ligand the pipeline has never seen needs no new code.

The change is value-preserving on everything the table covered. For both LCAM
and LCA3S in the BA 228-arm set the graph route returns exactly the ordinals the
table hardcoded, {0, 1, 2, 3, 4, 5, 6}, so features rebuilt through this module
are numerically identical to those built before it. verify_ligand_regions.py
holds that comparison as a regression check against the retired table's values.

Importing from a subdirectory script requires the repo root on sys.path:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ligand_regions import get_tail_ordinals, heavy_atom_bonds
"""
from ligand_roles import bonds_from_geometry, tail_ordinals


def heavy_atom_bonds(top, lig_heavy_atoms, positions=None, box=None):
    """Collects the ligand's heavy-atom bonds in ordinal space.

    The graph route of get_tail_ordinals needs bonds between heavy atoms indexed
    by their position in `lig_heavy_atoms`, not by their index in the topology.

    A production topology loaded from a GROMACS .gro has no bond section, and
    mdtraj only builds bonds from standard-residue templates, which do not cover
    a LIG residue. The ligand then arrives with zero bonds, so `positions` is
    used to recover the graph geometrically. Without that fallback every run
    would quietly drop back to the role map's stored atom orderings, which is
    exactly the brittleness this module replaced.

    Args:
        top (mdtraj.Topology): Topology holding the ligand.
        lig_heavy_atoms (list): The ligand's heavy atoms, in topology order, as
            the caller will pass their element symbols to get_tail_ordinals.
        positions: Optional (n_atoms, 3) coordinates in nanometres for one
            frame, indexed as `lig_heavy_atoms`. Used only when the topology
            carries no ligand bonds.
        box: Optional (3,) unit-cell lengths in nanometres, so a ligand split
            across a periodic boundary still resolves. Production frames do
            contain such ligands, so pass this whenever it is available.

    Returns:
        list[tuple[int, int]]: Bonds as pairs of 0-indexed ordinals. Empty only
        when the topology has no bonds and no positions were supplied, in which
        case get_tail_ordinals falls back to the stored orderings.
    """
    ordinal = {a.index: o for o, a in enumerate(lig_heavy_atoms)}
    bonds = []
    for b in top.bonds:
        i, j = ordinal.get(b[0].index), ordinal.get(b[1].index)
        if i is not None and j is not None:
            bonds.append((i, j))
    if not bonds and positions is not None:
        bonds = bonds_from_geometry(positions, box=box)
    return bonds


def get_tail_ordinals(seq_id, got_elements, bonds=None, ligand_key=None):
    """Returns the ordinal positions of a ligand's tail heavy atoms.

    Args:
        seq_id (str): Sequence or arm id. Used to infer the ligand from its
            prefix (lcam_, lca3s_, cdca_, glca_) and in error messages.
        got_elements (list[str]): Heavy-atom element symbols, in topology order.
        bonds (list[tuple[int, int]] | None): Heavy-atom bonds as ordinal pairs,
            from heavy_atom_bonds. Supply these whenever the topology has them:
            the graph route they enable is the one that works for a ligand or a
            prediction batch the role map has never recorded. Without them only
            orderings already stored in the role map resolve.
        ligand_key (str | None): Ligand name in the role map, when the seq_id
            prefix does not identify it.

    Returns:
        set[int]: Ordinal positions (0-indexed) of the tail's heavy atoms.

    Raises:
        ValueError: The ligand cannot be identified, the topology does not match
            that ligand's SDF, or no bonds were supplied and no stored ordering
            matches. Any of these means the split would be wrong, so this fails
            loudly rather than silently mis-splitting the ligand.
    """
    return tail_ordinals(got_elements, bonds=bonds or None,
                         ligand_key=ligand_key, seq_id=seq_id)
