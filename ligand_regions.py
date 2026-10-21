#!/usr/bin/env python3
"""Shared ligand core/tail heavy-atom split for the bile-acid feature scripts.

Single source of truth for LIGAND_PATTERNS / get_tail_ordinals(), which were
previously duplicated verbatim in water_analysis/R_score_calc.py,
water_analysis/gate_latch_water_bridge.py, LIG_contacts/contact_type_analysis.py
and LIG_contacts/residue_atom_split_contact.py. Four copies meant a new ligand
or Boltz-2 batch had to be added in four places, and a pattern added to only
some of them would make the feature families disagree about which atoms are
"tail" without raising anything.

Importing from a subdirectory script requires the repo root on sys.path:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ligand_regions import get_tail_ordinals
"""

# Ligand heavy-atom split between the C20-C24 pentanoic-acid tail (side
# chain off the steroid D-ring, ending in the carboxylate) and everything
# else (fused 4-ring core, angular methyls, ring hydroxyls/sulfate).
#
# Expressed as 0-indexed ORDINAL POSITIONS in topology order, not atom
# names: the production .itp/.gro use generic per-element names ("O", "O",
# "C", ...), not the unique names ("O41", "C44", ...) in the standalone
# ligand_<seq_id>.pdb used to derive this split, so name-based matching
# would silently select the wrong atoms. Atom order is preserved between a
# sequence's standalone PDB and its .gro, but NOT across Boltz-2 prediction
# batches (the original 95-seq LCA cohort, the 4-sequence new-ligand test
# batch and the 228-arm BA set each order the same LCA molecule
# differently), and CDCA/GLCA/LCA3S are chemically distinct ligands (extra
# ring hydroxyl, glycine conjugate, sulfate ester in place of the free
# 3-OH, respectively).
#
# Each pattern was derived once from that ligand's own standalone PDB (with
# CONECT records): prune degree-1 leaves to isolate the fused steroid-ring
# core, then take the largest connected component off it as the tail (the
# solvent-facing side chain; for GLCA this extends through the amide and
# glycine conjugate, the analogous terminus once LCA's free acid becomes an
# amide). get_tail_ordinals() checks this at runtime so a sequence matching
# no known pattern fails loudly instead of silently mis-splitting.
LIGAND_PATTERNS = [
    # (label, expected_elements, tail_ordinals)
    ('LCA (original 95-seq cohort)',
     ['O', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C'],
     {0, 1, 3, 4, 7, 9, 19}),
    ('LCA (new-ligand test batch)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6}),
    ('CDCA (new-ligand test batch)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'C', 'C', 'C', 'C', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6}),
    ('GLCA (new-ligand test batch, tail includes glycine conjugate)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'N', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
    ('LCA3S (new-ligand test batch)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'S', 'O', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6}),
    # BA 228-arm set (LCAM / LCA3S). Same atom counts as the test-batch
    # entries above but a different Boltz-2 ordering: the C3 oxygen sits at
    # ordinal 24 rather than 17, so the test-batch patterns do not match and
    # these cannot be folded into them. Tail is ordinals 0-6 (C21, C20, C22,
    # C23, C24, O4A, O4) -- the five side-chain carbons followed by the two
    # carboxylate oxygens, which lead the ordering in this batch.
    ('LCAM (BA 228-arm set)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6}),
    ('LCA3S (BA 228-arm set)',
     ['C', 'C', 'C', 'C', 'C', 'O', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'S', 'O', 'O', 'O', 'C', 'C'],
     {0, 1, 2, 3, 4, 5, 6}),
]


def get_tail_ordinals(seq_id, got_elements):
    """Looks up the tail-atom ordinal positions for a ligand's element order.

    Args:
        seq_id (str): Sequence ID, used only in the error message.
        got_elements (list[str]): Heavy-atom element symbols for this
            ligand, in topology order.

    Returns:
        set[int]: Ordinal positions (0-indexed) of the tail's heavy atoms.

    Raises:
        ValueError: `got_elements` doesn't match any pattern in
            LIGAND_PATTERNS (a new ligand or a new Boltz-2 atom ordering).
    """
    for label, expected, tail_ordinals in LIGAND_PATTERNS:
        if got_elements == expected:
            return tail_ordinals
    known = "\n".join(f"  {label}: {pat}" for label, pat, _ in LIGAND_PATTERNS)
    raise ValueError(
        f"[{seq_id}] Ligand heavy-atom element order doesn't match any known "
        f"pattern (likely a new ligand, or a new Boltz-2 batch with yet "
        f"another atom ordering -- derive its own pattern and add it to "
        f"LIGAND_PATTERNS).\nGot: {got_elements}\nKnown patterns:\n{known}"
    )
