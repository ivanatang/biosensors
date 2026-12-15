"""Renders one pose per residue identity at designed position 163.

All five structures are superposed on the same reference core by the cache
builder, so the camera is set once from the first and reused. Only the ligand's
seating and the 163 side chain differ between panels.

The recoil helix (154-166) is drawn as a cartoon with its 163 side chain as
sticks in PyMOL's default element colours, so a bulky residue's intrusion into
the pocket is visible against the steroid rings rather than inferred from a
number, and its shape and polarity are readable rather than just its bulk.

Usage (PyMOL strips a bare "--", so both argv forms are handled):
    pymol -cq pymol_renders/ba_aa163_poses.py -- OUT_DIR PDB [PDB ...]
"""
import os
import sys

from pymol import cmd, util

C_HELIX = "0x00B4A6"   # C-terminal recoil helix, 154-166
C_GATE = "0xFE6100"
C_LATCH = "0x785EF0"
C_PROT = "0xE0E0E0"
C_LIGC = "0x5A5A5A"
C_NUC = "0xFFB000"


def style(obj):
    """Applies the shared representation to one loaded structure.

    Args:
        obj: Loaded object name.
    """
    cmd.hide("everything", obj)
    cmd.show("cartoon", f"{obj} and byres ((polymer within 15 of ({obj} and resn LIG)))")
    cmd.set("cartoon_transparency", 0.55, obj)
    cmd.set("cartoon_transparency", 0.0, f"{obj} and resi 154-166")
    cmd.color(C_PROT, f"{obj} and polymer")
    cmd.color(C_HELIX, f"{obj} and resi 154-166")
    cmd.color(C_GATE, f"{obj} and resi 84-90")
    cmd.color(C_LATCH, f"{obj} and resi 114-118")
    cmd.show("sticks", f"{obj} and resn LIG and not hydro")
    cmd.color(C_LIGC, f"{obj} and resn LIG")
    # B-factor carries the chemistry role written by ba_mechanism_frames.py:
    # 1 = polar atom of the steroid nucleus, 2 = tail carboxylate.
    cmd.show("spheres", f"{obj} and resn LIG and b > 0.5")
    cmd.set("sphere_scale", 0.26, f"{obj} and resn LIG")
    cmd.color(C_NUC, f"{obj} and resn LIG and b > 0.5")
    # Residue 163: side chain as sticks in PyMOL's own element colours, so the
    # shape of the intruding group is readable rather than a blob of spheres.
    # CA is included to anchor the side chain to the helix it comes off.
    sc = f"{obj} and resi 163 and (sidechain or name CA) and not hydro"
    cmd.show("sticks", sc)
    # cbag, not color("atomic"): "atomic" leaves carbon at whatever colour the
    # object was auto-assigned on load, which differs per object, so the five
    # panels came out in five different colours for the same element. cbag
    # pins carbon to PyMOL's default green and takes N, O and S from the
    # element table, so the panels are comparable.
    util.cbag(sc)
    # Glycine's only heavy atom here is CA, and a lone atom draws no stick at
    # all, so it would silently vanish instead of reading as "no side chain".
    # One small sphere keeps the position marked in that panel.
    if cmd.count_atoms(f"{obj} and resi 163 and sidechain and not hydro") == 0:
        cmd.show("spheres", f"{obj} and resi 163 and name CA")
        cmd.set("sphere_scale", 0.22, f"{obj} and resi 163 and name CA")
        util.cbag(f"{obj} and resi 163 and name CA")
    cmd.show("sticks", f"{obj} and resi 88+116 and not hydro")
    cmd.color(C_GATE, f"{obj} and resi 88")
    cmd.color(C_LATCH, f"{obj} and resi 116")


def _site_below_ligand(obj):
    """Reports whether the gate-latch site renders below the ligand.

    get_view stores the rotation column-major, so the screen-up axis is the
    second column rather than the second row.

    Args:
        obj: Loaded object name.

    Returns:
        True when the site projects below the ligand centre on screen.
    """
    import numpy as np
    rot = np.array(cmd.get_view()[:9]).reshape(3, 3)
    up = rot[:, 1]
    site = np.array(cmd.get_atom_coords(f"{obj} and resi 88 and name O"))
    site = (site + np.array(cmd.get_atom_coords(f"{obj} and resi 116 and name N"))) / 2
    lig = np.array(cmd.centerofmass(f"{obj} and resn LIG"))
    return float((site - lig) @ up) < 0


def main(out_dir, pdbs):
    """Renders every structure through one shared camera.

    Args:
        out_dir: Directory for the PNG files.
        pdbs: Representative-frame PDB paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    cmd.set("ray_opaque_background", 1)
    cmd.bg_color("white")
    cmd.set("ray_shadows", 0)
    cmd.set("antialias", 2)
    cmd.set("sphere_quality", 2)
    view = None
    for path in pdbs:
        obj = os.path.basename(path).replace("_rep.pdb", "")
        cmd.delete("all")
        cmd.load(path, obj)
        style(obj)
        if view is None:
            # Frame on the ligand together with 163, so the contact between them
            # is what fills the panel in every render, then put the gate-latch
            # site at the top so every panel reads the same way up as the
            # mechanism figure.
            cmd.orient(f"{obj} and (resn LIG or resi 163)")
            if _site_below_ligand(obj):
                cmd.turn("z", 180)
            cmd.zoom(f"{obj} and (resn LIG or resi 163)", 5.0)
            view = cmd.get_view()
        cmd.set_view(view)
        out = os.path.join(out_dir, f"{obj}.png")
        cmd.png(out, width=1500, height=1500, dpi=300, ray=1)
        print(f"wrote {out}")


if __name__ == "pymol":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(args[0], args[1:])
