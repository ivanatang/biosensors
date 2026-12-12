"""Renders one pocket view per arm for the binding-mechanism figure.

Every arm's cached frames are superposed on a single shared reference core, so
the structures already share a coordinate frame and one camera serves all of
them. The camera is set from the first structure and reused, which is what
makes the panels comparable: a difference between two panels is a difference in
the pose, not in the viewpoint.

Chemistry roles are read from the B-factor column that ba_mechanism_frames.py
writes (1 = polar atom of the steroid nucleus, the 3-hydroxyl or the 3-sulfate;
2 = polar atom of the tail carboxylate), so no per-ligand atom-name list is
needed here either.

Usage:
    pymol -cq pymol_renders/ba_binding_mechanism.py -- OUT_DIR PDB [PDB ...]
"""
import os
import sys

from pymol import cmd

# IBM colorblind-safe set. Gate and latch keep the project's region colours;
# the ligand's two ends are the gold / magenta pair so which end points at the
# site is readable without the legend.
C_GATE = "0xFE6100"
C_LATCH = "0x785EF0"
C_NUC = "0xFFB000"
C_TAIL = "0xDC267F"
C_PROT = "0xD9D9D9"
C_LIGC = "0x5A5A5A"

GATE = "resi 84-90"
LATCH = "resi 114-118"


def style(obj: str):
    """Applies the shared cartoon and stick styling to one loaded structure.

    Args:
        obj: Object name in the PyMOL session.
    """
    cmd.hide("everything", obj)
    # Only the fold around the pocket. Drawing the whole 181-residue protein put
    # a beta sheet in front of the ligand in every view tried.
    cmd.show("cartoon", f"byres ({obj} and polymer within 14 of ({obj} and resn LIG))")
    cmd.show("cartoon", f"{obj} and polymer and ({GATE} or {LATCH})")
    # Everything as a thin tube. Sheets and helices drawn at their real width
    # sat in front of the ligand from every angle tried; a tube gives the same
    # sense of the fold without hiding the thing the figure is about.
    cmd.cartoon("tube", f"{obj} and polymer")
    cmd.color(C_PROT, f"{obj} and polymer")
    cmd.color(C_GATE, f"{obj} and polymer and {GATE}")
    cmd.color(C_LATCH, f"{obj} and polymer and {LATCH}")
    # The bulk of the fold is context only; at 0.55 it still hid the ligand
    # behind a helix, so it goes nearly clear and the two regions stay solid.
    cmd.set("cartoon_transparency", 0.45, obj)
    cmd.set("cartoon_transparency", 0.0, f"{obj} and ({GATE} or {LATCH})")
    cmd.set("cartoon_tube_radius", 0.17, obj)
    cmd.set("cartoon_tube_radius", 0.33, f"{obj} and ({GATE} or {LATCH})")

    cmd.show("sticks", f"{obj} and resn LIG and not hydro")
    cmd.color(C_LIGC, f"{obj} and resn LIG and elem C")
    cmd.color(C_NUC, f"{obj} and resn LIG and b > 0.5 and b < 1.5")
    cmd.color(C_TAIL, f"{obj} and resn LIG and b > 1.5")

    # Pro88 carbonyl and the Arg116 side chain are the two halves of the site
    # every route in this project is scored against.
    cmd.show("sticks", f"{obj} and resi 88 and not hydro and not name N+CA+CB+CG+CD")
    cmd.show("sticks", f"{obj} and resi 116 and sidechain and not hydro")
    cmd.show("sticks", f"{obj} and resi 116 and name N")
    cmd.color(C_GATE, f"{obj} and resi 88 and elem C")
    cmd.color(C_LATCH, f"{obj} and resi 116 and elem C")
    cmd.set("stick_radius", 0.19, obj)
    cmd.set("stick_radius", 0.14, f"{obj} and polymer")
    # The two site atoms every route in this project is scored against, drawn as
    # spheres so the site itself is visible rather than implied.
    cmd.show("spheres", f"{obj} and ((resi 88 and name O) or (resi 116 and name N))")
    cmd.set("sphere_scale", 0.26, obj)
    cmd.show("spheres", f"{obj} and resn LIG and b > 0.5")


def contacts(obj: str):
    """Draws dashed contacts from the ligand's polar ends to the site.

    Only contacts under 4 A are kept, so a dash means a real interaction in this
    frame rather than a line to whatever happens to be nearest.

    Args:
        obj: Object name in the PyMOL session.

    Returns:
        list[str]: Names of the distance objects created.
    """
    made = []
    site = f"({obj} and resi 88 and name O) or ({obj} and resi 116 and name N+NE+NH1+NH2)"
    for tag, bsel, colour in (("nuc", "b > 0.5 and b < 1.5", C_NUC),
                              ("tail", "b > 1.5", C_TAIL)):
        name = f"d_{tag}_{obj}"
        n = cmd.distance(name, f"{obj} and resn LIG and {bsel}", site, 4.0, mode=0)
        if n is None or cmd.count_atoms(f"{obj} and resn LIG and {bsel}") == 0:
            cmd.delete(name)
            continue
        cmd.color(colour, name)
        cmd.set("dash_width", 3.5, name)
        cmd.set("dash_gap", 0.35, name)
        cmd.hide("labels", name)
        made.append(name)
    return made


def _site_below_ligand(obj: str) -> bool:
    """Reports whether the gate-latch site sits below the ligand on screen.

    Args:
        obj: Object name in the PyMOL session.

    Returns:
        True if the site's camera-space height is under the ligand centroid's.
    """
    import numpy as np
    rot = np.array(cmd.get_view()[:9]).reshape(3, 3)
    site = np.array(cmd.get_atom_coords(f"{obj} and resi 88 and name O"))
    site = (site + np.array(cmd.get_atom_coords(f"{obj} and resi 116 and name N"))) / 2
    lig = np.array(cmd.centerofmass(f"{obj} and resn LIG"))
    # get_view stores its model-to-camera rotation column-major, so reshaping
    # row-major gives the transpose: the screen-up axis is column 1, not row 1.
    up = rot[:, 1]
    return float(up @ site) < float(up @ lig)


def main():
    """Loads every structure, sets one shared camera, and writes a PNG per arm."""
    # PyMOL normally strips the "--" separator before handing argv to the
    # script, but not in every build, so both layouts are accepted.
    args = (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv
            else sys.argv[1:])
    out_dir, pdbs = args[0], args[1:]
    os.makedirs(out_dir, exist_ok=True)

    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("dash_round_ends", 0)
    cmd.bg_color("white")

    objs = []
    for pdb in pdbs:
        obj = os.path.basename(pdb).replace("_rep.pdb", "")
        cmd.load(pdb, obj)
        style(obj)
        objs.append(obj)

    # One camera for all panels, framed on the site and the ligand of the first
    # structure. The structures are already superposed, so this frames them all.
    ref = objs[0]
    cmd.orient(f"{ref} and resn LIG")
    # orient lays the longest axis across the screen; a bile acid reads better
    # standing up, with the end that faces the site at the top.
    cmd.turn("z", 90)
    # Without this the camera is free to land either way up, and "the sulfate
    # points down" would be a statement about the render, not about the pose.
    # Rotating in the screen plane keeps the long axis vertical.
    if _site_below_ligand(ref):
        cmd.turn("z", 180)
    cmd.zoom(f"{ref} and (resn LIG or (resi 88 and name O) or (resi 116 and name N))",
             3.0)
    view = cmd.get_view()

    for obj in objs:
        cmd.disable("all")
        cmd.enable(obj)
        made = contacts(obj)
        for n in made:
            cmd.enable(n)
        cmd.set_view(view)
        png = f"{out_dir}/{obj}.png"
        cmd.png(png, width=1500, height=1500, dpi=300, ray=1)
        print(f"wrote {png}", flush=True)
        for n in made:
            cmd.delete(n)


main()
