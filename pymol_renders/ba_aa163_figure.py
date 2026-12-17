#!/usr/bin/env python3
"""Assembles the residue-163 panel: five poses over the cohort numbers.

Position 163 lies on the C-terminal recoil helix (154-166) and is one of the
27 pocket-lining positions. It is a designed position, not a fixed glycine, so
the feature named "G163 RMSF" is partly a readout of which residue the design
placed there. This figure shows what that choice does to the pocket.

The arm in each panel is the one nearest its own identity group's median
G163 RMSF, chosen without reference to the binding label, so a panel shows what
that residue typically does rather than a flattering case. Panels share one
camera because every arm is superposed on the same reference core.

Usage:
    python pymol_renders/ba_aa163_figure.py
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["G", "I", "L", "Y", "F"]
# Smallest side chain to largest, which is also least to most disruptive here.
AA_NAME = {"G": "Gly", "I": "Ile", "L": "Leu", "Y": "Tyr", "F": "Phe"}
BAR_COLOR = "#DC267F"


def panel_structure(ax, png, aa, sel_row, dist_row, frame):
    """Draws one rendered pose with its identity-group numbers in the title.

    Args:
        ax: Axes to draw on.
        png: Path to the rendered image.
        aa: One-letter residue code at position 163.
        sel_row: Row of the selection table for this identity.
        dist_row: Row of the distance table for this identity.
        frame: Frame record for the arm, or an empty dict.
    """
    ax.imshow(mpimg.imread(png))
    ax.axis("off")
    n_sc = int(dist_row.n_sidechain_heavy)
    sc = "no side chain" if n_sc == 0 else f"{n_sc} side-chain atoms"
    ax.set_title(
        f"{AA_NAME[aa]}163 ({aa})\n"
        f"{int(sel_row.n_arms)} upright LCA arms, "
        f"{sel_row.group_binder_rate:.0%} binders\n"
        f"{sc}, nearest ligand atom {dist_row.min_dist_res:.1f} A\n"
        f"{sel_row.arm}, RMSF {sel_row.rmsf:.2f} A",
        fontsize=9.5)


def panel_bar(ax, t, col, label, fmt, pct=False):
    """Draws one cohort quantity across the five residue identities.

    Args:
        ax: Axes to draw on.
        t: Per-identity table, indexed in ORDER.
        col: Column to plot.
        label: Y-axis label.
        fmt: Format string for the printed value.
        pct: Whether the value should print as a percentage.
    """
    x = np.arange(len(ORDER))
    v = t[col].values
    ax.bar(x, v * (100 if pct else 1), 0.66, color=BAR_COLOR)
    top = max(v * (100 if pct else 1))
    for xi, val in zip(x, v * (100 if pct else 1)):
        ax.text(xi, val + top * 0.03, fmt.format(val), ha="center", va="bottom",
                fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{AA_NAME[a]}\n{a}" for a in ORDER], fontsize=9.5)
    ax.set_ylabel(label, fontsize=9.5)
    ax.set_ylim(0, top * 1.22)
    ax.grid(True, alpha=0.4, axis="y")


def parse_args():
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--png_dir", default="pymol_renders/aa163_png")
    p.add_argument("--frames", default="pymol_renders/aa163_frames/frames.json")
    p.add_argument("--sel", default="analysis/ML/ba_aa163_panel.csv")
    p.add_argument("--dist", default="analysis/ML/ba_aa163_distances.csv")
    p.add_argument("--out", default="analysis/ML/ba_aa163_poses.png")
    return p.parse_args()


def main():
    """Builds the combined structure-and-numbers figure."""
    args = parse_args()
    sel = pd.read_csv(args.sel).set_index("aa").loc[ORDER]
    dist = pd.read_csv(args.dist).set_index("aa").loc[ORDER]
    frames = json.load(open(args.frames))

    fig = plt.figure(figsize=(19, 10.5))
    fig.set_layout_engine("constrained", rect=(0.005, 0.055, 0.99, 0.90))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.55, 1.0])
    for i, aa in enumerate(ORDER):
        row = sel.loc[aa]
        panel_structure(fig.add_subplot(gs[0, i]), f"{args.png_dir}/{row.arm}.png",
                        aa, row, dist.loc[aa], frames.get(row.arm, {}))
    panel_bar(fig.add_subplot(gs[1, 0]), sel, "group_binder_rate",
              "Binders in that identity group (%)", "{:.0f}%", pct=True)
    panel_bar(fig.add_subplot(gs[1, 1]), sel, "group_rmsf",
              "Mean RMSF at position 163 (A)", "{:.2f}")
    panel_bar(fig.add_subplot(gs[1, 2]), dist, "n_sidechain_heavy",
              "Side-chain heavy atoms", "{:.0f}")
    panel_bar(fig.add_subplot(gs[1, 3]), dist, "min_dist_res",
              "Closest approach to the ligand (A)", "{:.1f}")
    note = fig.add_subplot(gs[1, 4])
    note.axis("off")
    note.text(
        0.0, 1.0,
        "Colours\n"
        "  teal      C-terminal recoil helix, 154-166\n"
        "  by element  163 side chain as sticks: C green,\n"
        "              N blue, O red, S yellow\n"
        "  gold      LCA 3-hydroxyl and tail carboxylate\n"
        "  orange    gate 84-90      purple  latch 114-118\n\n"
        "Where the helix sits\n"
        "  It is the pocket's side wall, not its floor or\n"
        "  ceiling. Measured along the gate-latch site to\n"
        "  tail axis it spans the full depth: 154-159 sit\n"
        "  level with the site (0-2 A), 163 is mid-depth\n"
        "  (8 A) against the steroid rings, and 167 is at\n"
        "  the bottom (15 A).\n\n"
        "Why 163 matters\n"
        "  It packs against the rigid fused ring system,\n"
        "  which cannot flex to make room. A larger side\n"
        "  chain there has nowhere to go.",
        va="top", ha="left", fontsize=8.5, family="monospace",
        transform=note.transAxes)

    fig.suptitle(
        "Position 163 is a designed position on the C-terminal recoil helix, not "
        "a fixed glycine: what the residue choice does to the LCA pocket\n"
        "All five arms are upright LCA, superposed on one reference core, so the "
        "panels share a camera and differ only in the residue at 163 and how the "
        "ligand responds.",
        fontsize=12.5)
    fig.text(0.012, 0.045,
             "Each arm is the one nearest its own identity group's median RMSF at "
             "163, picked without reference to the binding label. Bars cover every "
             "upright LCA arm with that residue, not just the arm drawn; the "
             "heading above each render gives its group's size.\n"
             "Glycine has no side chain at all, so its bar in the third panel is "
             "zero and its render marks the position with a single CA sphere, "
             "there being no side chain to draw. The "
             "closest-approach panel is measured for the whole residue, so glycine "
             "is comparable with the rest.\n"
             "Caution: the two Tyr arms are too few to describe a population, and "
             "the renders are single representative frames, not averages over the "
             "trajectory.",
             fontsize=8.5, va="top", ha="left")
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
