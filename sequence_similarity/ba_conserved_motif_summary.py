#!/usr/bin/env python3
"""Asks whether the binder motif still makes the 277-arm cohort trivially separable.

A summary-layout counterpart to sequence_similarity/ngs_observed/
conserved_motif_summary.png, rebuilt for the current bile-acid cohort:
arms as rows, the variable positions as columns, one colour per amino acid.

The cohort is dual-ligand, and a design's label is per ligand, so the rows are
split into four blocks (LCA binder, LCA-3-S binder, LCA nonbinder, LCA-3-S
nonbinder) rather than the original's two. That split is the point. If the two
binder blocks carry the same residues at the same positions, the motif is a
property of how the library was designed rather than of either ligand, and a
sequence-only model can call binders in both arms from the same lookup.

Three questions, all answered in the printed report and the CSV:

  1. Which positions separate binders from nonbinders, per arm (Fisher's exact
     on the dominant binder residue, Benjamini-Hochberg adjusted).
  2. Which residues call binders with no false positives at all. A residue like
     that is a memorizable rule and is the most direct form of the leak.
  3. Whether binders resemble each other more than they resemble nonbinders,
     measured as identity at the variable positions, which is the same measure
     the CV grouping clusters on.

The statistics reuse ba_conserved_motif.py's functions rather than
reimplementing them, so a number here and a number there cannot drift apart.

Usage:
    python sequence_similarity/ba_conserved_motif_summary.py
    python sequence_similarity/ba_conserved_motif_summary.py --dpi 150
"""
import argparse
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ba_exclusions import read_ba_table
from seq_encoders import AA_ORDER, variable_positions
from sequence_similarity.ba_conserved_motif import (AA_COLORS, arm_stats,
                                                    identity_contrast,
                                                    text_color)

# The project's Binder / False Positive palette entries, unchanged, used to
# colour each block's margin caption. The blocks carry no colour strip: they
# are contiguous and captioned, so a strip only restated the caption, and a
# ligand strip would have needed a hue that collides with another figure's
# meaning for it (#648FFF is Binder here but the LCA arm in
# ba_task_perf_figure.py). Ligand is carried by the caption text instead.
CLASS_COLOR = {1: "#648FFF", 0: "#DC267F"}
LIGAND_LABEL = {"LCAM": "LCA", "LCA3S": "LCA-3-S"}

# Row block order: each ligand's binders sit directly above its own
# nonbinders, so a column is read as a within-arm contrast first.
BLOCKS = [("LCAM", 1), ("LCAM", 0), ("LCA3S", 1), ("LCA3S", 0)]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280.csv")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--out",
                   default="sequence_similarity/ba_277/conserved_motif_summary.png")
    p.add_argument("--stats_out",
                   default="sequence_similarity/ba_277/ba_motif_leakage_277.csv")
    p.add_argument("--cell_width", type=float, default=0.42,
                   help="Width in inches of one position column. Rows are "
                        "fixed at 0.062 in, so this sets the cell aspect")
    p.add_argument("--dpi", type=int, default=300,
                   help="300 honours the repo convention; drop it for a "
                        "smaller file, since 277 rows make a tall canvas")
    return p.parse_args()


def cross_arm_motif(ba, var, label_col):
    """Compares the dominant binder residue between the two ligand arms.

    If the LCA binders and the LCA-3-S binders prefer the same residue at a
    position, that position cannot be what distinguishes the two ligands'
    binders, and a pooled sequence-only model can use it for both. Positions
    where the two arms disagree are the only ones carrying ligand-specific
    sequence signal.

    Args:
        ba (pandas.DataFrame): The full cohort.
        var (numpy.ndarray): 0-indexed variable positions.
        label_col (str): Label column.

    Returns:
        pandas.DataFrame: Per position, each arm's dominant binder residue,
        its frequency among that arm's binders, and whether they agree.
    """
    rows = []
    for p in var:
        rec = {"position": int(p) + 1}
        doms = {}
        for lig in ("LCAM", "LCA3S"):
            d = ba[(ba["Ligand"] == lig) & (ba[label_col] == 1)]
            col = d["Sequence"].str[p]
            aa = col.mode().iat[0]
            doms[lig] = aa
            rec[f"{lig}_binder_aa"] = aa
            rec[f"{lig}_binder_frac"] = round(float((col == aa).mean()), 3)
        nb = ba[ba[label_col] == 0]["Sequence"].str[p]
        rec["nonbinder_aa"] = nb.mode().iat[0]
        rec["arms_agree"] = doms["LCAM"] == doms["LCA3S"]
        rec["binder_motif_vs_nonbinder"] = (doms["LCAM"] != rec["nonbinder_aa"]
                                            or doms["LCA3S"] != rec["nonbinder_aa"])
        rows.append(rec)
    return pd.DataFrame(rows)


def shared_motif_identity(ba, var, label_col):
    """Median identity between an LCA binder and an LCA-3-S binder.

    Dual-arm designs contribute one arm to each block with the same sequence,
    so they are excluded: they would score identity 1.0 and say nothing about
    whether the two arms' binders are independently similar.

    Args:
        ba (pandas.DataFrame): The full cohort.
        var (numpy.ndarray): 0-indexed variable positions.
        label_col (str): Label column.

    Returns:
        dict: Median cross-arm binder identity and the pair count it rests on.
    """
    def red(d):
        return np.array([[s[p] for p in var] for s in d["Sequence"]])

    b_lcam = ba[(ba["Ligand"] == "LCAM") & (ba[label_col] == 1)]
    b_lca3s = ba[(ba["Ligand"] == "LCA3S") & (ba[label_col] == 1)]
    shared = set(b_lcam["Sequence"]) & set(b_lca3s["Sequence"])
    a = red(b_lcam[~b_lcam["Sequence"].isin(shared)])
    b = red(b_lca3s[~b_lca3s["Sequence"].isin(shared)])
    vals = [float((a[i] == b[j]).mean())
            for i in range(len(a)) for j in range(len(b))]
    return {"median_identity_lca_binder_vs_lca3s_binder":
            float(np.median(vals)) if vals else float("nan"),
            "n_cross_arm_binder_pairs": len(vals),
            "n_binder_sequences_in_both_arms": len(shared)}


def draw(ba, var, cross, zero_fp, idents, shared, args):
    """Draws the four-block residue grid.

    Args:
        ba (pandas.DataFrame): The full cohort.
        var (numpy.ndarray): 0-indexed variable positions.
        cross (pandas.DataFrame): Output of cross_arm_motif.
        zero_fp (dict): Ligand to list of (position, residue, n_binders).
        idents (dict): Ligand to identity_contrast output.
        shared (dict): Output of shared_motif_identity.
        args (argparse.Namespace): Parsed CLI args.
    """
    blocks = []
    for lig, lab in BLOCKS:
        d = ba[(ba["Ligand"] == lig) & (ba[args.label_col] == lab)]
        blocks.append((lig, lab, d.sort_values("name").reset_index(drop=True)))
    order = pd.concat([d for _, _, d in blocks], ignore_index=True)

    n_seq, n_pos = len(order), len(var)
    grid = np.array([[s[p] for p in var] for s in order["Sequence"]])
    colors = np.array([[AA_COLORS.get(aa, AA_COLORS["X"]) for aa in row]
                       for row in grid])

    # The left margin is a fixed width in inches rather than a fraction, so
    # narrowing the cells cannot squeeze the block captions off the canvas.
    margin_in = 1.9
    fig_w = n_pos * args.cell_width + margin_in + 0.3
    fig = plt.figure(figsize=(fig_w, n_seq * 0.062 + 5.0))
    gs = fig.add_gridspec(1, 1, left=margin_in / fig_w, right=0.995,
                          top=0.945, bottom=0.075)
    ax = fig.add_subplot(gs[0, 0])

    ax.imshow(colors, aspect="auto", interpolation="nearest")
    for r in range(n_seq):
        for c in range(n_pos):
            ax.text(c, r, grid[r, c], ha="center", va="center", fontsize=3.8,
                    fontweight="bold", color=text_color(colors[r, c]))

    edges, acc = [], 0
    for _, _, d in blocks[:-1]:
        acc += len(d)
        edges.append(acc - 0.5)
    for e in edges:
        ax.axhline(e, color="black", lw=1.8)
    for c in range(n_pos - 1):
        ax.axvline(c + 0.5, color="white", lw=0.4, alpha=0.6)

    zfp_all = {p for v in zero_fp.values() for p, _, _ in v}
    xlab = []
    for _, r in cross.iterrows():
        mark = " *" if r.position in zfp_all else ""
        same = "=" if r.arms_agree else "!"
        xlab.append(f"pos{int(r.position)}{mark}\n"
                    f"LCA-B:{r.LCAM_binder_aa} {same} 3S-B:{r.LCA3S_binder_aa}\n"
                    f"NB:{r.nonbinder_aa}")
    ax.set_xticks(range(n_pos))
    ax.set_xticklabels(xlab, fontsize=7, rotation=90)
    ax.set_yticks([])
    ax.tick_params(axis="both", which="both", length=0, pad=2)

    # Each block is named in the margin and closed by a divider, so the blocks
    # carry no colour strip of their own. Text is unclipped by default, which
    # is what lets a caption sit outside the grid's x range.
    start = 0
    for lig, lab, d in blocks:
        ax.text(-0.85, start + len(d) / 2 - 0.5,
                f"{LIGAND_LABEL[lig]} "
                f"{'binder' if lab else 'nonbinder'}\n(n={len(d)})",
                ha="right", va="center", fontsize=10, fontweight="bold",
                color=CLASS_COLOR[lab])
        start += len(d)
    # Placed in figure coordinates rather than as the strip's ylabel, which
    # matplotlib pins at a fixed offset and which the block captions overrun.
    fig.text(0.012, 0.5, f"Arms (n={n_seq})", fontsize=11, rotation=90,
             ha="center", va="center")

    present = sorted({aa for row in grid for aa in row})
    fig.legend(handles=[mpatches.Patch(facecolor=AA_COLORS[aa][:3], label=aa,
                                       edgecolor="grey", linewidth=0.5)
                        for aa in present],
               title="Amino acid", loc="lower left",
               bbox_to_anchor=(0.135, 0.005), bbox_transform=fig.transFigure,
               fontsize=8, ncol=min(len(present), 14), title_fontsize=9)

    agree = int(cross.arms_agree.sum())
    disc = int(cross.binder_motif_vs_nonbinder.sum())
    fig.suptitle(
        f"Amino acid identity at all {n_pos} variable positions, "
        f"{n_seq} bile-acid arms\n"
        f"Column labels: dominant LCA-binder residue, dominant LCA-3-S-binder "
        f"residue ('=' same in both arms, '!' different), dominant nonbinder "
        f"residue; * marks a position carrying a residue that never appears on "
        f"a nonbinder\n"
        f"The two binder blocks agree on the dominant residue at {agree} of "
        f"{n_pos} positions, {disc} positions separate binders from "
        f"nonbinders, and {shared['n_binder_sequences_in_both_arms']} of the "
        f"LCA-3-S binder sequences are also an LCA binder.\n"
        f"Median identity at these positions: "
        f"{idents['LCAM']['median_identity_binder_binder']:.2f} between LCA "
        f"binders, "
        f"{idents['LCA3S']['median_identity_binder_binder']:.2f} between "
        f"LCA-3-S binders, "
        f"{shared['median_identity_lca_binder_vs_lca3s_binder']:.2f} across "
        f"the two arms, against "
        f"{idents['LCAM']['median_identity_binder_nonbinder']:.2f} between a "
        f"binder and a nonbinder",
        fontsize=10.5, y=0.995)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved -> {args.out}")


def main():
    """Computes the motif statistics and draws the summary figure."""
    args = parse_args()
    ba = read_ba_table(args.ba_table)
    ba["Sequence"] = ba["Sequence"].astype(str).str.strip()
    # arm_stats and identity_contrast read a "Label" column; the cohort trains
    # on Label_corr, so the training target is copied over the name they expect
    # rather than passing a second argument through functions shared with
    # ba_conserved_motif.py.
    ba["Label"] = ba[args.label_col].astype(int)
    var = variable_positions(ba["Sequence"].tolist())
    print(f"{len(ba)} arms, {int(ba.Label.sum())} binders, "
          f"{len(var)} variable positions: {[int(p)+1 for p in var]}")

    frames, zero_fp, idents = [], {}, {}
    for lig in ("LCAM", "LCA3S"):
        d = ba[ba["Ligand"] == lig].reset_index(drop=True)
        stats, _, _, zfp = arm_stats(d, var)
        ident = identity_contrast(d.drop_duplicates("Sequence"), var)
        zero_fp[lig], idents[lig] = zfp, ident
        stats.insert(0, "arm", LIGAND_LABEL[lig])
        for k, v in ident.items():
            stats[k] = v
        frames.append(stats)

        sig = stats[stats.fisher_q < 0.05]
        print(f"\n=== {LIGAND_LABEL[lig]} arm: n={len(d)}, "
              f"binders={int(d.Label.sum())} ===")
        print(f"  discriminating positions "
              f"({int(stats.discriminating.sum())}): "
              f"{stats[stats.discriminating].position.tolist()}")
        print(f"  Fisher q < 0.05 ({len(sig)}): {sig.position.tolist()}")
        print(f"  zero-false-positive residues (support >= 5): "
              f"{[f'{aa}{p} (n={n})' for p, aa, n in zfp] or 'none'}")
        print(f"  median identity: binder-binder "
              f"{ident['median_identity_binder_binder']:.3f}, "
              f"nonbinder-nonbinder "
              f"{ident['median_identity_nonbinder_nonbinder']:.3f}, "
              f"binder-nonbinder "
              f"{ident['median_identity_binder_nonbinder']:.3f} "
              f"(Mann-Whitney p = {ident['mannwhitney_p_bb_vs_bn']:.2g})")

    cross = cross_arm_motif(ba, var, args.label_col)
    shared = shared_motif_identity(ba, var, args.label_col)
    print("\n=== LCA binders vs LCA-3-S binders ===")
    print(cross.to_string(index=False))
    print(f"\n  dominant binder residue agrees across arms at "
          f"{int(cross.arms_agree.sum())}/{len(cross)} positions")
    print(f"  median identity between an LCA binder and an LCA-3-S binder "
          f"(excluding the {shared['n_binder_sequences_in_both_arms']} "
          f"sequences present as a binder in both arms, over "
          f"{shared['n_cross_arm_binder_pairs']} pairs): "
          f"{shared['median_identity_lca_binder_vs_lca3s_binder']:.3f}")

    out = pd.concat(frames, ignore_index=True).merge(cross, on="position",
                                                     how="left")
    for k, v in shared.items():
        out[k] = v
    os.makedirs(os.path.dirname(args.stats_out), exist_ok=True)
    out.to_csv(args.stats_out, index=False)
    print(f"\nSaved -> {args.stats_out}")

    draw(ba, var, cross, zero_fp, idents, shared, args)


if __name__ == "__main__":
    main()
