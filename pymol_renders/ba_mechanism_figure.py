#!/usr/bin/env python3
"""Assembles the binding-mechanism figure from the PyMOL panels and the data.

The structures say what the poses look like; the bars underneath say how often
each pose actually does the thing it appears to do, across all 280 arms. A
single rendered frame can show anything, so no claim in the caption rests on
the pictures alone.

Four poses are shown, chosen to span the mechanism:
    LCA-3-S upright   the sulfate anchored on the latch, the decisive case
    LCA upright       the same geometry with only a 3-hydroxyl to offer
    LCA flipped       the tail carboxylate at the site, the 3-OH pointing down
    LCA-3-S flipped   the one arm in the cohort where the sulfate points down

Usage:
    python pymol_renders/ba_mechanism_figure.py --png_dir pymol_renders/mechanism_png \
        --out analysis/ML/ba_binding_mechanism.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import fisher_exact
import numpy as np
import pandas as pd

# This figure names its exemplar arms in code, so it needs the repo root's
# exclusion list to refuse to render an arm the model no longer uses.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ba_exclusions import assert_not_excluded, read_ba_table

C_NUC = "#FFB000"
C_TAIL = "#DC267F"
C_GATE = "#FE6100"
C_LATCH = "#785EF0"

# Panel key: (arm, heading, the one-line mechanism claim).
PANELS = [
    ("lca3s_1047", "LCA-3-S, upright",
     "sulfate up, anchored on Arg116"),
    ("lcam_1047", "LCA, upright",
     "3-hydroxyl up, one weak donor"),
    # Was lcam_0973 until 2026-12-17, when that arm was excluded from the
    # model as a nonspecific binder (ba_excluded_arms.csv). lcam_rs0015 is the
    # replacement: of the ten LCA flipped binders that remain, it sits closest
    # to that stratum's median on latch engagement and on both site distances,
    # so the panel still shows a typical member rather than an extreme one.
    ("lcam_rs0015", "LCA, flipped",
     "carboxylate up, 3-OH points down"),
    ("lca3s_0739", "LCA-3-S, flipped",
     "the only one: sulfate points down"),
]

# Cohort strata for the bars, as (label, ligand prefix, flipped?, binder?).
# None means "do not filter on this".
STRATA = [
    ("LCA-3-S\nupright\nbinder", "lca3s", False, 1),
    ("LCA\nupright\nbinder", "lcam", False, 1),
    ("LCA\nflipped\nbinder", "lcam", True, 1),
    ("LCA-3-S\nflipped\n(all 9)", "lca3s", True, None),
    ("all\nnonbinders", None, None, 0),
]
STRATUM_COLOR = [C_NUC, "#648FFF", C_TAIL, "#FE6100", "#9E9E9E"]

# The four quantities that separate the two poses mechanically, rather than the
# four that best separate binders from nonbinders. Scale turns a role-feature
# occupancy fraction into a percentage; fmt controls the printed value.
BARS = [
    ("d_sc", "Carboxylate or head group to\nArg116 side chain (% frames)",
     100.0, "{:.0f}"),
    ("w_latch_donor", "Donor-mediated water bridge\nto the latch (% frames)",
     100.0, "{:.1f}"),
    # This counts the ligand CARBOXYLATE's salt bridges only. find_carboxylate()
    # in salt_bridge_analysis.py requires an oxygen bonded to one carbon, which
    # excludes a sulfate ester's oxygens by construction, so the feature cannot
    # see the 3-sulfate. In a flipped arm the carboxylate is up at Arg116 and the
    # sulfate is the group anchoring the bottom, so this bar understates flipped
    # anchoring: measured directly, the sulfate holds 96% mean occupancy to
    # Arg79/Arg141/Lys167 across all 9 flipped LCA-3-S arms.
    ("n_saltbridges_gt50pct", "Carboxylate salt bridges above 50%\n(count; sulfate not counted)",
     1.0, "{:.2f}"),
    # Two series, because the single column plotted here before was labelled
    # "fluctuation" while actually holding the spread. gmx rmsf -res emits one
    # RMSF per gate residue (7 values); the table stores their mean, which is
    # the loop's motion amplitude, and their sample SD, which is how unevenly
    # that motion is distributed along the loop. Time is already integrated out
    # by gmx before either reduction, so neither is a per-frame fluctuation.
    # Both are model features (rmsf family, MDI ranks 3 and 4), they are not
    # interchangeable, and at rho 0.93 they tell the same story here, so the
    # panel shows them side by side rather than letting one stand for the other.
    (("Gate (r84-90) mean (A)", "Gate (r84-90) SD (A)"),
     "Gate 84-90 backbone RMSF (A)\nmean over residues, and spread across them",
     1.0, "{:.3f}"),
]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--png_dir", default="pymol_renders/mechanism_png")
    p.add_argument("--frames_json", default="pymol_renders/mechanism_frames/frames.json")
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--role_csv", default="role_features_test/role_features_per_arm_280.csv")
    p.add_argument("--out", default="analysis/ML/ba_binding_mechanism.png")
    return p.parse_args()


def load_cohort(ba_table: str, role_csv: str) -> pd.DataFrame:
    """Joins the feature table to the per-arm role table.

    Args:
        ba_table: Bile-acid feature table CSV.
        role_csv: Per-arm role feature CSV.

    Returns:
        DataFrame with one row per arm, carrying ligand and pose columns.
    """
    d = read_ba_table(ba_table)
    d["arm"] = d["name"].str.split("_").str[:2].str.join("_")
    r = pd.read_csv(role_csv)
    m = d.merge(r, left_on="arm", right_on="key")
    m["lig"] = np.where(m["arm"].str.startswith("lca3s"), "lca3s", "lcam")
    m["flipped"] = m["orient_tail"] > 0.5
    return m


def stratum_rows(m: pd.DataFrame, lig, flipped, label) -> pd.DataFrame:
    """Selects the arms of one stratum.

    Args:
        m: Joined cohort table.
        lig: Ligand prefix "lcam" or "lca3s", or None for both.
        flipped: True, False, or None to ignore pose.
        label: Corrected binder label to match, or None to ignore it.

    Returns:
        The matching rows.
    """
    q = pd.Series(True, index=m.index)
    if lig is not None:
        q &= (m["lig"] == lig)
    if flipped is not None:
        q &= (m["flipped"] == flipped)
    if label is not None:
        q &= (m["Label_corr"] == label)
    return m[q]


def panel_structure(ax, png: str, heading: str, claim: str, info: dict):
    """Draws one rendered pose with its heading and measured distances.

    Args:
        ax: Axes to draw on.
        png: Path to the rendered PNG, or a missing path.
        heading: Short panel heading.
        claim: One-line mechanism claim.
        info: That arm's frame record, or an empty dict if unavailable.
    """
    ax.axis("off")
    if os.path.exists(png):
        ax.imshow(mpimg.imread(png))
    else:
        ax.text(0.5, 0.5, "render unavailable\n(cache not retrieved)",
                ha="center", va="center", fontsize=10, color="#B00020",
                transform=ax.transAxes)
    sub = claim
    if info:
        sub += (f"\nnucleus {info['d_nuc']:.1f} A / tail {info['d_tail']:.1f} A "
                f"from site\nat the site in {info['frac_engaged']:.0%} of frames")
    ax.set_title(f"{heading}\n{sub}", fontsize=9)


def panel_bar(ax, m: pd.DataFrame, col, label: str, scale: float, fmt: str):
    """Draws one or two quantities across the cohort strata.

    Args:
        ax: Axes to draw on.
        m: Joined cohort table.
        col: Column to summarise, or a tuple of two columns to draw as paired
            bars within each stratum. A pair shares one axis, so only pass
            columns in the same units.
        label: Y-axis label.
        scale: Multiplier, for turning an occupancy fraction into a percentage.
        fmt: Format string for the printed value, so a count and a 0.06 A
            RMSF are not both rounded to one decimal.
    """
    cols = col if isinstance(col, tuple) else (col,)
    series, names, ns = [[] for _ in cols], [], []
    errs = [[] for _ in cols]
    for nm, lig, flipped, lab in STRATA:
        rows = stratum_rows(m, lig, flipped, lab)
        for k, c in enumerate(cols):
            v = rows[c] * scale
            series[k].append(v.mean())
            errs[k].append(v.std())
        names.append(nm)
        ns.append(len(rows))
    x = np.arange(len(names))

    # One bar per stratum keeps the stratum colour as the only key. A pair needs
    # to stay readable in the same key, so the second series reuses each
    # stratum's colour and is set apart by hatching rather than by a new hue.
    width = 0.68 if len(cols) == 1 else 0.33
    offs = [0.0] if len(cols) == 1 else [-width / 2, width / 2]
    hatches = [None, "////"]
    for k, c in enumerate(cols):
        ax.bar(x + offs[k], series[k], width, yerr=errs[k], capsize=3,
               color=STRATUM_COLOR, hatch=hatches[k], edgecolor="white",
               linewidth=0.6, error_kw=dict(lw=1, ecolor="black"))
    top = max(mu + e for k in range(len(cols))
              for mu, e in zip(series[k], errs[k]))
    for k in range(len(cols)):
        for xi, v, e, n in zip(x, series[k], errs[k], ns):
            txt = fmt.format(v) + (f"\nn={n}" if k == 0 else "")
            ax.text(xi + offs[k], v + e + top * 0.03, txt, ha="center",
                    va="bottom", fontsize=7.5 if len(cols) == 1 else 6.5)
    if len(cols) > 1:
        ax.legend(handles=[
            Patch(facecolor="#BDBDBD", edgecolor="white", label="mean over residues"),
            Patch(facecolor="#BDBDBD", edgecolor="white", hatch="////",
                  label="SD across residues")],
            fontsize=6.5, loc="upper left", framealpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel(label, fontsize=8.5 if len(cols) > 1 else 9)
    # A percentage cannot exceed 100, so the headroom for the printed labels is
    # taken from the axis rather than by letting an SD push the limit past it.
    ax.set_ylim(0, min(top * 1.42, 100.0) if scale == 100.0 else top * 1.42)
    ax.grid(True, alpha=0.4, axis="y")


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> tuple:
    """Returns a Wilson score interval for a binomial proportion.

    The normal approximation is useless at the sample sizes here (one stratum
    has 9 arms and a single binder), where it can run below zero. Wilson stays
    inside [0, 1] and does not collapse to a zero-width interval at k = 0.

    Args:
        k: Successes.
        n: Trials. Zero returns (0.0, 0.0).
        z: Normal quantile, default 95%.

    Returns:
        (low, high) as fractions.
    """
    if n == 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def panel_pose_rate(ax, m: pd.DataFrame):
    """Draws how often each pose occurs and how often it binds.

    The bars are the experimental binder rate, so the error bars are binomial
    (Wilson 95%) rather than the across-arm SD the other bar panels use: a rate
    over 9 arms and a rate over 126 carry very different weight, and an SD of
    labels would hide that. Fisher's exact test, not a z test, for the same
    reason.

    Args:
        ax: Axes to draw on.
        m: Joined cohort table.
    """
    names = ["LCA", "LCA-3-S", "both ligands"]
    keys = {"LCA": "lcam", "LCA-3-S": "lca3s", "both ligands": None}
    counts, totals = {}, {}
    for name in names:
        key = keys[name]
        sub = m if key is None else m[m["lig"] == key]
        for fl, pose in [(False, "upright"), (True, "flipped")]:
            r = sub[sub["flipped"] == fl]
            counts[(name, pose)] = (int(r["Label_corr"].sum()), len(r))
        tab = [[counts[(name, p_)][0],
                counts[(name, p_)][1] - counts[(name, p_)][0]]
               for p_ in ("upright", "flipped")]
        totals[name] = (fisher_exact(tab)[1], int(sub["flipped"].sum()), len(sub))

    x = np.arange(len(names))
    width = 0.28
    for off, pose, colour, hatch in [(-width / 2, "upright", "#648FFF", None),
                                     (width / 2, "flipped", "#DC267F", "////")]:
        vals, los, his, labs = [], [], [], []
        for name in names:
            k, n = counts[(name, pose)]
            lo, hi = wilson_ci(k, n)
            vals.append(100 * k / n)
            los.append(100 * (k / n - lo))
            his.append(100 * (hi - k / n))
            labs.append(f"{k}/{n}")
        ax.bar(x + off, vals, width, yerr=[los, his], capsize=3, color=colour,
               hatch=hatch, edgecolor="white", linewidth=0.6,
               error_kw=dict(lw=1, ecolor="black"), label=f"{pose} pose")
        for xi, v, h, lab in zip(x, vals, his, labs):
            ax.text(xi + off, v + h + 1.5, f"{v:.1f}%\n{lab}", ha="center",
                    va="bottom", fontsize=7)

    ticks = []
    for name in names:
        pval, nflip, ntot = totals[name]
        ticks.append(f"{name}\n{nflip} of {ntot} arms flipped "
                     f"({100 * nflip / ntot:.1f}%)\nFisher p = {pval:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=8)
    ax.set_ylabel("Experimentally measured\nbinder rate (%)", fontsize=8.5)
    ax.set_ylim(0, 62)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.4, axis="y")


def main():
    """Builds the combined structural and quantitative mechanism figure."""
    args = parse_args()
    # A panel's arm is a hand-picked exemplar standing for a whole stratum, so
    # an excluded arm cannot be dropped silently here the way a table row can:
    # it would either leave an empty panel or illustrate the claim with an arm
    # the model no longer trains on. Fail instead, and make the replacement a
    # deliberate choice.
    assert_not_excluded([arm for arm, _, _ in PANELS],
                        context=f"{os.path.basename(__file__)} PANELS")
    m = load_cohort(args.ba_table, args.role_csv)
    frames = {}
    if os.path.exists(args.frames_json):
        frames = json.load(open(args.frames_json))

    fig = plt.figure(figsize=(17, 14.0))
    fig.set_layout_engine("constrained", rect=(0.005, 0.098, 0.99, 0.892))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.5, 1.0, 0.62])
    for i, (arm, heading, claim) in enumerate(PANELS):
        panel_structure(fig.add_subplot(gs[0, i]), f"{args.png_dir}/{arm}.png",
                        heading, claim, frames.get(arm, {}))
    for j, (col, label, scale, fmt) in enumerate(BARS):
        panel_bar(fig.add_subplot(gs[1, j]), m, col, label, scale, fmt)
    # Spans the full width: it is about the cohort rather than about one
    # quantity, and it is the only panel whose bars are not per-arm means.
    panel_pose_rate(fig.add_subplot(gs[2, :]), m)

    fig.text(
        0.012, 0.092,
        "Structures   gold = polar atoms of the steroid nucleus (LCA 3-hydroxyl, "
        "LCA-3-S 3-sulfate)   magenta = tail carboxylate   orange = gate 84-90, "
        "sphere is Pro88 O   purple = latch 114-118, sphere is Arg116 N.\n"
        "Frames are not hand-picked: of the frames where the nearer end sits "
        "within 4 A of the site, the one drawn is nearest that arm's own median "
        "(nucleus, tail) distance pair, so the pose is typical of its run.\n"
        "Bars   all 280 arms, not just the four drawn; error bars are 1 SD across "
        "arms in the stratum. The donor-mediated route is exactly zero for every "
        "flipped arm because a carboxylate is acceptor-only, so a water bound to it\n"
        "has no hydrogen left for the latch. The salt-bridge count tracks the "
        "carboxylate only and cannot see the 3-sulfate, so it understates how well "
        "a flipped LCA-3-S is anchored: measured directly, its sulfate holds a 96% "
        "salt bridge\nto the basic patch (Arg79, Arg141, Lys167) at the bottom of "
        "the pocket, matching the 97% the carboxylate holds there in an upright arm.\n"
        "Gate panel   gmx rmsf -res gives one RMSF per residue over 84-90; the "
        "solid bar is the mean of those 7 values (how far the loop moves) and the "
        "hatched bar their SD (how unevenly that motion is spread along it). "
        "Neither\nis a per-frame fluctuation: gmx integrates time out before "
        "either reduction. Both rise together in flipped arms (LCA upright to "
        "flipped: mean 0.345 to 0.477 A, spread 0.070 to 0.113 A).\n"
        "Pose panel   how often each pose occurs, and how often it binds. Bars "
        "are the experimental binder rate from Label_corr, so error bars are "
        "binomial (Wilson 95%) rather than the across-arm SD used above: a rate "
        "over 9 arms\nand a rate over 126 are not equally certain. Flipping "
        "roughly halves the binder rate in both ligands, but only the LCA "
        "contrast is significant; LCA-3-S flips too rarely (9 arms, 1 binder) "
        "to resolve.",
        va="top", ha="left", fontsize=8.5)

    fig.suptitle(
        "Two binding mechanisms in one pocket: both poses anchor the bottom and "
        "work the latch, but they swap which end does which, and only an upright "
        "LCA can donate a hydrogen at the site\n"
        "Site is the midpoint of Pro88 O and Arg116 N. All four poses are "
        "superposed on one shared reference core, so the panels share a camera "
        "and differ only in the pose.",
        fontsize=12.5)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")

    for col, label, scale, _fmt in BARS:
        for c in (col if isinstance(col, tuple) else (col,)):
            print(f"\n{c}")
            for (nm, lig, flipped, lab) in STRATA:
                r = stratum_rows(m, lig, flipped, lab)[c] * scale
                print(f"   {nm.replace(chr(10), ' '):28s} n={len(r):3d}  "
                      f"{r.mean():7.3f} +/- {r.std():6.3f}")


if __name__ == "__main__":
    main()
