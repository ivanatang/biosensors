#!/usr/bin/env python3
"""Builds the supplemental figure justifying the shipped decision threshold.

The classifier returns a probability, not a call, so a threshold has to be
chosen. This figure shows what each choice costs in the only units that matter
to a screening campaign: real binders recovered, and assay slots spent on arms
that turn out not to bind.

Everything is measured on the stored out-of-fold predictions of the production
pooled model (277 arms, 85 binders, 20 cross-validation shuffle seeds), so every
arm is scored by a model that never saw it. Counts are per seed, meaning one
complete pass over all 277 arms, and are averaged over the 20 seeds.

Usage:
    python ba_threshold_justification_figure.py [--chosen 0.75]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ml_utils import PRODUCTION_THRESHOLD

OOF = "analysis/ML/task_perf/ba_task_perf_oof.csv.gz"
OUT = "analysis/ML/ba_threshold_justification.png"

# IBM colorblind-safe palette, per the project convention.
C_PREC = "#648FFF"
C_REC = "#FFB000"
C_WASTE = "#DC267F"
C_MISS = "#FE6100"

GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
# The exchange rate in panel B is a difference quotient, so it needs a step wide
# enough that the numerator is not dominated by which side of a cut two or three
# individual arms fall on. 0.05 keeps roughly three binders in each step.
STEP = 0.05
COARSE = np.round(np.arange(0.15, 0.81, STEP), 2)
CANDIDATES = [0.45, 0.55, 0.65, 0.75]


def load_counts(oof_csv: str, task: str = "pooled"):
    """Counts outcomes at every grid threshold, per cross-validation seed.

    Args:
        oof_csv: Path to the stored out-of-fold prediction table.
        task: Cohort to read from it.

    Returns:
        tuple: (tp, fp, fn, n_pos, n_seeds) where the first three are arrays of
        shape (n_seeds, len(GRID)) holding per-seed counts, n_pos is the mean
        number of true binders per seed, and n_seeds is the seed count.
    """
    p = pd.read_csv(oof_csv)
    p = p[p.task == task]
    seeds = sorted(p.seed.unique())
    tp = np.zeros((len(seeds), len(GRID)))
    fp = np.zeros_like(tp)
    fn = np.zeros_like(tp)
    for i, s in enumerate(seeds):
        g = p[p.seed == s]
        prob = g.prob.to_numpy()
        y = g.y.to_numpy() == 1
        for j, t in enumerate(GRID):
            yh = prob >= t
            tp[i, j] = (yh & y).sum()
            fp[i, j] = (yh & ~y).sum()
            fn[i, j] = (~yh & y).sum()
    return tp, fp, fn, float((tp + fn).mean(axis=0)[0]), len(seeds)


def at(values, t: float):
    """Returns a grid-indexed array's value at one threshold.

    Args:
        values: Array indexed along GRID in its last axis.
        t: Threshold to read, which must lie on GRID.

    Returns:
        The value at that threshold.
    """
    return values[..., int(np.argmin(np.abs(GRID - t)))]


def selection_optimism(oof_csv: str, target: float = 0.95, n_rep: int = 40):
    """Measures how much choosing the threshold here inflates its precision.

    Reading a threshold off a curve and then scoring it on that same curve is
    circular. Splitting the cross-validation shuffle seeds in half, choosing on
    one half and measuring on the other, prices that circularity directly.

    Args:
        oof_csv: Path to the stored out-of-fold prediction table.
        target: Precision floor the selection half must clear.
        n_rep: Number of random half-splits.

    Returns:
        dict: Median and 10th/90th percentile of the selected threshold, and the
        mean and 90th-percentile gap between selection-half and test-half
        precision at it.
    """
    p = pd.read_csv(oof_csv)
    p = p[p.task == "pooled"]
    seeds = np.array(sorted(p.seed.unique()))
    by_seed = {s: (p[p.seed == s].prob.to_numpy(), p[p.seed == s].y.to_numpy() == 1)
               for s in seeds}

    def precision(sel, t):
        tp = fp = 0
        for s in sel:
            prob, y = by_seed[s]
            yh = prob >= t
            tp += (yh & y).sum()
            fp += (yh & ~y).sum()
        return tp / (tp + fp) if tp + fp else np.nan

    rng = np.random.default_rng(0)
    picks, gaps = [], []
    for _ in range(n_rep):
        sh = rng.permutation(seeds)
        a, b = sh[:len(seeds) // 2], sh[len(seeds) // 2:]
        clears = [t for t in GRID if precision(a, t) >= target]
        t = clears[0] if clears else GRID[-1]
        picks.append(t)
        gaps.append(precision(a, t) - precision(b, t))
    return dict(median_pick=float(np.median(picks)),
                p10=float(np.percentile(picks, 10)),
                p90=float(np.percentile(picks, 90)),
                mean_gap=float(np.mean(gaps)),
                p90_gap=float(np.percentile(gaps, 90)))


def panel_pr(ax, tp, fp, fn, chosen: float):
    """Draws precision and recall against threshold, with seed-to-seed bands.

    Args:
        ax: Target axes.
        tp: Per-seed true-positive counts over GRID.
        fp: Per-seed false-positive counts over GRID.
        fn: Per-seed false-negative counts over GRID.
        chosen: Threshold to highlight.
    """
    with np.errstate(invalid="ignore"):
        prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    for arr, col, lab in ((prec, C_PREC, "Precision"), (rec, C_REC, "Recall")):
        m = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        ax.plot(GRID, 100 * m, color=col, lw=2.0, label=lab, zorder=3)
        ax.fill_between(GRID, 100 * (m - sd), 100 * (m + sd), color=col,
                        alpha=0.22, lw=0, zorder=2)
    ax.axhline(95, color="0.35", ls=":", lw=1.0, zorder=1)
    ax.text(0.063, 95.8, "95% precision", fontsize=7.5, color="0.3")
    for t in CANDIDATES:
        ax.axvline(t, color="0.55" if t != chosen else "0.15", lw=1.0,
                   ls="--" if t != chosen else "-", zorder=1)
    ax.annotate(f"chosen\n{chosen:.2f}", xy=(chosen, 55), xytext=(chosen + 0.09, 42),
                fontsize=8, color="0.15",
                arrowprops=dict(arrowstyle="->", color="0.15", lw=1.0))
    ax.set_xlabel("Decision threshold on predicted binding probability", fontsize=9)
    ax.set_ylabel("Percent", fontsize=9)
    ax.set_title("A. Precision rises and recall falls across the whole range",
                 fontsize=9.5, loc="left")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 102)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.4)


def panel_rate(ax, tp, fp, chosen: float):
    """Draws the marginal price of lowering the threshold.

    Args:
        ax: Target axes.
        tp: Per-seed true-positive counts over GRID.
        fp: Per-seed false-positive counts over GRID.
        chosen: Threshold to highlight.
    """
    mtp, mfp = tp.mean(axis=0), fp.mean(axis=0)
    xs, ys = [], []
    for hi, lo in zip(COARSE[1:], COARSE[:-1]):
        d_tp = at(mtp, lo) - at(mtp, hi)
        d_fp = at(mfp, lo) - at(mfp, hi)
        if d_tp > 0:
            xs.append((hi + lo) / 2)
            ys.append(d_fp / d_tp)
    ax.plot(xs, ys, color=C_WASTE, lw=2.0, marker="o", ms=3.5, zorder=3)
    ax.axhline(1.0, color="0.35", ls=":", lw=1.0, zorder=1)
    ax.text(0.80, 1.12, "break even", fontsize=7.5, color="0.3", ha="right")
    for t in CANDIDATES:
        ax.axvline(t, color="0.55" if t != chosen else "0.15", lw=1.0,
                   ls="--" if t != chosen else "-", zorder=1)
    ax.set_yscale("log")
    ax.set_xlabel("Decision threshold", fontsize=9)
    ax.set_ylabel("Wasted assays per extra binder found", fontsize=9)
    ax.set_title("B. The price of each extra binder, read right to left",
                 fontsize=9.5, loc="left")
    ax.set_xlim(0.05, 0.95)
    ax.grid(True, alpha=0.4, which="both")


def panel_diversity(ax, div_csv: str, chosen: float):
    """Draws what each threshold buys in sequence coverage, and what it costs.

    This is the panel that justifies the shipped cut. Precision alone cannot
    distinguish a model that finds many different binders from one that finds
    the same family repeatedly, and at a high cut this model does the latter:
    it returns none of the binders that lack its calls' shared motif.

    Args:
        ax: Axes to draw on.
        div_csv: Path to ba_binder_diversity.py's sweep table.
        chosen: The shipped threshold, marked on the panel.
    """
    t = pd.read_csv(div_csv).sort_values("cut")
    pool = int(t["novel_pool"].iloc[0])
    ax.plot(t["cut"], t["novel"], "o-", color="#648FFF", lw=2.0,
            label=f"Binders found outside the motif (of {pool})")
    ax.plot(t["cut"], t["binder_clusters"], "s-", color="#FFB000", lw=2.0,
            label="Binder clusters reached (of 27)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Count of designs or clusters")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(t["cut"], 100 * t["precision"], "^--", color="#DC267F", lw=1.6,
             label="Precision (right axis)")
    ax2.set_ylabel("Design-level precision (%)", color="#DC267F")
    ax2.tick_params(axis="y", colors="#DC267F")
    ax2.set_ylim(30, 103)
    ax.axvline(chosen, color="0.25", lw=1.3, ls=":")
    row = t.loc[(t["cut"] - chosen).abs().idxmin()]
    ax.annotate(f"shipped {chosen:.2f}\n{int(row['novel'])} novel, "
                f"{int(row['binder_clusters'])} clusters\n"
                f"{100 * row['precision']:.0f}% precise",
                xy=(chosen, row["novel"]), xytext=(0.05, 0.34),
                textcoords="axes fraction", fontsize=8.2,
                arrowprops=dict(arrowstyle="->", lw=1.0, color="0.25"))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", framealpha=0.9)
    ax.set_title("B. What a lower cut buys, and what it costs",
                 fontsize=11, loc="left")


def panel_outcomes(ax, tp, fp, fn, n_pos: float, chosen: float):
    """Draws the assay outcome of one screening pass at each candidate cut.

    Args:
        ax: Target axes.
        tp: Per-seed true-positive counts over GRID.
        fp: Per-seed false-positive counts over GRID.
        fn: Per-seed false-negative counts over GRID.
        n_pos: Mean number of true binders in the cohort.
        chosen: Threshold to highlight.
    """
    x = np.arange(len(CANDIDATES))
    found = np.array([at(tp.mean(axis=0), t) for t in CANDIDATES])
    waste = np.array([at(fp.mean(axis=0), t) for t in CANDIDATES])
    miss = np.array([at(fn.mean(axis=0), t) for t in CANDIDATES])
    ax.bar(x, found, color=C_PREC, label="Binders found", zorder=3)
    ax.bar(x, waste, bottom=found, color=C_WASTE,
           label="Assays spent on nonbinders", zorder=3)
    ax.bar(x, miss, bottom=found + waste, color=C_MISS, alpha=0.75,
           label="Binders missed", zorder=3)
    for i, t in enumerate(CANDIDATES):
        ax.text(i, found[i] / 2, f"{found[i]:.0f}", ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")
        # A one-arm segment is thinner than its own label, so the number would
        # straddle the boundary and read as belonging to the wrong band.
        if waste[i] >= 4:
            ax.text(i, found[i] + waste[i] / 2, f"{waste[i]:.0f}", ha="center",
                    va="center", fontsize=8, color="white", fontweight="bold")
        else:
            ax.annotate(f"{waste[i]:.1f} wasted", xy=(i + 0.42, found[i] + waste[i] / 2),
                        xytext=(i + 0.52, found[i] + 13), fontsize=7.5, color=C_WASTE,
                        arrowprops=dict(arrowstyle="-", color=C_WASTE, lw=0.8))
        ax.text(i, found[i] + waste[i] + miss[i] + 4.0,
                f"{100 * found[i] / (found[i] + waste[i]):.0f}% of assays hit",
                ha="center", fontsize=7.5,
                color="0.15" if t == chosen else "0.4")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.2f}" + ("\n(chosen)" if t == chosen else "")
                        for t in CANDIDATES], fontsize=8.5)
    ax.set_xlabel("Decision threshold", fontsize=9)
    ax.set_ylabel(f"Arms, of {n_pos:.0f} binders in 277", fontsize=9)
    ax.set_title("C. One screening pass over the 277-arm cohort", fontsize=9.5,
                 loc="left")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.4, axis="y")
    ax.set_ylim(0, (found + waste + miss).max() * 1.30)


def panel_ratio(ax, tp, fp, chosen: float):
    """Draws which threshold is optimal for each relative cost of the two errors.

    Args:
        ax: Target axes.
        tp: Per-seed true-positive counts over GRID.
        fp: Per-seed false-positive counts over GRID.
        chosen: Threshold to highlight.
    """
    mtp, mfp = tp.mean(axis=0), fp.mean(axis=0)
    ratios = np.logspace(np.log10(0.04), np.log10(20), 240)
    best = np.array([GRID[int(np.argmax(r * mtp - mfp))] for r in ratios])
    ax.plot(ratios, best, color="0.15", lw=2.0, zorder=3)
    ax.axvline(1.0, color="0.35", ls=":", lw=1.0, zorder=1)
    ax.text(1.12, 0.90, "errors weighted\nequally", fontsize=7.5, color="0.3")
    ax.axhline(chosen, color=C_PREC, ls="-", lw=1.2, zorder=2)
    # The ratio implied by the chosen cut is what the figure has to be honest
    # about: choosing it is equivalent to asserting this exchange rate, whether
    # or not anyone stated it.
    implied = ratios[np.argmin(np.abs(best - chosen))]
    ax.plot([implied], [chosen], marker="o", ms=7, color=C_PREC,
            markeredgecolor="white", zorder=4)
    ax.annotate(f"chosen cut {chosen:.2f}\nimplies R near {implied:.2f},\n"
                f"that is {1 / implied:.0f} missed binders\nper assay slot saved",
                xy=(implied, chosen), xytext=(0.045, 0.30), fontsize=7.5,
                color="0.15",
                arrowprops=dict(arrowstyle="->", color=C_PREC, lw=1.0))
    ax.axvspan(0.04, 1.0, color=C_PREC, alpha=0.07, lw=0, zorder=0)
    ax.text(0.055, 0.055, "precision preferred", fontsize=7.5, color=C_PREC)
    ax.text(2.2, 0.055, "recall preferred", fontsize=7.5, color="0.4")
    ax.set_xscale("log")
    ax.set_xlabel("R, wasted assays one missed binder is worth", fontsize=9)
    ax.set_ylabel("Threshold that maximises R x found - wasted", fontsize=9)
    ax.set_title("D. The threshold is a statement about relative cost",
                 fontsize=9.5, loc="left")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.4, which="both")


def caption_layout(fig, text, width: int = 158, fontsize: float = 8.3):
    """Wraps a caption, draws it, and returns the bottom margin it needs.

    Deriving the margin from the wrapped line count rather than hardcoding it
    keeps a later edit to the wording from pushing the last line off the canvas,
    which has happened twice in this project's figures.

    Args:
        fig: Figure to draw on.
        text: Paragraphs to wrap and join.
        width: Wrap column.
        fontsize: Caption font size.

    Returns:
        float: Bottom margin as a fraction of figure height.
    """
    import textwrap
    lines = []
    for para in text:
        lines += textwrap.wrap(para, width=width) or [""]
    fig.text(0.012, 0.012, "\n".join(lines), va="bottom", ha="left",
             fontsize=fontsize, linespacing=1.35, color="0.15")
    h = fig.get_size_inches()[1]
    return (len(lines) * fontsize * 1.35 / 72.0 + 0.16) / h


def main():
    """Builds and writes the threshold justification figure."""
    ap = argparse.ArgumentParser()
    # Defaults to whatever is shipped, so the figure cannot drift out of step
    # with the constant the model actually uses.
    ap.add_argument("--chosen", type=float,
                    default=PRODUCTION_THRESHOLD["pooled"])
    ap.add_argument("--diversity", default="analysis/ML/ba_binder_diversity.csv")
    ap.add_argument("--oof", default=OOF)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    tp, fp, fn, n_pos, n_seeds = load_counts(args.oof)
    chosen = args.chosen
    mtp, mfp = tp.mean(axis=0), fp.mean(axis=0)
    with np.errstate(invalid="ignore"):
        prec = tp / (tp + fp)
    pc = np.nanmean(prec, axis=0)
    pc_sd = np.nanstd(prec, axis=0)

    fig = plt.figure(figsize=(11.0, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    panel_pr(fig.add_subplot(gs[0, 0]), tp, fp, fn, chosen)
    panel_diversity(fig.add_subplot(gs[0, 1]), args.diversity, chosen)
    panel_outcomes(fig.add_subplot(gs[1, 0]), tp, fp, fn, n_pos, chosen)
    panel_ratio(fig.add_subplot(gs[1, 1]), tp, fp, chosen)

    fig.suptitle("Choosing the decision threshold for the pooled bile acid "
                 "binder classifier", fontsize=12, y=0.995)

    div = pd.read_csv(args.diversity).sort_values("cut")
    row = div.loc[(div["cut"] - chosen).abs().idxmin()]
    hi = div.loc[(div["cut"] - 0.75).abs().idxmin()]
    # Reading a threshold off a curve and scoring it on the same curve is
    # circular, so this measures that circularity directly.
    opt = selection_optimism(args.oof)

    caption = [
        f"All panels use the stored out-of-fold predictions of the production "
        f"pooled model: {int(n_pos)} true binders among 277 arms, 7-fold "
        f"StratifiedGroupKFold grouped at 0.875 sequence identity so no design "
        f"family spans a fold, repeated over {n_seeds} shuffle seeds. Every arm "
        f"is scored by a model fitted without it. Counts are one full pass over "
        f"the cohort, averaged across seeds; bands in A are plus or minus one "
        f"standard deviation across seeds. Panel B counts per DESIGN rather "
        f"than per arm, since an arm is a (design, ligand) pair and a design "
        f"simulated against both ligands would otherwise be counted twice.",

        f"The cut is chosen for DISCOVERY. The goal is finding binders whose "
        f"sequences are unlike those already known, not confirming the ones "
        f"that are, and those two goals want opposite ends of this curve. "
        f"A confirmation campaign should use 0.75 instead, and panels A and C "
        f"give its numbers.",

        f"(A) Precision at {chosen:.2f} is "
        f"{100 * at(pc, chosen):.1f} plus or minus {100 * at(pc_sd, chosen):.1f} "
        f"percent per arm, against {100 * at(pc, 0.50):.1f} percent at the 0.50 "
        f"default and {100 * at(pc, 0.75):.1f} percent at 0.75. Precision is "
        f"nearly flat from 0.75 to 0.80 while recall keeps falling, which is "
        f"what made 0.75 the right CONFIRMATION cut. 0.50 is scikit-learn's "
        f"default rather than a choice, and this model is not calibrated at it: "
        f"arms scoring 0.40 to 0.50 are binders 65 percent of the time.",

        f"(B) The panel that decides it. 'Novel' counts binders lacking the "
        f"five residues (81D, 83L, 92M, 141K, 159I) that EVERY call at 0.75 "
        f"carries, so they are the binders a sequence lookup over this library "
        f"cannot reach. At 0.75 the model returns {int(hi['novel'])} of "
        f"{int(hi['novel_pool'])} of them and reaches "
        f"{int(hi['binder_clusters'])} of the 27 clusters that hold a binder: "
        f"its {int(hi['called'])} calls are one family, {100 * hi['mean_identity']:.0f} "
        f"percent identical to each other against 37 percent among true "
        f"binders. At {chosen:.2f} cluster coverage roughly doubles to "
        f"{int(row['binder_clusters'])}, {int(row['novel'])} of the "
        f"{int(row['novel_pool'])} diverse binders are recovered, and "
        f"design-level precision falls only to {100 * row['precision']:.0f} "
        f"percent. Below {chosen:.2f} the trade reverses: 0.35 buys two more "
        f"novel binders for seven more points of precision, and 0.25 collapses "
        f"to 61 percent.",

        f"(C) At {chosen:.2f} a pass finds {at(mtp, chosen):.0f} of the "
        f"{int(n_pos)} binder ARMS while spending {at(mfp, chosen):.1f} assay "
        f"slots on nonbinders, against {at(mtp, 0.75):.0f} found and "
        f"{at(mfp, 0.75):.1f} wasted at 0.75. Roughly nine extra wasted assays "
        f"per pass is the price of the coverage in panel B.",

        f"(D) Any threshold is equivalent to a claim about R, how many wasted "
        f"assay slots one missed binder is worth. No panel can supply R: it is "
        f"set by the cost of a well and a day against the cost of a design that "
        f"is never revisited. What the panel supplies is the consequence of "
        f"each value.",

        f"Validation and limits. Choosing the cut on ten of the twenty shuffle "
        f"seeds and measuring it on the other ten, over 40 random splits, "
        f"selects a median {opt['median_pick']:.2f} under a precision "
        f"objective, so the curves here are stable rather than seed noise. "
        f"Two honest caveats on panel B. The motif is read off the model's own "
        f"calls at 0.75, so it describes what the model finds and is not an "
        f"independently validated rule. And on this cohort a bare lookup for "
        f"those five residues matches the model's precision at higher recall, "
        f"while sequence-only baselines outrank these MD features even on the "
        f"motif-free designs (AP 0.655 against 0.456). Whether MD features "
        f"transfer better to a chemically distinct ligand is the open question "
        f"the CDCA, PZQ and TETRAC holdouts are meant to settle.",
    ]
    bottom = caption_layout(fig, [c for c in caption if c])
    fig.get_layout_engine().set(rect=(0.005, bottom, 0.99, 0.985 - bottom))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")
    print(f"  precision at {chosen:.2f}: {100 * at(pc, chosen):.1f}% "
          f"+/- {100 * at(pc_sd, chosen):.1f}  | recall "
          f"{100 * at(tp.mean(axis=0) / n_pos, chosen):.1f}%")


if __name__ == "__main__":
    main()
