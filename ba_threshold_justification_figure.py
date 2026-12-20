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

OOF = "analysis/ML/task_perf/ba_task_perf_oof.csv.gz"
NESTED_F1 = "analysis/ML/threshold/ba_threshold_nested.csv"
NESTED_P95 = "analysis/ML/threshold/ba_threshold_nested_precision95.csv"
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
CANDIDATES = [0.34, 0.50, 0.65, 0.75]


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


def nested_summary(path: str, mode: str = "pooled"):
    """Summarises a nested threshold-selection run, if it is on disk.

    Nested selection picks the threshold on inner folds of the training arms
    only, then applies it once to the held-out fold, so its precision is an
    honest prospective estimate rather than one read off the same predictions
    the threshold was chosen from.

    Args:
        path: Path to the run's per-fold CSV.
        mode: Cohort to summarise. These files hold every cohort the run
            covered, so reading one whole would average lcam and lca3s folds
            into a number reported as pooled.

    Returns:
        dict or None: median/IQR of the selected threshold and the held-out
        precision and recall pooled over folds, or None if the file is absent.
    """
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[d["mode"] == mode]
    if d.empty:
        return None
    tp, fp, npos = d.tp_sel.sum(), d.fp_sel.sum(), d.n_pos.sum()
    return dict(median=d.threshold.median(), q1=d.threshold.quantile(0.25),
                q3=d.threshold.quantile(0.75), n_folds=len(d),
                precision=tp / (tp + fp) if tp + fp else float("nan"),
                recall=tp / npos)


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
    ax.annotate(f"chosen\n{chosen:.2f}", xy=(chosen, 20), xytext=(chosen - 0.21, 13),
                fontsize=8, color="0.15",
                arrowprops=dict(arrowstyle="->", color="0.15", lw=1.0))
    ax.set_xlabel("Decision threshold on predicted binding probability", fontsize=9)
    ax.set_ylabel("Percent", fontsize=9)
    ax.set_title("A. Precision rises, recall falls, and precision stops rising "
                 "near 0.75", fontsize=9.5, loc="left")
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
    ap.add_argument("--chosen", type=float, default=0.75)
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
    panel_rate(fig.add_subplot(gs[0, 1]), tp, fp, chosen)
    panel_outcomes(fig.add_subplot(gs[1, 0]), tp, fp, fn, n_pos, chosen)
    panel_ratio(fig.add_subplot(gs[1, 1]), tp, fp, chosen)

    fig.suptitle("Choosing the decision threshold for the pooled bile acid "
                 "binder classifier", fontsize=12, y=0.995)

    n_f1 = nested_summary(NESTED_F1)
    n_p95 = nested_summary(NESTED_P95)
    # Two validations, which say different things and are both needed. Reading
    # a threshold off a curve and scoring it on the same curve is circular, so
    # the first measures that circularity directly; the second asks whether the
    # threshold should be re-selected per campaign at all, and finds it should
    # not.
    opt = selection_optimism(args.oof)
    nested_txt = (
        f"Validation. Choosing the cut on ten of the twenty shuffle seeds and "
        f"measuring it on the other ten, over 40 random splits, selects a median "
        f"{opt['median_pick']:.2f} (10th to 90th percentile "
        f"{opt['p10']:.2f} to {opt['p90']:.2f}) and overstates precision by only "
        f"{100 * opt['mean_gap']:+.2f} percentage points on average "
        f"({100 * opt['p90_gap']:+.2f} at the 90th percentile), so a fixed "
        f"{chosen:.2f} is not an artefact of having read this figure.")
    if n_p95:
        nested_txt += (
            f" Re-selecting the cut per fold is a different and worse procedure: "
            f"nested selection under a 95 percent precision floor "
            f"({n_p95['n_folds']} held-out folds, threshold chosen on inner folds "
            f"of the training arms only) picks a median {n_p95['median']:.2f} but "
            f"ranges from 0.50 to 0.80 and delivers only "
            f"{100 * n_p95['precision']:.1f} percent precision at "
            f"{100 * n_p95['recall']:.1f} percent recall, because precision at a "
            f"high cut is estimated from very few called arms and the inner "
            f"estimate chases that noise. The threshold should therefore be "
            f"fixed once, as it is here, not re-tuned per campaign.")
    f1_txt = ""
    if n_f1:
        f1_txt = (f" For contrast, maximising F1 selects a median "
                  f"{n_f1['median']:.2f} and reaches "
                  f"{100 * n_f1['precision']:.1f} percent precision at "
                  f"{100 * n_f1['recall']:.1f} percent recall, the opposite "
                  f"operating point and the one shipped before this analysis.")

    caption = [
        f"All panels use the stored out-of-fold predictions of the production "
        f"pooled model: {int(n_pos)} true binders among 277 arms, 7-fold "
        f"StratifiedGroupKFold grouped at 0.875 sequence identity so no design "
        f"family spans a fold, repeated over {n_seeds} shuffle seeds. Every arm "
        f"is scored by a model fitted without it. Counts are one full pass over "
        f"the cohort, averaged across seeds; bands in A are plus or minus one "
        f"standard deviation across seeds.",

        f"(A) Precision at {chosen:.2f} is "
        f"{100 * at(pc, chosen):.1f} plus or minus {100 * at(pc_sd, chosen):.1f} "
        f"percent, against {100 * at(pc, 0.50):.1f} percent at the 0.50 default "
        f"and {100 * at(pc, 0.34):.1f} percent at the F1-optimal 0.34. Precision "
        f"is flat from {chosen:.2f} to 0.80 "
        f"({100 * at(pc, 0.80):.1f} percent) while recall keeps falling, so "
        f"{chosen:.2f} is the highest cut that still buys precision. 0.50 is "
        f"scikit-learn's default rather than a choice, and this model is not "
        f"calibrated at it: arms scoring 0.40 to 0.50 are binders 65 percent of "
        f"the time.",

        f"(B) The difference quotient between thresholds {STEP:.2f} apart. Read "
        f"right to left: lowering the cut from 0.50 to 0.45 buys an extra binder "
        f"for well under one wasted assay, whereas below 0.34 the price passes "
        f"three. Above {chosen:.2f} the curve is the argument against going "
        f"higher, since further tightening gives up binders for precision that "
        f"is no longer improving.",

        f"(C) At {chosen:.2f} a pass finds {at(mtp, chosen):.0f} of the "
        f"{int(n_pos)} binders while spending {at(mfp, chosen):.1f} assay slots "
        f"on nonbinders, against {at(mtp, 0.50):.0f} found and "
        f"{at(mfp, 0.50):.1f} wasted at 0.50. The tightening costs "
        f"{at(mtp, 0.50) - at(mtp, chosen):.0f} binders and saves "
        f"{at(mfp, 0.50) - at(mfp, chosen):.1f} wasted assays, which is the "
        f"trade the campaign has to be willing to make.",

        f"(D) Any threshold is equivalent to a claim about R, how many wasted "
        f"assay slots one missed binder is worth. No panel can supply R: it is "
        f"set by the cost of a well and a day against the cost of a design that "
        f"is never revisited. What the panel does supply is the consequence of "
        f"each value, and the implied rate at {chosen:.2f} is deliberately "
        f"extreme.",

        nested_txt + f1_txt,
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
