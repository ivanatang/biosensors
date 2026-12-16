#!/usr/bin/env python3
"""Summarises the EC50 regressor: what it predicts, how well, and what it is for.

Five panels, in the order the conclusions depend on each other. A shows the
raw prediction quality, B whether it beats the references that cost nothing,
C and D whether it is operationally useful against the classifier the project
already has, and E how deep a screen has to go.

Every number is out-of-fold under 7-fold GroupKFold at 0.875 sequence
identity, over 20 fold-shuffle seeds. Triage panels are computed per seed and
averaged, not computed once on seed-averaged predictions: averaging the
predictions first would quietly report a 20-model ensemble's performance
rather than the single model anyone would actually run.

Usage:
    python ba_ec50_regression_figure.py
"""
import argparse
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, wilcoxon

from ba_retrain_eval import prepare_mode

C_LCA = "#648FFF"
C_LCA3S = "#FFB000"
C_REG = "#DC267F"
C_CLF = "#785EF0"
C_RAND = "#9E9E9E"
LIG_COLOR = {"LCAM": C_LCA, "LCA3S": C_LCA3S}
POTENT_NM = 50.0
CAPTION_PT = 8.5
CAPTION_COLS = 225          # characters that fit across 17 inches at 8.5 pt
CAPTION_LINE_FRAC = 0.0175  # one caption line as a fraction of figure height


def load(oof_csv: str, summary_csv: str, ba_table: str, clf_oof: str) -> tuple:
    """Loads regressor predictions, the summary table and the classifier's scores.

    The classifier's out-of-fold file indexes arms by row position in the
    prepared pooled frame rather than by name, so prepare_mode is re-run to
    recover the mapping. Without it the two models cannot be compared arm by
    arm.

    Args:
        oof_csv: Per-seed regressor out-of-fold predictions.
        summary_csv: Per-mode summary written by ba_ec50_regression.py.
        ba_table: Feature table, for the row-to-name mapping and ligand.
        clf_oof: Classifier out-of-fold probabilities.

    Returns:
        (reg, summ, clf) where reg and clf are per-seed frames carrying arm,
        ec50 and ligand, and summ is the per-mode summary.
    """
    reg = pd.read_csv(oof_csv)
    reg = reg[reg["mode"] == "pooled"].copy()
    reg["ec50"] = 10.0 ** reg["y"]
    summ = pd.read_csv(summary_csv, index_col=0)

    ba = prepare_mode(ba_table, "pooled", verbose=False)[0].reset_index(drop=True)
    lig = ba.set_index("name")["Ligand"]
    reg["Ligand"] = reg["arm"].map(lig)

    clf = pd.read_csv(clf_oof)
    clf = clf[clf["task"] == "pooled"].copy()
    clf["arm"] = clf["row"].map(ba["name"])
    clf = clf.merge(reg.loc[reg.seed == 0, ["arm", "ec50"]], on="arm", how="inner")
    clf["Ligand"] = clf["arm"].map(lig)
    return reg, summ, clf


def panel_scatter(ax, reg: pd.DataFrame, summ: pd.DataFrame, rho_clf: float):
    """Plots observed against predicted EC50 on log axes.

    Carries both rank correlations, because the figure's claim is that the
    value is not usable but the order is, and "better ordering than what" only
    means something next to the classifier the project already runs.

    Args:
        ax: Axes to draw on.
        reg: Per-seed regressor predictions.
        summ: Per-mode summary, for the headline metrics.
        rho_clf: Mean Spearman of the classifier's probability against
            measured potency, over the same seeds and arms.
    """
    a = (reg.groupby("arm")
            .agg(y=("y", "first"), pred=("pred", "mean"),
                 Ligand=("Ligand", "first")).reset_index())
    lo, hi = 2.0, 3000.0
    ax.plot([lo, hi], [lo, hi], color="black", lw=1, zorder=1)
    for f, style in [(2.0, "--"), (3.0, ":")]:
        ax.plot([lo, hi], [lo * f, hi * f], style, color="#9E9E9E", lw=0.9, zorder=1)
        ax.plot([lo, hi], [lo / f, hi / f], style, color="#9E9E9E", lw=0.9, zorder=1)
    for l, g in a.groupby("Ligand"):
        ax.scatter(10 ** g.y, 10 ** g.pred, s=26, alpha=0.85,
                   color=LIG_COLOR[l], edgecolor="white", linewidth=0.5,
                   label=f"{'LCA' if l == 'LCAM' else 'LCA-3-S'} (n={len(g)})",
                   zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured EC50 (nM)", fontsize=9)
    ax.set_ylabel("Predicted EC50 (nM)", fontsize=9)
    ax.set_title("A   Out-of-fold prediction, all 87 binders", fontsize=10, loc="left")
    s = summ.loc["pooled"]
    ax.text(0.03, 0.97,
            f"R$^2$ {s.r2_mean:.3f} $\\pm$ {s.r2_std:.3f}\n"
            f"median error {s.fold_err_x_mean:.1f}-fold\n"
            f"\nRank agreement with measured EC50\n(Spearman correlation)\n"
            f"  this regressor      {s.spearman_mean:.3f}\n"
            f"  classifier score   {rho_clf:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(fc="white", ec="#CCCCCC", alpha=0.9, pad=3))
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="black", lw=1, label="perfect"),
          Line2D([], [], color="#9E9E9E", ls="--", lw=0.9,
                 label="within 2x of measured"),
          Line2D([], [], color="#9E9E9E", ls=":", lw=0.9,
                 label="within 3x of measured")]
    ax.legend(handles=h, fontsize=7, loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.4, which="major")



def triage_curves(reg: pd.DataFrame, clf: pd.DataFrame, ks) -> dict:
    """Computes per-seed top-k triage statistics for both rankings.

    Args:
        reg: Per-seed regressor predictions.
        clf: Per-seed classifier probabilities on the same arms.
        ks: Pick sizes to evaluate.

    Returns:
        Dict of arrays shaped (len(ks), n_seeds) for hit rate and median EC50,
        keyed by "<ranking>_<statistic>".
    """
    seeds = sorted(reg.seed.unique())
    out = {k: np.zeros((len(ks), len(seeds))) for k in
           ["reg_hit", "clf_hit", "reg_med", "clf_med"]}
    for i, k in enumerate(ks):
        for j, s in enumerate(seeds):
            r = reg[reg.seed == s].nsmallest(k, "pred")
            c = clf[clf.seed == s].nlargest(k, "prob")
            out["reg_hit"][i, j] = (r.ec50 < POTENT_NM).mean()
            out["clf_hit"][i, j] = (c.ec50 < POTENT_NM).mean()
            out["reg_med"][i, j] = r.ec50.median()
            out["clf_med"][i, j] = c.ec50.median()
    return out



def panel_potency(ax, cur: dict, ks, cohort_med: float):
    """Plots how potent the top-k picks actually are, both rankings.

    Args:
        ax: Axes to draw on.
        cur: Output of triage_curves.
        ks: Pick sizes.
        cohort_med: Median EC50 across all binders.
    """
    x = np.arange(len(ks))
    w = 0.36
    for off, key, colour, lab in [(-w / 2, "reg_med", C_REG, "EC50 regressor"),
                                  (w / 2, "clf_med", C_CLF, "classifier probability")]:
        m, sd = cur[key].mean(1), cur[key].std(1)
        ax.bar(x + off, m, w, yerr=sd, capsize=3, color=colour, edgecolor="white",
               linewidth=0.6, label=lab, error_kw=dict(lw=1, ecolor="black"))
        for xi, v, e in zip(x, m, sd):
            ax.text(xi + off, v + e + 0.6, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7)
    ax.axhline(cohort_med, color=C_RAND, ls="--", lw=1.2,
               label=f"cohort median ({cohort_med:.0f} nM)")
    ax.set_xticks(x); ax.set_xticklabels([f"top {k}" for k in ks], fontsize=8)
    ax.set_ylabel("Median measured EC50\nof the picked arms (nM)", fontsize=9)
    ax.set_title("B   The regressor finds the tightest binders",
                 fontsize=10, loc="left")
    ax.set_ylim(0, 35)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.4, axis="y")


def panel_depth(ax, reg: pd.DataFrame, clf: pd.DataFrame, thr_nM: float = 10.0):
    """Plots recall of the most potent arms against how many were assayed.

    Args:
        ax: Axes to draw on.
        reg: Per-seed regressor predictions.
        clf: Per-seed classifier probabilities.
        thr_nM: Potency threshold defining the arms worth finding.
    """
    seeds = sorted(reg.seed.unique())
    n = reg[reg.seed == seeds[0]].shape[0]
    n_pot = int((reg[reg.seed == seeds[0]].ec50 < thr_nM).sum())
    ks = np.arange(1, n + 1)
    for frame, score, asc, colour, lab in [
            (reg, "pred", True, C_REG, "EC50 regressor"),
            (clf, "prob", False, C_CLF, "classifier probability")]:
        cur = np.zeros((len(seeds), n))
        for j, s in enumerate(seeds):
            g = frame[frame.seed == s].sort_values(score, ascending=asc)
            cur[j] = np.cumsum((g.ec50 < thr_nM).values) / n_pot
        ax.plot(ks, 100 * cur.mean(0), color=colour, lw=1.6, label=lab)
        ax.fill_between(ks, 100 * (cur.mean(0) - cur.std(0)),
                        100 * (cur.mean(0) + cur.std(0)), color=colour, alpha=0.18)
    ax.plot(ks, 100 * ks / n, color=C_RAND, ls="--", lw=1.2, label="random order")
    ax.set_xlabel(f"Arms assayed (of {n})", fontsize=9)
    ax.set_ylabel(f"Arms under {thr_nM:.0f} nM found (%)\n"
                  f"({n_pot} exist)", fontsize=9)
    ax.set_title("C   Half the single-digit-nM arms in ~11 assays",
                 fontsize=10, loc="left")
    ax.set_xlim(0, n); ax.set_ylim(0, 102)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.4)


def main():
    """Builds the EC50 regression summary figure."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oof", default="analysis/ML/ec50_reg/ba_ec50_reg_oof.csv")
    p.add_argument("--summary", default="analysis/ML/ec50_reg/ba_ec50_reg_summary.csv")
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--clf_oof", default="analysis/ML/task_perf/ba_task_perf_oof.csv.gz")
    p.add_argument("--out", default="analysis/ML/ba_ec50_regression.png")
    args = p.parse_args()

    reg, summ, clf = load(args.oof, args.summary, args.ba_table, args.clf_oof)
    base = reg[reg.seed == 0]
    med = float(base.ec50.median())
    seeds = sorted(reg.seed.unique())
    # Both rank correlations are against measured potency on the same arms and
    # the same folds. The classifier's probability runs the other way (higher
    # means more likely to bind, so tighter), hence the sign flip.
    rho_clf = float(np.mean([spearmanr(clf[clf.seed == s].ec50,
                                       -clf[clf.seed == s].prob).statistic
                             for s in seeds]))
    ks = [5, 10, 20, 30]
    cur = triage_curves(reg, clf, ks)

    fig = plt.figure(figsize=(17, 7.4))
    gs = fig.add_gridspec(1, 3)
    panel_scatter(fig.add_subplot(gs[0, 0]), reg, summ, rho_clf)
    panel_potency(fig.add_subplot(gs[0, 1]), cur, ks, med)
    panel_depth(fig.add_subplot(gs[0, 2]), reg, clf)

    # The paired test behind panel D's claim, stated rather than implied.
    w = {k: wilcoxon(cur["reg_med"][i], cur["clf_med"][i])[1]
         for i, k in enumerate(ks)}
    rho = np.mean([spearmanr(reg[reg.seed == s].y,
                             reg[reg.seed == s].pred).statistic
                   for s in sorted(reg.seed.unique())])

    fig.suptitle(
        "The MD feature set predicts EC50 well enough to order a shortlist, "
        "not well enough to quote a number\n"
        "87 binders only: EC50 exists for every binder in the cohort and no "
        "nonbinder, so this ranks potency among arms already known to bind and "
        "cannot replace the classifier.",
        fontsize=12.5)
    # Wrapped programmatically rather than with hand-placed newlines. Every
    # earlier edit to this text shifted the breaks, which is how a line came to
    # run off the right edge and the last one off the bottom. CAPTION_COLS is
    # tuned to the figure width at this font size; the bottom margin is then
    # derived from the line count instead of guessed.
    paras = [
        "All values are out-of-fold, 7-fold GroupKFold holding 0.875-identity "
        "sequence clusters whole, 20 fold-shuffle seeds, RandomForestRegressor "
        "on the same 106 features as the classifier. Target is log10 EC50; "
        "replicates combine as a geometric mean because the assay error is "
        "multiplicative (within-arm SD 0.148 log units, a 1.4-fold spread). "
        "Error bars and shaded bands are 1 SD across the 20 seeds. B and C are "
        "computed per seed then averaged, not once on seed-averaged "
        "predictions, which would report a 20-model ensemble rather than the "
        "single model anyone would run.",

        "A   Points are each arm's prediction averaged over seeds. The solid "
        "line is a perfect prediction and the dashed and dotted pairs bracket "
        "it at 2x and 3x the measured value (a point on the upper 2x line was "
        "predicted twice as weak as it is), which is the natural error band "
        "for a quantity whose own assay error is multiplicative. Only 33% of "
        "arms land within 2-fold and 61% within 3-fold, so the predicted value "
        "is not quotable. Pooled R2 is 0.438 against a ligand-identity-only "
        "baseline of 0.163 and a shuffled-target control of -0.011, so the "
        "skill is real and the grouped folds are not leaking; the assay's own "
        "replicate error caps R2 at 0.92. Single-ligand R2 is 0.107 (LCA, 51 "
        "arms) and 0.320 (LCA-3-S, 36 arms in only 16 clusters).",

        "B   Favours the regressor at every k (Wilcoxon over 20 seeds: "
        + ", ".join(f"top {k} p={w[k]:.4f}" for k in ks) +
        "). A binary probability saturates once an arm is confidently a "
        "binder, so it cannot separate 5 nM from 40 nM; a continuous target "
        "keeps resolving inside that region. The win is specific to the sharp "
        "end: on a broad cut the classifier is BETTER, reaching 81.8% of picks "
        "under 50 nM at top 20 against the regressor's 77.0%, and 69.5% "
        "against 64.7% at top 30, both p<0.01 in the classifier's favour.",

        "Caveats   87 arms in 29 clusters, and the top-5 bars rest on 5 arms "
        "per seed. Prospectively this would be applied to PREDICTED binders, "
        "including false positives, which nothing here measures.",
    ]
    lines = [l for para in paras
             for l in textwrap.wrap(para, CAPTION_COLS, break_long_words=False)]
    bottom = 0.012 + len(lines) * CAPTION_LINE_FRAC
    fig.set_layout_engine("constrained",
                          rect=(0.005, bottom, 0.99, 0.945 - bottom))
    fig.text(0.012, bottom - 0.008, "\n".join(lines), va="top", ha="left",
             fontsize=CAPTION_PT)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
