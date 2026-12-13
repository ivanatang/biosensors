#!/usr/bin/env python3
"""Ranks and plots the features the generalizable model actually relies on.

Importance is measured by permutation on held-out folds, never by the forest's
own Gini/MDI scores. Permuting a column in the *test* fold and re-scoring
measures what the fitted model loses when that column stops carrying
information, which is the quantity the question asks about.

MDI was measured on this cohort before being set aside, so the reason is not
assumed. The two rank the strongest features similarly (7 of the top 10 and 15
of the top 20 are shared), and the textbook cardinality bias turns out to be
mild here (MDI against distinct-value count, rho +0.20; permutation, -0.04),
because only 4 of 110 columns have fewer than 100 distinct values. What rules
MDI out is that it has no null. It is computed in-bag and distributes a fixed
total over every column the forest split on, so the 67 features with zero or
negative out-of-fold importance still absorb 30% of total MDI. That makes "this
feature does nothing" unsayable, and panel D undrawable.

Two importances are reported because the feature set is strongly correlated
within families. Permuting one column alone understates its worth when four
sibling columns can stand in for it, so a per-feature ranking will call a whole
redundant family unimportant. Permuting a family together removes that escape
route. Neither is "the" answer: the per-feature panel says which single column
is doing work, and the family panel says which mechanism the model depends on.

Usage:
    python ba_top_features_figure.py
    python ba_top_features_figure.py --n_repeats 10 --n_seeds 5
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, make_pipeline
from plot_ba_top_features import short_label as _base_short_label
from seq_utils import sequence_similarity_groups

# Columns that postdate plot_ba_top_features.py's SHORT map, so they would
# otherwise appear on the axis as raw names.
EXTRA_SHORT = {
    "rb_d_site_tail": "Tail end to gate-latch site (A)",
    "rb_d_site_nuc": "Nucleus end to gate-latch site (A)",
    "rb_d_latch": "Ligand to latch, direct contact",
    "rb_d_gate": "Ligand to gate, direct contact",
    "rb_d_sc": "Ligand to Arg116 side chain, direct contact",
    "rb_fullany": "Water bridging gate and latch (role-based)",
    "hydration_count_pocket_4A_late20_mean": "Pocket hydration, late-run mean count",
    "hydration_count_pocket_4A_early20_mean": "Pocket hydration, early-run mean count",
    "hydration_count_pocket_4A_std": "Pocket hydration, SD of count",
    "is_lca3s": "Ligand is LCA-3-S (indicator)",
}


def short_label(feat):
    """Builds a readable axis label, extending the shared map with newer columns.

    Args:
        feat: Feature column name.

    Returns:
        A readable label for the axis.
    """
    return EXTRA_SHORT.get(feat) or _base_short_label(feat)

# One colour per feature family, so a bar's family is readable without a lookup.
# role_bridge takes the magenta the mechanism figure gives the tail carboxylate,
# since it is the family those orientation columns came from.
FAMILY_COLOR = {
    "dw_pocket":       "#648FFF",
    "core_tail_delta": "#785EF0",
    "hydration_pocket": "#00B4A6",
    "gate_latch_rmsd": "#FFB000",
    "rmsf":            "#FE6100",
    "water_bridge":    "#8C564B",
    "salt_bridge":     "#9E9E9E",
    "contact_type":    "#2E7D32",
    "role_bridge":     "#DC267F",
    "ligand":          "#000000",
}
MODES = ["pooled", "lcam", "lca3s"]
MODE_LABEL = {"pooled": "Pooled (280)", "lcam": "LCA (145)", "lca3s": "LCA-3-S (135)"}


def fit_folds(X, y, groups, fgc, feat_cols, seed):
    """Fits one pipeline per fold and returns them with their test indices.

    Permuting a column does not change the model, only what the fitted model is
    shown, so the fits are done once per seed and reused for every target and
    every repeat. Refitting inside the permutation loop would multiply the work
    by the number of features for no change in the result.

    Args:
        X: Feature matrix as a numpy array.
        y: Binary labels.
        groups: Sequence-cluster ids, kept whole across folds.
        fgc: Feature-group mapping passed to make_pipeline.
        feat_cols: Ordered feature column names.
        seed: Split seed for StratifiedGroupKFold.

    Returns:
        List of (fitted pipeline, test index array) pairs.
    """
    out = []
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        pipe = make_pipeline(fgc, feat_cols)
        pipe.fit(X[tr], y[tr])
        out.append((pipe, te))
    return out


def oof_from_folds(folds, X, n, permute=None, rng=None):
    """Assembles pooled out-of-fold probabilities from already-fitted folds.

    Args:
        folds: Output of fit_folds.
        X: Feature matrix.
        n: Number of samples, for the output length.
        permute: Column indices to shuffle within each test fold, or None. The
            shuffle happens after fitting, so only the information content of
            those columns is destroyed.
        rng: Generator used for the shuffle; required when permute is given.

    Returns:
        Array of out-of-fold probabilities.
    """
    oof = np.zeros(n, dtype=float)
    for pipe, te in folds:
        Xte = X[te]
        if permute is not None:
            Xte = Xte.copy()
            order = rng.permutation(len(te))
            for c in permute:
                Xte[:, c] = Xte[order, c]
        oof[te] = pipe.predict_proba(Xte)[:, 1]
    return oof


def importances(X, y, groups, fgc, feat_cols, seeds, n_repeats, targets):
    """Measures permutation importance as pooled out-of-fold AUC lost.

    Args:
        X: Feature matrix.
        y: Binary labels.
        groups: Sequence-cluster ids.
        fgc: Feature-group mapping.
        feat_cols: Ordered feature column names.
        seeds: Split seeds to average over, so a result is not one fold layout.
        n_repeats: Shuffles per seed per target.
        targets: Maps a name to the column indices permuted together.

    Returns:
        DataFrame with one row per target: mean and SD of the AUC drop.
    """
    base, drops = [], {k: [] for k in targets}
    for seed in seeds:
        folds = fit_folds(X, y, groups, fgc, feat_cols, seed)
        b = roc_auc_score(y, oof_from_folds(folds, X, len(y)))
        base.append(b)
        for name, cols in targets.items():
            rng = np.random.default_rng(seed * 7919 + len(name))
            for _ in range(n_repeats):
                p = oof_from_folds(folds, X, len(y), permute=cols, rng=rng)
                drops[name].append(b - roc_auc_score(y, p))
    out = pd.DataFrame({
        "target": list(targets),
        "drop": [np.mean(drops[k]) for k in targets],
        "sd": [np.std(drops[k]) for k in targets],
    })
    out.attrs["baseline"] = float(np.mean(base))
    return out.sort_values("drop", ascending=False).reset_index(drop=True)


def family_of(feat, fgc):
    """Returns the feature-family name a column belongs to.

    Args:
        feat: Feature column name.
        fgc: Feature-group mapping.

    Returns:
        The family name, or "ligand" for the pooled mode's is_lca3s indicator.
    """
    for fam, cols in fgc.items():
        if feat in cols:
            return fam
    return "ligand"


def cliffs_delta(a, b):
    """Computes Cliff's delta, a rank effect size bounded in [-1, 1].

    Args:
        a: Values from the first group.
        b: Values from the second group.

    Returns:
        The effect size; positive means group a tends to be larger.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sign(a[:, None] - b[None, :]).mean())


def panel_features(ax, feat_imp, fgc, n_show):
    """Draws the per-feature permutation ranking.

    Args:
        ax: Axes to draw on.
        feat_imp: Per-feature importance table for the pooled model.
        fgc: Feature-group mapping, for colouring by family.
        n_show: How many features to show.
    """
    top = feat_imp.head(n_show).iloc[::-1]
    colors = [FAMILY_COLOR.get(family_of(f, fgc), "#999999") for f in top.target]
    yy = np.arange(len(top))
    ax.barh(yy, top["drop"], xerr=top["sd"], color=colors, height=0.72,
            error_kw=dict(lw=0.9, ecolor="black"))
    ax.set_yticks(yy)
    ax.set_yticklabels([short_label(f) for f in top.target], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Pooled out-of-fold ROC AUC lost when the column is shuffled",
                  fontsize=9)
    ax.set_title(f"A. Single features the pooled model leans on\n"
                 f"top {n_show} of {len(feat_imp)}, permuted one at a time",
                 fontsize=10, loc="left")
    ax.grid(True, alpha=0.4, axis="x")
    fams = sorted({family_of(f, fgc) for f in top.target})
    ax.legend(handles=[mpatches.Patch(color=FAMILY_COLOR.get(f, "#999999"), label=f)
                       for f in fams], fontsize=7.5, loc="lower right",
              title="family", title_fontsize=8)


def panel_families(ax, fam_imp):
    """Draws family-level importance for all three prediction tasks.

    Args:
        ax: Axes to draw on.
        fam_imp: Maps mode name to its family importance table.
    """
    fams = list(fam_imp["pooled"].sort_values("drop", ascending=False).target)
    yy = np.arange(len(fams))
    h = 0.26
    for i, mode in enumerate(MODES):
        t = fam_imp[mode].set_index("target").reindex(fams)
        ax.barh(yy + (1 - i) * h, t["drop"], xerr=t["sd"], height=h,
                label=MODE_LABEL[mode], error_kw=dict(lw=0.7, ecolor="black"),
                color=["#DC267F", "#648FFF", "#FFB000"][i])
    ax.set_yticks(yy)
    ax.set_yticklabels(fams, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Out-of-fold ROC AUC lost when the whole family is shuffled",
                  fontsize=9)
    ax.set_title("B. Whole mechanisms the model depends on\n"
                 "family permuted together, so siblings cannot stand in",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4, axis="x")


def panel_direction(ax, feat_imp, df, y, fgc, n_show):
    """Shows which way each top feature points for binders.

    Args:
        ax: Axes to draw on.
        feat_imp: Per-feature importance table.
        df: Feature matrix as a DataFrame, for the raw values.
        y: Binary labels.
        fgc: Feature-group mapping, for colouring.
        n_show: How many features to show.
    """
    top = feat_imp.head(n_show).iloc[::-1]
    deltas = [cliffs_delta(df.loc[y == 1, f], df.loc[y == 0, f]) for f in top.target]
    colors = [FAMILY_COLOR.get(family_of(f, fgc), "#999999") for f in top.target]
    yy = np.arange(len(top))
    ax.barh(yy, deltas, color=colors, height=0.72)
    for i, v in enumerate(deltas):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.set_yticks(yy)
    ax.set_yticklabels([short_label(f) for f in top.target], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Cliff's delta, binders against nonbinders", fontsize=9)
    ax.set_title("C. Which way each one points\n"
                 "negative = binders score lower on that feature",
                 fontsize=10, loc="left")
    ax.grid(True, alpha=0.4, axis="x")


def panel_concentration(ax, feat_imp):
    """Shows how concentrated the model's dependence is across features.

    Args:
        ax: Axes to draw on.
        feat_imp: Per-feature importance table for the pooled model.
    """
    pos = feat_imp[feat_imp["drop"] > 0]["drop"].values
    cum = np.cumsum(pos) / pos.sum()
    ax.plot(np.arange(1, len(cum) + 1), cum * 100, color="#DC267F", lw=2)
    for frac, style in [(0.5, ":"), (0.8, "--")]:
        k = int(np.searchsorted(cum, frac)) + 1
        ax.axhline(frac * 100, color="grey", ls=style, lw=1)
        ax.axvline(k, color="grey", ls=style, lw=1)
        ax.text(k + 1, frac * 100 - 6, f"{int(frac*100)}% of the positive\n"
                f"importance in {k} features", fontsize=8)
    ax.set_xlabel("Features, ranked by permutation importance", fontsize=9)
    ax.set_ylabel("Cumulative share of positive importance (%)", fontsize=9)
    ax.set_title(f"D. How concentrated the signal is\n"
                 f"{len(pos)} of {len(feat_imp)} features have importance above zero",
                 fontsize=10, loc="left")
    ax.grid(True, alpha=0.4)
    ax.set_ylim(0, 105)


def parse_args():
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_orient.csv")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--n_seeds", type=int, default=3)
    p.add_argument("--n_repeats", type=int, default=3)
    p.add_argument("--n_show", type=int, default=16)
    p.add_argument("--out", default="analysis/ML/ba_top_features_280.png")
    p.add_argument("--csv_prefix", default="analysis/ML/ba_top_features_280")
    return p.parse_args()


def main():
    """Measures permutation importance and writes the figure and tables."""
    args = parse_args()
    seeds = list(range(args.n_seeds))
    fam_imp, feat_imp, kept = {}, None, None
    for mode in MODES:
        ba, X, y, feat_cols, fgc = prepare_mode(
            args.ba_table, mode, label_col=args.label_col, with_role_bridge=True,
            verbose=(mode == "pooled"))
        # Grouping lives with the caller rather than prepare_mode, so it is
        # rebuilt here at the project's 0.875 threshold; 0.95 silently puts every
        # arm in its own group and leaks neighbours across folds.
        groups = sequence_similarity_groups(
            ba["Sequence"].astype(str).str.strip().tolist(),
            identity_threshold=args.identity_threshold)
        idx = {c: i for i, c in enumerate(feat_cols)}
        fam_targets = {fam: [idx[c] for c in cols if c in idx]
                       for fam, cols in fgc.items()}
        fam_targets = {k: v for k, v in fam_targets.items() if v}
        print(f"\n[{mode}] {X.shape[0]} arms, {X.shape[1]} features, "
              f"{len(set(groups))} clusters, {len(fam_targets)} families", flush=True)
        fam_imp[mode] = importances(X, y, groups, fgc, feat_cols, seeds,
                                    args.n_repeats, fam_targets)
        print(f"[{mode}] baseline AUC {fam_imp[mode].attrs['baseline']:.4f}")
        print(fam_imp[mode].round(4).to_string(index=False), flush=True)
        if mode == "pooled":
            feat_targets = {c: [idx[c]] for c in feat_cols}
            feat_imp = importances(X, y, groups, fgc, feat_cols, seeds,
                                   args.n_repeats, feat_targets)
            kept = (pd.DataFrame(X, columns=feat_cols), y, fgc)

    fig = plt.figure(figsize=(17, 12))
    fig.set_layout_engine("constrained", rect=(0.005, 0.045, 0.99, 0.93))
    gs = fig.add_gridspec(2, 2)
    panel_features(fig.add_subplot(gs[0, 0]), feat_imp, kept[2], args.n_show)
    panel_families(fig.add_subplot(gs[0, 1]), fam_imp)
    panel_direction(fig.add_subplot(gs[1, 0]), feat_imp, kept[0], kept[1],
                    kept[2], args.n_show)
    panel_concentration(fig.add_subplot(gs[1, 1]), feat_imp)
    fig.suptitle(
        "What the generalizable model actually uses: permutation importance on "
        "held-out folds, 280 arms, 7-fold grouped CV at 0.875 identity\n"
        f"Pooled baseline ROC AUC {fam_imp['pooled'].attrs['baseline']:.3f}. "
        f"Averaged over {args.n_seeds} split seeds x {args.n_repeats} shuffles. "
        "Error bars are 1 SD across those runs.",
        fontsize=12.5)
    fig.text(0.012, 0.035,
             "Permutation, not the forest's own Gini/MDI importance. MDI is "
             "computed in-bag and has no null: it spreads positive mass over "
             "every column the forest ever split on, so the 67 features with no "
             "out-of-fold value still carry 30% of total MDI and panel D could "
             "not be drawn from it. The two rank the top features similarly "
             "(7 of the top 10 shared) and diverge down the tail.\n"
             "Panels A and B disagree on purpose. These families are internally "
             "correlated, so shuffling one column alone understates it when a "
             "sibling can stand in; B removes that escape route. A says which "
             "single column works, B says which mechanism the model needs.\n"
             "A negative drop means the model scored slightly better without the "
             "column, which is noise around zero rather than evidence the feature "
             "hurts.", fontsize=8.5, va="top", ha="left")
    fig.savefig(args.out, dpi=300)
    print(f"\nwrote {args.out}")
    feat_imp.to_csv(f"{args.csv_prefix}_per_feature.csv", index=False)
    pd.concat([t.assign(mode=m) for m, t in fam_imp.items()]).to_csv(
        f"{args.csv_prefix}_per_family.csv", index=False)
    print(f"wrote {args.csv_prefix}_per_feature.csv and _per_family.csv")


if __name__ == "__main__":
    main()
