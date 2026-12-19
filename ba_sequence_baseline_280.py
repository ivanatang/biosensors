#!/usr/bin/env python3
"""Runs baseline.ipynb's sequence-only DOE on the 280-arm bile-acid cohort.

Reproduces the design of experiment behind `sequence_baselines/ngs_observed/`
exactly, on the current bile-acid feature table, and writes the same figure
and CSV set per cohort so the two are read side by side:

    7-fold StratifiedKFold + 100-shuffle permutation test, leave-one-out CV,
    full-data RF feature and position importances, and a positional-motif
    rule classifier, for each of three encodings of the variable positions
    (one-hot, normalized physicochemical properties, residue molecular
    weight).

The encoders, the random forest, RANDOM_STATE and N_SPLITS are imported from
seq_encoders.py / ml_utils.py rather than re-copied. seq_encoders.py is a
verbatim lift of the notebook's in-cell definitions, so a score here differs
from the notebook's because of the cohort and nothing else.

Three cohorts are run, because the bile-acid set is dual-ligand where the old
LCA set was not: the LCA arm, the LCA-3-S arm, and both pooled.

LEAKAGE WARNING. The DOE this reproduces grades with ungrouped
StratifiedKFold and leave-one-out CV. On a dual-ligand cohort that is not
merely optimistic: a design simulated against both ligands contributes two
arms carrying the *same* sequence, so in the pooled run 124 of 277 arms have
a byte-identical row elsewhere in the cohort, and 59 of the 62 dual-arm
designs label both arms the same way. Leave-one-out then hands the forest the
held-out arm's exact sequence with the right answer attached. The reported
LOO-CV AUC is therefore close to a memorization score. This is the failure
documented for this library's grouped CV threshold, in its most extreme form.
`--supplement` adds the grouped-CV numbers (StratifiedGroupKFold over
sequence-identity clusters at 0.875) as the non-leaky counterpart; read those
before quoting anything from the ungrouped run.

Two further deviations are forced by the cohort rather than chosen:
  * The bile-acid set holds only Binder and False Positive arms, so the
    Low Confidence and Fail Geometry series drop out of every figure.
  * The batch-confound panel keyed off the LCA cohort's `pair_NNNN` ids and
    shaded a hard-coded binder-batch region. Bile-acid arms are named over
    four id namespaces (bare BA_PYR1 digits, rs, nl, seq, G), so the panel
    plots the numeric design id with the namespace as marker shape and
    carries no shaded band.

POCKET_POSITIONS is left empty, as in the notebook, so the "molecular weight
of the binding pocket" encoding is residue MW at the entropy-variable
positions rather than at a fixed pocket residue list.

Usage:
    python ba_sequence_baseline_280.py
    python ba_sequence_baseline_280.py --n_permutations 0   # skip the slow part
    python ba_sequence_baseline_280.py --no-supplement
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (RocCurveDisplay, balanced_accuracy_score,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (LeaveOneOut, StratifiedGroupKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_validate, permutation_test_score)

from ba_exclusions import read_ba_table
from ml_utils import N_SPLITS, RANDOM_STATE, SCORING, grouped_permutation_test
from seq_encoders import (ENCODERS, N_PROPS, AA_ORDER, make_seq_pipe,
                          variable_positions)
from seq_utils import sequence_similarity_groups

# ── Group labels, carried over from baseline.ipynb ────────────────────────────
# The bile-acid tables label arms "Binder"/"False Positive"; the notebook keyed
# its palette and legends off lowercase short names, so Group is mapped onto
# those keys to keep the figures identical rather than renaming the palette.
GROUP_KEY = {"binder": "binder", "false positive": "nonbinder",
             "nonbinder": "nonbinder", "low_pkt": "low_pkt",
             "fail_gate": "fail_gate"}
BINARY_LABEL = {"binder": 1, "nonbinder": 0, "low_pkt": 0, "fail_gate": 0}
DISPLAY_LABEL = {"binder": "Binder", "nonbinder": "False Positive",
                 "low_pkt": "Low Confidence", "fail_gate": "Fail Geometry"}
GROUP_COLORS = {"binder": "#648FFF", "nonbinder": "#DC267F",
                "low_pkt": "#FE6100", "fail_gate": "#FFB000"}
ENC_COLORS = {"OHE": "#4C72B0", "PCP": "#DD8452", "MW": "#55A868"}
ENC_NAMES = {"OHE": "One-hot", "PCP": "Physicochemical", "MW": "Residue MW"}

# Features per sequence position, used to fold per-feature importances up into
# per-position importances.
N_PER_POS = {"OHE": len(AA_ORDER), "PCP": N_PROPS, "MW": 1}

# ── Motif rules, carried over from baseline.ipynb unchanged ───────────────────
# Position/residue pairs the notebook derived by frequency analysis on the LCA
# ngs_observed cohort. They are reused verbatim because the instruction is to
# repeat the DOE, not to re-derive its constants; all six positions happen to
# be variable in the bile-acid cohort too, so the rules at least apply. A rule
# set re-derived on this cohort would be a different experiment.
MOTIF_RULES = {81: "D", 83: "L", 92: "M", 141: "K", 159: "I", 163: "G"}

# Empty, as in the notebook: MW falls back to entropy-variable positions.
POCKET_POSITIONS = []

COHORTS = [
    ("lcam", "LCAM", "LCA arm"),
    ("lca3s", "LCA3S", "LCA-3-S arm"),
    ("pooled", None, "Pooled, both ligands"),
]

METRICS = ["accuracy", "balanced_accuracy", "roc_auc", "f1", "precision",
           "recall"]

# Namespace prefixes in the bile-acid arm ids, for the batch-confound panel.
ID_MARKERS = {"": "o", "rs": "s", "nl": "^", "seq": "D", "G": "P"}


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280.csv")
    p.add_argument("--label_col", default="Label_corr",
                   help="Label column to train on (default: Label_corr)")
    p.add_argument("--out_root", default="sequence_baselines",
                   help="Parent of the per-cohort output folders")
    p.add_argument("--tag", default="ba_280",
                   help="Output folder prefix, e.g. ba_280 -> ba_280_lcam/")
    p.add_argument("--n_permutations", type=int, default=100,
                   help="Permutation shuffles for the exact-DOE run; 0 skips")
    p.add_argument("--supplement", dest="supplement", action="store_true",
                   default=True,
                   help="Also run grouped CV at 0.875 identity (default: on)")
    p.add_argument("--no-supplement", dest="supplement", action="store_false")
    p.add_argument("--identity_threshold", type=float, default=0.875,
                   help="Identity threshold for the grouped supplement")
    p.add_argument("--supplement_permutations", type=int, default=0,
                   help="Permutation shuffles for the grouped supplement")
    p.add_argument("--summary_out", default="ba_sequence_baseline_280.csv")
    p.add_argument("--supplement_out",
                   default="ba_sequence_baseline_280_grouped.csv")
    return p.parse_args()


def load_cohort(ba_table, ligand, label_col):
    """Loads one arm of the bile-acid cohort with the excluded arms dropped.

    Args:
        ba_table (str): Path to the bile-acid feature table CSV.
        ligand: "LCAM", "LCA3S", or None to pool both arms.
        label_col (str): Label column to train on.

    Returns:
        tuple: (sequences, groups, seq_ids, y) where groups holds the
        notebook's short group keys and y the binary labels.

    Raises:
        SystemExit: If `label_col` is absent, since falling back to another
            label column would silently train on the wrong target.
    """
    ba = read_ba_table(ba_table)
    if label_col not in ba.columns:
        raise SystemExit(f"\n{label_col!r} is not a column of {ba_table}. "
                         f"Found: {[c for c in ba.columns if 'abel' in c]}")
    if ligand is not None:
        ba = ba[ba["Ligand"] == ligand]
    ba = ba.reset_index(drop=True)

    groups = [GROUP_KEY[g.strip().lower()] for g in ba["Group"].astype(str)]
    y = ba[label_col].astype(int).values
    # The notebook derived y from the group name; here Label_corr is the
    # training target the rest of the bile-acid pipeline uses, so the two are
    # cross-checked rather than one being trusted blindly.
    from_group = np.array([BINARY_LABEL[g] for g in groups])
    if not np.array_equal(from_group, y):
        n = int((from_group != y).sum())
        print(f"  WARNING: {label_col} disagrees with Group on {n} arm(s); "
              f"training on {label_col}")
    return (ba["Sequence"].astype(str).str.strip().tolist(), groups,
            ba["name"].tolist(), y)


def duplicate_report(sequences, y, label):
    """Reports how much of the cohort an ungrouped split can memorize.

    A dual-ligand cohort carries the same sequence twice for any design
    simulated against both ligands, so an ungrouped fold or a leave-one-out
    fold can put a byte-identical row with the same label in training. This
    sizes that before any score is read.

    Args:
        sequences (list[str]): The cohort's sequences, in row order.
        y (numpy.ndarray): Binary labels.
        label (str): Cohort name, for the log line.

    Returns:
        dict: Diagnostic counts, merged into the summary table.
    """
    s = pd.Series(sequences)
    dup_mask = s.duplicated(keep=False)
    per_seq = pd.DataFrame({"s": sequences, "y": y}).groupby("s")["y"]
    sizes, nunique = per_seq.size(), per_seq.nunique()
    repeated = sizes[sizes > 1].index
    agree = int((nunique[repeated] == 1).sum())
    conflict = int((nunique[repeated] > 1).sum())
    print(f"  {label}: {int(dup_mask.sum())}/{len(sequences)} arms share a "
          f"sequence with another arm; {len(repeated)} repeated designs "
          f"({agree} label-agreeing, {conflict} conflicting)")
    return {"n_arms_with_duplicate_sequence": int(dup_mask.sum()),
            "n_repeated_sequences": len(repeated),
            "n_repeated_label_agreeing": agree,
            "n_repeated_label_conflicting": conflict}


def make_pipe(encoding):
    """Builds the encoder-to-random-forest pipeline for one encoding.

    Args:
        encoding (str): "OHE", "PCP", or "MW".

    Returns:
        sklearn.pipeline.Pipeline: Unfitted pipeline with "enc" and "rf" steps.
    """
    pipe = make_seq_pipe(encoding, RANDOM_STATE)
    if encoding == "MW" and POCKET_POSITIONS:
        pipe.named_steps["enc"].set_params(pocket_positions=POCKET_POSITIONS)
    return pipe


def run_cv(encoding, sequences, y, cv, groups=None, n_perm=100):
    """Cross-validates one encoding and runs its permutation test.

    Args:
        encoding (str): "OHE", "PCP", or "MW".
        sequences (list[str]): Input sequences.
        y (numpy.ndarray): Binary labels.
        cv: CV splitter.
        groups: Group labels for a grouped splitter, or None.
        n_perm (int): Permutation shuffles; 0 skips the test.

    Returns:
        tuple: (metrics_df, obs, pval, perm_scores) with per-metric mean and
        SD over the folds, the observed balanced accuracy, its permutation
        p-value, and the null scores. obs/pval/perm are NaN/None when
        `n_perm` is 0.
    """
    res = cross_validate(make_pipe(encoding), sequences, y, cv=cv,
                         groups=groups, scoring=SCORING,
                         return_train_score=False)
    metrics_df = pd.DataFrame({
        k: {"Mean": round(res[f"test_{k}"].mean(), 3),
            "SD": round(res[f"test_{k}"].std(), 3)}
        for k in METRICS}).T
    obs, perm, pval = np.nan, None, np.nan
    if n_perm > 0:
        if groups is None:
            obs, perm, pval = permutation_test_score(
                make_pipe(encoding), sequences, y, cv=cv,
                scoring="balanced_accuracy", n_permutations=n_perm,
                random_state=RANDOM_STATE, n_jobs=1)
        else:
            obs, perm, pval = grouped_permutation_test(
                make_pipe(encoding), np.asarray(sequences, dtype=object), y,
                groups, cv, scoring="balanced_accuracy",
                n_permutations=n_perm, random_state=RANDOM_STATE)
    return metrics_df, obs, pval, perm


def run_loocv(encoding, sequences, y):
    """Runs leave-one-out CV for one encoding.

    Args:
        encoding (str): "OHE", "PCP", or "MW".
        sequences (list[str]): Input sequences.
        y (numpy.ndarray): Binary labels.

    Returns:
        numpy.ndarray: Per-arm held-out P(binder).
    """
    proba = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(sequences, y):
        seq_tr = [sequences[i] for i in tr]
        seq_te = [sequences[i] for i in te]
        proba[te] = (make_pipe(encoding).fit(seq_tr, y[tr])
                     .predict_proba(seq_te)[:, 1])
    return proba


def feature_importance_plot(pipe_fitted, encoding, out_dir):
    """Plots per-feature and per-position RF importances for a fitted pipeline.

    Args:
        pipe_fitted: Fitted pipeline with "enc" and "rf" steps.
        encoding (str): "OHE", "PCP", or "MW", used in titles and filenames.
        out_dir (str): Folder to write the two PNGs into.
    """
    enc = pipe_fitted.named_steps["enc"]
    imp = pipe_fitted.named_steps["rf"].feature_importances_
    names = enc.get_feature_names_out()
    pos = enc.var_pos_ if hasattr(enc, "var_pos_") else enc.pos_
    suffix = encoding.lower()

    top_n = min(50, len(imp))
    top_idx = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(range(top_n), imp[top_idx], color="steelblue", alpha=0.8)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([names[i] for i in top_idx], rotation=90, fontsize=7)
    ax.set_ylabel("Gini Importance")
    ax.set_title(f"{encoding} - Top {top_n} Feature Importances (full-data RF)")
    ax.grid(True, alpha=0.4, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"feature_importances_{suffix}.png"),
                dpi=150)
    plt.close(fig)

    pos_imp = imp.reshape(len(pos), N_PER_POS[encoding]).sum(axis=1)
    top_pos = np.argsort(pos_imp)[::-1][:20]
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.bar(range(len(top_pos)), pos_imp[top_pos], color="darkorange",
            alpha=0.8)
    ax2.set_xticks(range(len(top_pos)))
    ax2.set_xticklabels([f"pos {pos[p]+1}" for p in top_pos], rotation=90)
    ax2.set_ylabel("Summed Importance")
    ax2.set_title(f"{encoding} - Top 20 Positions by Aggregated Importance")
    ax2.grid(True, alpha=0.4, axis="y")
    plt.tight_layout()
    fig2.savefig(os.path.join(out_dir, f"position_importances_{suffix}.png"),
                 dpi=150)
    plt.close(fig2)


def individual_plots(results, groups, y, out_dir):
    """Writes each encoding's permutation-test and LOO-CV scatter panel.

    Args:
        results (dict): Per-encoding result dicts (see cohort_run).
        groups (list[str]): Per-arm group keys.
        y (numpy.ndarray): Binary labels.
        out_dir (str): Folder to write the PNGs into.
    """
    garr = np.array(groups)
    for enc, res in results.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 4),
                                 constrained_layout=True)
        if res["perm"] is not None:
            axes[0].hist(res["perm"], bins=25, color="steelblue", alpha=0.7,
                         label="Permuted")
            axes[0].axvline(res["obs"], color="red", lw=2,
                            label=f"Observed ({res['obs']:.3f})")
            axes[0].set_title(f"{enc} - Permutation Test  "
                              f"(p = {res['pval']:.3f})")
            axes[0].legend(fontsize=9)
        else:
            axes[0].text(0.5, 0.5, "permutation test skipped",
                         ha="center", va="center", transform=axes[0].transAxes)
            axes[0].set_title(f"{enc} - Permutation Test")
        axes[0].set_xlabel("Balanced Accuracy")
        axes[0].set_ylabel("Count")
        axes[0].grid(True, alpha=0.4)

        for grp, color in GROUP_COLORS.items():
            mask = garr == grp
            if mask.sum() == 0:
                continue
            axes[1].scatter(np.where(mask)[0], res["loocv"][mask], color=color,
                            label=f"{DISPLAY_LABEL[grp]} (n={mask.sum()})",
                            s=55, zorder=3, edgecolors="k", linewidths=0.4)
        axes[1].axhline(0.5, color="gray", ls="--", lw=0.9)
        axes[1].set_ylabel("P(Binder) - LOO-CV")
        axes[1].set_xlabel("Sample index")
        axes[1].set_title(f"{enc} - LOO-CV  (AUC = {res['auc']:.3f})")
        axes[1].legend(fontsize=8, loc="upper right")
        axes[1].grid(True, alpha=0.4)
        fig.savefig(os.path.join(out_dir, f"individual_{enc.lower()}.png"),
                    dpi=150)
        plt.close(fig)


def comparison_plots(results, groups, y, seq_ids, out_dir, title):
    """Writes the four OHE/PCP/MW comparison figures.

    Args:
        results (dict): Per-encoding result dicts (see cohort_run).
        groups (list[str]): Per-arm group keys.
        y (numpy.ndarray): Binary labels.
        seq_ids (list[str]): Per-arm names.
        out_dir (str): Folder to write the PNGs into.
        title (str): Cohort description for the suptitle.
    """
    garr = np.array(groups)
    metric_names = list(next(iter(results.values()))["metrics"].index)

    # ── Plot 1: metrics comparison bar chart ─────────────────────────────────
    x = np.arange(len(metric_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    for (enc, res), offset in zip(results.items(), [-width, 0, width]):
        bars = ax.bar(x + offset, res["metrics"]["Mean"], width,
                      yerr=res["metrics"]["SD"], capsize=3,
                      color=ENC_COLORS[enc], alpha=0.85, label=enc)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                    f"{bar.get_height():.2f}", ha="center", va="bottom",
                    fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0.5, 1.25)
    ax.set_title(f"{N_SPLITS}-Fold CV Metrics: OHE vs PCP vs MW", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "baseline_metrics_comparison.png"),
                dpi=300)
    plt.close(fig)

    # ── Plot 2: LOO-CV ROC curves overlaid ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    for enc, res in results.items():
        RocCurveDisplay.from_predictions(
            y, res["loocv"], ax=ax, name=f"{enc} (AUC={res['auc']:.3f})",
            color=ENC_COLORS[enc], lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random")
    ax.set_title("LOO-CV ROC Curves: OHE vs PCP vs MW", fontsize=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "baseline_roc_comparison.png"), dpi=150)
    plt.close(fig)

    # ── Plot 3: LOO-CV scatter stacked, misses annotated ─────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    for ax, (enc, res) in zip(axes, results.items()):
        for grp, color in GROUP_COLORS.items():
            mask = garr == grp
            if mask.sum() == 0:
                continue
            ax.scatter(np.where(mask)[0], res["loocv"][mask], color=color,
                       label=f"{DISPLAY_LABEL[grp]} (n={mask.sum()})", s=50,
                       zorder=3, edgecolors="k", linewidths=0.4)
        wrong = (res["loocv"] >= 0.5).astype(int) != y
        for i in np.where(wrong)[0]:
            ax.annotate(seq_ids[i], xy=(i, res["loocv"][i]), xytext=(5, 5),
                        textcoords="offset points", fontsize=6, color="black",
                        zorder=5,
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
        ax.axhline(0.5, color="gray", ls="--", lw=0.9)
        ax.set_ylabel("P(Binder)", fontsize=10)
        ax.set_title(f"{enc}  |  LOO-CV AUC = {res['auc']:.3f}  "
                     f"[{wrong.sum()} incorrect]", fontsize=11)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, alpha=0.4)
    axes[2].set_xlabel("Sample index", fontsize=10)
    fig.savefig(os.path.join(out_dir, "baseline_loocv_comparison.png"), dpi=300)
    plt.close(fig)

    # ── Plot 4: batch confound, P(Binder) vs numeric design id ───────────────
    ns, num = zip(*[split_arm_id(s) for s in seq_ids])
    ns, num = np.array(ns), np.array(num, dtype=float)
    has_id = ~np.isnan(num)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    fig.suptitle("Batch Confound: P(Binder) vs Design Id\n", fontsize=12)
    for ax, (enc, res) in zip(axes, results.items()):
        for grp, color in GROUP_COLORS.items():
            for space, marker in ID_MARKERS.items():
                mask = (garr == grp) & has_id & (ns == space)
                if mask.sum() == 0:
                    continue
                ax.scatter(num[mask], res["loocv"][mask], color=color,
                           marker=marker, s=45, alpha=0.8, edgecolors="k",
                           linewidths=0.3, zorder=3,
                           label=f"{DISPLAY_LABEL[grp]} "
                                 f"({space or 'BA'})")
        wrong = has_id & ((res["loocv"] >= 0.5).astype(int) != y)
        for i in np.where(wrong)[0]:
            ax.annotate(seq_ids[i], xy=(num[i], res["loocv"][i]),
                        xytext=(5, 5), textcoords="offset points", fontsize=6,
                        color="black", zorder=5)
        ax.axhline(0.5, color="gray", ls="--", lw=0.9)
        ax.set_ylabel("P(Binder) - LOO-CV", fontsize=9)
        ax.set_xlabel("Numeric design id (marker = id namespace)", fontsize=9)
        ax.set_title(f"{enc}  |  AUC = {res['auc']:.3f}  "
                     f"[{wrong.sum()} incorrect]", fontsize=11)
        ax.legend(fontsize=6, loc="upper left", ncol=2)
        ax.grid(True, alpha=0.4)
    fig.savefig(os.path.join(out_dir, "baseline_results.png"), dpi=300)
    plt.close(fig)

    # ── Plot 5: LOO-CV P(Binder) by class + ROC overlay ──────────────────────
    class_style = {1: ("Binder", GROUP_COLORS["binder"]),
                   0: ("Nonbinder", GROUP_COLORS["nonbinder"])}
    jitter_rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for ax, (enc, res) in zip(axes, results.items()):
        cv_auc = res["metrics"].loc["roc_auc"]
        for c, (cls_name, color) in class_style.items():
            mask = y == c
            x_pos = (1 - c) + jitter_rng.uniform(-0.15, 0.15, mask.sum())
            ax.scatter(x_pos, res["loocv"][mask], color=color, s=40,
                       edgecolors="k", linewidths=0.4, alpha=0.85,
                       label=f"{cls_name} (n={mask.sum()})", zorder=3)
            ax.hlines(np.median(res["loocv"][mask]), 1 - c - 0.25,
                      1 - c + 0.25, color="k", lw=1.5, zorder=4)
        ax.axhline(0.5, color="gray", ls="--", lw=0.9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Binder", "Nonbinder"])
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("LOO-CV P(Binder)")
        ax.set_title(f"{ENC_NAMES[enc]}\nLOO-CV AUC = {res['auc']:.3f}\n"
                     f"{N_SPLITS}-fold CV AUC = {cv_auc['Mean']:.3f} "
                     f"+/- {cv_auc['SD']:.3f}", fontsize=10)
        ax.grid(True, alpha=0.4)
    axes[0].legend(fontsize=8, loc="center right")
    for enc, res in results.items():
        RocCurveDisplay.from_predictions(
            y, res["loocv"], ax=axes[3],
            name=f"{ENC_NAMES[enc]} ({res['auc']:.3f})",
            color=ENC_COLORS[enc], lw=2)
    axes[3].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[3].set_xlabel("False positive rate")
    axes[3].set_ylabel("True positive rate")
    axes[3].set_title("LOO-CV ROC", fontsize=10)
    axes[3].legend(fontsize=8, loc="lower right")
    axes[3].grid(True, alpha=0.4)
    fig.suptitle(f"Sequence-only baselines, {title} "
                 f"({y.sum()} binders / {(y == 0).sum()} nonbinders), RF",
                 fontsize=12)
    fig.savefig(os.path.join(out_dir, "seq_baseline_auc_by_class.png"),
                dpi=300)
    plt.close(fig)


def split_arm_id(name):
    """Splits a bile-acid arm name into its id namespace and numeric id.

    Arm names run over several id namespaces ("lcam_0739_binder",
    "lcam_rs0009_binder", "lca3s_nl12_nb", "lcam_G0_binder"), so the bare
    number is not unique on its own and the namespace has to travel with it.

    Args:
        name (str): An arm name, e.g. "lcam_rs0009_binder".

    Returns:
        tuple: (namespace, numeric_id). namespace is "" for the bare BA_PYR1
        digits; numeric_id is NaN when the name carries no digits.
    """
    mid = re.sub(r"^(lcam|lca3s)_", "", str(name))
    mid = re.sub(r"_(binder|nb)$", "", mid)
    m = re.match(r"^([A-Za-z]*)(\d+)$", mid)
    if not m:
        return ("", np.nan)
    space = m.group(1)
    return (space if space in ID_MARKERS else "", float(m.group(2)))


def apply_rule(sequences, positions_aas):
    """Predicts binder=1 where all given (position, AA) conditions hold.

    Args:
        sequences (list[str]): Input sequences.
        positions_aas (dict): Maps 1-indexed position to the required amino
            acid at that position.

    Returns:
        numpy.ndarray: Binary predictions, 1 where every condition matches.
    """
    return np.array([
        1 if all(seq[pos - 1].upper() == aa
                 for pos, aa in positions_aas.items()) else 0
        for seq in sequences])


def evaluate_rule(y_true, y_pred, rule_label):
    """Scores one rule's predictions against ground truth.

    Args:
        y_true (numpy.ndarray): True binary labels.
        y_pred (numpy.ndarray): Predicted binary labels (see apply_rule).
        rule_label (str): Rule description, included in the result.

    Returns:
        dict: rule, n_predicted_binder, balanced_accuracy, f1, precision,
        recall.
    """
    return {
        "rule": rule_label,
        "n_predicted_binder": int(y_pred.sum()),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
    }


def motif_rules(sequences, groups, seq_ids, y, out_dir):
    """Runs the positional-motif rule classifier and writes its outputs.

    Args:
        sequences (list[str]): Input sequences.
        groups (list[str]): Per-arm group keys.
        seq_ids (list[str]): Per-arm names.
        y (numpy.ndarray): Binary labels.
        out_dir (str): Folder for the PNG and the predictions CSV.

    Returns:
        pandas.DataFrame: Every rule's scores, single and multi-position.
    """
    from itertools import combinations

    print("\n  === Single-position rules ===")
    single = [evaluate_rule(y, apply_rule(sequences, {p: a}), f"pos{p}=={a}")
              for p, a in MOTIF_RULES.items()]
    print(pd.DataFrame(single).set_index("rule").to_string())

    print("\n  === Pairwise rules ===")
    pairs = [evaluate_rule(y, apply_rule(sequences, {p1: a1, p2: a2}),
                           f"pos{p1}=={a1} & pos{p2}=={a2}")
             for (p1, a1), (p2, a2) in combinations(MOTIF_RULES.items(), 2)]
    print(pd.DataFrame(pairs).set_index("rule")
          .sort_values("balanced_accuracy", ascending=False).to_string())

    print("\n  === Full motif rule (all positions) ===")
    full = evaluate_rule(y, apply_rule(sequences, MOTIF_RULES),
                         " & ".join(f"pos{p}=={a}"
                                    for p, a in MOTIF_RULES.items()))
    print(pd.Series(full).to_string())

    results_df = pd.DataFrame(single + pairs + [full])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    sc = axes[0].scatter(results_df["recall"], results_df["precision"],
                         s=results_df["n_predicted_binder"] * 3 + 20,
                         c=results_df["balanced_accuracy"], cmap="viridis",
                         alpha=0.8, edgecolors="k", linewidths=0.4)
    for _, row in results_df[results_df["rule"].str.count("&") == 0].iterrows():
        axes[0].annotate(row["rule"], xy=(row["recall"], row["precision"]),
                         xytext=(4, 4), textcoords="offset points", fontsize=7)
    plt.colorbar(sc, ax=axes[0], label="Balanced Accuracy")
    axes[0].set_xlabel("Recall", fontsize=11)
    axes[0].set_ylabel("Precision", fontsize=11)
    axes[0].set_title("Precision-Recall by rule\n"
                      "(point size = n predicted binder)", fontsize=11)
    axes[0].grid(True, alpha=0.4)

    ordered = results_df.sort_values("balanced_accuracy", ascending=True)
    colors = ["#4C72B0" if "&" not in r else "#DD8452"
              for r in ordered["rule"]]
    axes[1].barh(range(len(ordered)), ordered["balanced_accuracy"],
                 color=colors, alpha=0.85)
    axes[1].set_yticks(range(len(ordered)))
    axes[1].set_yticklabels(ordered["rule"], fontsize=7)
    axes[1].set_xlabel("Balanced Accuracy", fontsize=11)
    axes[1].set_title("Balanced accuracy by rule", fontsize=11)
    axes[1].axvline(0.5, color="gray", ls="--", lw=0.9, label="Random")
    axes[1].legend(handles=[mpatches.Patch(color="#4C72B0",
                                           label="Single-position"),
                            mpatches.Patch(color="#DD8452",
                                           label="Multi-position")],
                   fontsize=9)
    axes[1].grid(True, alpha=0.4, axis="x")
    fig.savefig(os.path.join(out_dir, "motif_rule_classifier.png"), dpi=150)
    plt.close(fig)

    best_pos, best_aa = max(
        MOTIF_RULES.items(),
        key=lambda x: balanced_accuracy_score(
            y, apply_rule(sequences, {x[0]: x[1]})))
    y_pred_best = apply_rule(sequences, {best_pos: best_aa})
    print(f"\n  === Per-sequence breakdown: best single rule "
          f"pos{best_pos}=={best_aa} ===")
    breakdown = pd.DataFrame({
        "seq_id": seq_ids,
        "group": groups,
        "true_y": y,
        "predicted": y_pred_best,
        "correct": y_pred_best == y,
        "AA_at_pos": [seq[best_pos - 1].upper() for seq in sequences],
    })
    print(f"  {int((~breakdown['correct']).sum())} incorrect of "
          f"{len(breakdown)}")
    breakdown.to_csv(os.path.join(out_dir, "motif_rule_predictions.csv"),
                     index=False)
    return results_df


def cohort_run(key, ligand, label, args):
    """Runs the full DOE for one cohort and writes its folder.

    Args:
        key (str): Short cohort key, e.g. "lcam".
        ligand: "LCAM", "LCA3S", or None to pool both arms.
        label (str): Human-readable cohort name.
        args (argparse.Namespace): Parsed CLI args.

    Returns:
        tuple: (summary_rows, supplement_rows) for the two roll-up CSVs.
    """
    out_dir = os.path.join(args.out_root, f"{args.tag}_{key}")
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 78)
    print(f"COHORT {key}  ({label})  ->  {out_dir}")
    print("=" * 78)

    sequences, groups, seq_ids, y = load_cohort(args.ba_table, ligand,
                                                args.label_col)
    print(f"Loaded {len(sequences)} arms: Binder={y.sum()} "
          f"Non-binder={(y == 0).sum()}")
    dup = duplicate_report(sequences, y, key)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    print(f"\n--- Fold composition (n_splits={N_SPLITS}) ---")
    for fold, (tr, te) in enumerate(cv.split(sequences, y)):
        print(f"  Fold {fold+1}: train = {y[tr].sum()}B / {(y[tr]==0).sum()}N"
              f"  |  test = {y[te].sum()}B / {(y[te]==0).sum()}N")

    n_var = len(variable_positions(sequences))
    print(f"\nOHE feature dims : {n_var} pos x 20 AAs   = {n_var*20}")
    print(f"PCP feature dims : {n_var} pos x {N_PROPS} props = {n_var*N_PROPS}")
    print(f"MW  feature dims : {n_var} pos x 1 scalar = {n_var}")

    results, summary_rows = {}, []
    for enc in ENCODERS:
        print(f"\n--- {enc}: {N_SPLITS}-fold CV + permutation test ---",
              flush=True)
        metrics, obs, pval, perm = run_cv(enc, sequences, y, cv,
                                          n_perm=args.n_permutations)
        print(metrics.to_string())
        print(f"Permutation p-val: {pval:.3f}" if not np.isnan(pval)
              else "Permutation test skipped")
        print(f"--- {enc}: LOO-CV ({len(y)} fits) ---", flush=True)
        loocv = run_loocv(enc, sequences, y)
        auc = roc_auc_score(y, loocv)
        print(f"{enc} LOO-CV AUC: {auc:.4f}")
        results[enc] = {"metrics": metrics, "obs": obs, "pval": pval,
                        "perm": perm, "loocv": loocv, "auc": auc}

        row = {"cohort": key, "arm": label, "encoding": enc,
               "cv_scheme": "ungrouped", "n_features": n_var * N_PER_POS[enc],
               "evaluation": f"{N_SPLITS}-fold StratifiedKFold, no grouping; "
                             f"LOO-CV for the per-arm probabilities",
               "n": len(y), "n_binders": int(y.sum()),
               "n_nonbinders": int((y == 0).sum()), "base_rate": float(y.mean()),
               "loocv_roc_auc": float(auc), "permutation_p": pval,
               "n_splits": N_SPLITS, "sd_basis": f"across the {N_SPLITS} CV folds"}
        for m in METRICS:
            row[m] = float(metrics.loc[m, "Mean"])
            row[f"{m}_sd"] = float(metrics.loc[m, "SD"])
        row.update(dup)
        summary_rows.append(row)

    pd.DataFrame({
        "seq_id": seq_ids, "group": groups, "binary_y": y,
        **{f"{k}_{e.lower()}": v for e in ENCODERS
           for k, v in [("p_binder", results[e]["loocv"].round(3)),
                        ("correct", (results[e]["loocv"] >= 0.5).astype(int) == y)]},
    }).to_csv(os.path.join(out_dir, "loocv_predictions_all.csv"), index=False)

    for enc in ENCODERS:
        feature_importance_plot(make_pipe(enc).fit(sequences, y), enc, out_dir)
    individual_plots(results, groups, y, out_dir)
    comparison_plots(results, groups, y, seq_ids, out_dir,
                     f"{args.tag} {label}")
    motif_rules(sequences, groups, seq_ids, y, out_dir)

    print("\n" + "=" * 72)
    print(f"Sequence Baseline Comparison Summary - {label}")
    print("=" * 72)
    hdr = f"{'Metric':<22}" + "".join(f"{e+' Mean':>11}{e+' SD':>9}"
                                      for e in ENCODERS)
    print(hdr)
    print("-" * len(hdr))
    for m in METRICS:
        print(f"{m:<22}" + "".join(
            f"{results[e]['metrics'].loc[m,'Mean']:>11.3f}"
            f"{results[e]['metrics'].loc[m,'SD']:>9.3f}" for e in ENCODERS))
    print("-" * len(hdr))
    print(f"{'Permutation p-val':<22}" + "".join(
        f"{results[e]['pval']:>11.3f}{'':>9}" for e in ENCODERS))
    print(f"{'LOO-CV AUC':<22}" + "".join(
        f"{results[e]['auc']:>11.4f}{'':>9}" for e in ENCODERS))
    print(f"\nAll outputs written to: {out_dir}")

    supplement_rows = []
    if args.supplement:
        supplement_rows = grouped_supplement(key, label, sequences, y, n_var,
                                             args)
    return summary_rows, supplement_rows


def grouped_supplement(key, label, sequences, y, n_var, args):
    """Scores the same encodings under grouped CV, as the non-leaky counterpart.

    The DOE being reproduced grades with ungrouped folds, which on this
    library puts near-identical designs, and on the pooled cohort byte-
    identical ones, on both sides of a fold boundary. This re-scores the same
    pipelines with StratifiedGroupKFold over sequence-identity clusters so the
    size of that gap is on the record next to the headline numbers.

    Args:
        key (str): Short cohort key.
        label (str): Human-readable cohort name.
        sequences (list[str]): Input sequences.
        y (numpy.ndarray): Binary labels.
        n_var (int): Number of variable positions, for the feature count.
        args (argparse.Namespace): Parsed CLI args.

    Returns:
        list[dict]: One row per encoding.
    """
    thr = args.identity_threshold
    groups = sequence_similarity_groups(sequences, identity_threshold=thr)
    n_groups = len(set(groups))
    print(f"\n--- Grouped supplement: identity {thr:g} -> {n_groups} groups "
          f"from {len(sequences)} arms ---")
    if n_groups == len(sequences):
        print("  WARNING: one group per arm, so the grouping is a no-op and "
              "these rows are not meaningfully different from the ungrouped "
              "ones.")
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                              random_state=RANDOM_STATE)
    empty = sum(1 for _, te in cv.split(sequences, y, groups=groups)
                if y[te].sum() == 0)
    if empty:
        print(f"  NOTE: {empty} of {N_SPLITS} folds hold no binder, so ROC AUC "
              f"is undefined there and the mean is over the remaining folds.")

    rows = []
    for enc in ENCODERS:
        print(f"  {enc}...", flush=True)
        metrics, obs, pval, _ = run_cv(enc, sequences, y, cv, groups=groups,
                                       n_perm=args.supplement_permutations)
        oof = cross_val_predict(make_pipe(enc),
                                np.asarray(sequences, dtype=object), y, cv=cv,
                                groups=groups, method="predict_proba")[:, 1]
        oof_auc = roc_auc_score(y, oof)
        print(f"    grouped {N_SPLITS}-fold AUC "
              f"{metrics.loc['roc_auc','Mean']:.3f}, pooled out-of-fold AUC "
              f"{oof_auc:.3f}")
        row = {"cohort": key, "arm": label, "encoding": enc,
               "cv_scheme": f"grouped_{thr:g}",
               "n_features": n_var * N_PER_POS[enc],
               "evaluation": f"{N_SPLITS}-fold StratifiedGroupKFold, grouped "
                             f"by sequence identity {thr:g} ({n_groups} "
                             f"groups); pooled out-of-fold AUC replaces LOO-CV",
               "n": len(y), "n_binders": int(y.sum()),
               "n_nonbinders": int((y == 0).sum()),
               "base_rate": float(y.mean()), "oof_roc_auc": float(oof_auc),
               "permutation_p": pval, "n_splits": N_SPLITS,
               "n_groups": n_groups, "folds_without_binders": empty,
               "sd_basis": f"across the {N_SPLITS} CV folds"}
        for m in METRICS:
            row[m] = float(metrics.loc[m, "Mean"])
            row[f"{m}_sd"] = float(metrics.loc[m, "SD"])
        rows.append(row)
    return rows


def main():
    """Runs every cohort and writes the two roll-up tables."""
    args = parse_args()
    summary, supplement = [], []
    for key, ligand, label in COHORTS:
        s, g = cohort_run(key, ligand, label, args)
        summary += s
        supplement += g

    front = ["cohort", "arm", "encoding", "cv_scheme", "n_features",
             "evaluation", "n", "n_binders", "n_nonbinders", "base_rate"]
    metric_cols = [c for m in METRICS for c in (m, f"{m}_sd")]

    out = pd.DataFrame(summary)
    out = out[front + metric_cols + [c for c in out.columns
                                     if c not in front + metric_cols]]
    out.to_csv(args.summary_out, index=False)
    print(f"\nSaved -> {args.summary_out}  ({len(out)} rows)")

    if supplement:
        sup = pd.DataFrame(supplement)
        sup = sup[front + metric_cols + [c for c in sup.columns
                                         if c not in front + metric_cols]]
        sup.to_csv(args.supplement_out, index=False)
        print(f"Saved -> {args.supplement_out}  ({len(sup)} rows)")

        show = ["arm", "encoding", "balanced_accuracy", "roc_auc"]
        merged = pd.concat([out.assign(scheme="ungrouped")[show + ["scheme",
                                                                   "loocv_roc_auc"]],
                            sup.assign(scheme=f"grouped_{args.identity_threshold:g}")
                            [show + ["scheme", "oof_roc_auc"]]])
        print("\nUngrouped (the reproduced DOE) vs grouped (supplement):")
        print(merged.to_string(index=False, na_rep="-",
                               float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
