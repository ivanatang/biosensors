#!/usr/bin/env python3
"""Names the arms the MD model and the one-hot sequence baseline get wrong, and tests what they share.

A companion to ba_seq_md_errors.py restricted to the three bile-acid tasks
(lcam, lca3s, pooled) and pinned to one-hot encoding, so every panel reports
the same sequence model rather than whichever encoding happened to win that
task. OHE costs a little AUC against the per-task best on lcam and pooled and
is the best on lca3s; the figure prints its AUC next to the MD model's so the
cost is visible rather than hidden.

Beyond the agreement counts, two questions:

  * What do the arms the MD model gets wrong have in common?
  * What do the arms the sequence baseline gets wrong have in common?

Each error set is compared against the arms the same model calls correctly,
over the true label, the ligand, how many of the six binder-motif residues the
arm carries, its sequence-identity cluster size, whether its sequence appears
on another arm, and every numeric MD feature in the table. Fisher's exact for
the categorical variables, Mann-Whitney for the numeric ones, Benjamini-
Hochberg across all tests within a task so the feature sweep cannot manufacture
a hit by sheer count.

The motif-match count is the variable the conserved-motif work predicts will
matter: an arm carrying few binder residues but labelled binder, or many but
labelled nonbinder, is exactly what a motif lookup must miss.

Usage:
    python ba_error_commonality.py
    python ba_error_commonality.py --encoding PCP
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score

from ba_retrain_eval import prepare_mode
from ba_seq_md_errors import CATEGORIES, at_prevalence, contingency
from ml_utils import DEFAULT_THRESHOLD, PRODUCTION_THRESHOLD
from seq_utils import sequence_similarity_groups

TASKS = ["lcam", "lca3s", "pooled"]
TASK_LABEL = {"lcam": "lcam (LCA arms)", "lca3s": "lca3s (LCA-3-S arms)",
              "pooled": "pooled (both ligands)"}

# The six positions baseline.ipynb's motif rules name, with the binder residue
# at each. Used only as a descriptive score here, never as a classifier.
MOTIF = {81: "D", 83: "L", 92: "M", 141: "K", 159: "I", 163: "G"}

# Columns that identify an arm rather than describe it, kept out of the sweep.
NON_FEATURES = {"name", "Group", "Label", "Label_corr", "Sequence", "Ligand",
                "ba_id", "design", "true_label", "pocket_sequence", "pdb"}


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--label_col", default="Label_corr")
    p.add_argument("--encoding", default="OHE", choices=["OHE", "PCP", "MW"])
    p.add_argument("--seq_oof", default="ba_seq_oof_per_arm.csv.gz")
    p.add_argument("--md_oof",
                   default="analysis/ML/task_perf/ba_task_perf_oof.csv.gz")
    p.add_argument("--identity_threshold", type=float, default=0.875)
    p.add_argument("--out", default="analysis/ML/ba_error_commonality.png")
    p.add_argument("--table_out", default="ba_error_commonality.csv")
    p.add_argument("--roster_out", default="ba_error_roster.csv")
    return p.parse_args()


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values.

    Args:
        pvals (numpy.ndarray): Raw p-values.

    Returns:
        numpy.ndarray: Adjusted p-values, in the input order.
    """
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    adj, prev = np.empty(n), 1.0
    for rank, i in enumerate(np.argsort(p)[::-1]):
        prev = min(prev, p[i] * n / (n - rank))
        adj[i] = prev
    return adj


def build_task(task, args, seq_oof, md_oof):
    """Assembles one task's arms with both models' calls and its descriptors.

    Args:
        task (str): "lcam", "lca3s" or "pooled".
        args (argparse.Namespace): Parsed CLI args.
        seq_oof (pandas.DataFrame): Cached sequence out-of-fold probabilities.
        md_oof (pandas.DataFrame): MD out-of-fold probabilities, seed-averaged.

    Returns:
        tuple: (df, seq_auc, md_auc) where df holds one row per arm.
    """
    ba, _, y, _, _ = prepare_mode(args.ba_table, task, args.label_col,
                                  with_role_bridge=True, verbose=False)
    ba = ba.reset_index(drop=True)
    seqs = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(
        seqs, identity_threshold=args.identity_threshold)

    s = (seq_oof[(seq_oof.task == task) & (seq_oof.encoding == args.encoding)]
         .sort_values("row"))
    m = md_oof[md_oof.task == task].sort_values("row")
    assert len(s) == len(ba) == len(m), f"row count mismatch for {task}"
    seq_prob, md_prob = s["prob"].to_numpy(), m["prob"].to_numpy()

    # Prevalence-matched, as in ba_seq_md_errors.py: with the two families on
    # different calibrations, matching the count of predicted binders is what
    # makes "right" and "wrong" mean the same thing for both.
    seq_ok = at_prevalence(seq_prob, y) == y
    md_ok = at_prevalence(md_prob, y) == y

    counts = pd.Series(groups).value_counts()
    df = ba.copy()
    df["y"] = y
    df["seq_prob"], df["md_prob"] = seq_prob, md_prob
    df["seq_correct"], df["md_correct"] = seq_ok, md_ok
    df["cluster_size"] = [counts[g] for g in groups]
    df["has_duplicate_sequence"] = pd.Series(seqs).duplicated(keep=False).values
    df["n_motif_match"] = [sum(sq[p - 1].upper() == aa
                               for p, aa in MOTIF.items()) for sq in seqs]
    df["task"] = task
    df["category"] = np.select(
        [seq_ok & md_ok, seq_ok & ~md_ok, ~seq_ok & md_ok],
        ["both_right", "seq_right_md_wrong", "seq_wrong_md_right"],
        default="both_wrong")
    return df, roc_auc_score(y, seq_prob), roc_auc_score(y, md_prob)


def commonality(df, mask, label, task):
    """Tests what separates one error set from the arms that model calls right.

    Args:
        df (pandas.DataFrame): One task's arms.
        mask (numpy.ndarray): True for the arms in the error set.
        label (str): Name of the error set, carried into the output.
        task (str): Task name.

    Returns:
        pandas.DataFrame: One row per variable, with effect and adjusted p.
    """
    rows = []
    cat_vars = {"true_label_is_binder": df["y"].astype(bool).values,
                "has_duplicate_sequence": df["has_duplicate_sequence"].values}
    if df["Ligand"].nunique() > 1:
        cat_vars["is_lca3s"] = (df["Ligand"] == "LCA3S").values
    for name, v in cat_vars.items():
        tab = [[int((mask & v).sum()), int((mask & ~v).sum())],
               [int((~mask & v).sum()), int((~mask & ~v).sum())]]
        _, p = fisher_exact(tab)
        rows.append({"variable": name, "kind": "categorical",
                     "error_rate_if_true":
                         float(mask[v].mean()) if v.sum() else np.nan,
                     "error_rate_if_false":
                         float(mask[~v].mean()) if (~v).sum() else np.nan,
                     "p_raw": p})

    num_vars = ["n_motif_match", "cluster_size"] + [
        c for c in df.columns
        if c not in NON_FEATURES and c not in
        {"y", "seq_prob", "md_prob", "seq_correct", "md_correct", "task",
         "category", "cluster_size", "has_duplicate_sequence",
         "n_motif_match"}
        and pd.api.types.is_numeric_dtype(df[c])]
    for name in num_vars:
        a, b = df.loc[mask, name].dropna(), df.loc[~mask, name].dropna()
        if len(a) < 3 or len(b) < 3 or a.nunique() + b.nunique() < 3:
            continue
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append({"variable": name, "kind": "numeric",
                     "median_in_errors": float(a.median()),
                     "median_in_rest": float(b.median()), "p_raw": p})

    out = pd.DataFrame(rows)
    out["p_adj"] = bh_fdr(out["p_raw"].values)
    out.insert(0, "task", task)
    out.insert(1, "error_set", label)
    out.insert(2, "n_errors", int(mask.sum()))
    return out.sort_values("p_adj")


def draw(frames, aucs, stats, args):
    """Draws the agreement, rescue, motif and roster panels.

    Args:
        frames (dict): Task to its per-arm DataFrame.
        aucs (dict): Task to (seq_auc, md_auc).
        stats (pandas.DataFrame): Combined commonality results.
        args (argparse.Namespace): Parsed CLI args.
    """
    fig = plt.figure(figsize=(17, 15.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.30,
                          wspace=0.18, left=0.055, right=0.985, top=0.895,
                          bottom=0.045)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    x = np.arange(len(TASKS))

    # Panel A: the four agreement categories.
    bottom = np.zeros(len(TASKS))
    for key, label, color in CATEGORIES:
        vals = np.array([int((frames[t].category == key).sum())
                         for t in TASKS], dtype=float)
        ax_a.bar(x, vals, 0.6, bottom=bottom, color=color, label=label)
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v:
                ax_a.text(xi, b + v / 2, f"{int(v)}", ha="center",
                          va="center", fontsize=10, fontweight="bold")
        bottom += vals
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(
        [f"{TASK_LABEL[t]}\nOHE AUC {aucs[t][0]:.3f}\nMD AUC {aucs[t][1]:.3f}"
         for t in TASKS], fontsize=9)
    ax_a.set_ylabel("Arms", fontsize=11)
    ax_a.set_title("A. Agreement, prevalence-matched operating point",
                   fontsize=12)
    ax_a.legend(fontsize=9, loc="upper left")
    ax_a.grid(True, alpha=0.4, axis="y")

    # Panel B: MD's score on the arms OHE gets wrong.
    rng = np.random.default_rng(42)
    for xi, t in enumerate(TASKS):
        d = frames[t][~frames[t].seq_correct]
        thr = PRODUCTION_THRESHOLD.get(t, DEFAULT_THRESHOLD)
        ax_b.hlines(thr, xi - 0.42, xi + 0.42, color="black", lw=1.2, ls="--",
                    label="MD frozen threshold" if xi == 0 else None)
        for lab, color, off in ((1, "#648FFF", -0.17), (0, "#DC267F", 0.17)):
            dd = d[d.y == lab]
            if not len(dd):
                continue
            ax_b.scatter(xi + off + rng.uniform(-0.07, 0.07, len(dd)),
                         dd.md_prob, color=color, s=40, edgecolors="k",
                         linewidths=0.4, alpha=0.9,
                         label=("true binder" if lab else "true nonbinder")
                         if xi == 0 else None)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(
        [f"{TASK_LABEL[t]}\n{int((~frames[t].seq_correct).sum())} OHE errors\n"
         f"MD fixes {int((frames[t].category == 'seq_wrong_md_right').sum())}"
         for t in TASKS], fontsize=9)
    ax_b.set_ylabel("MD out-of-fold P(binder)", fontsize=11)
    ax_b.set_ylim(-0.03, 1.03)
    ax_b.set_title("B. MD's score on the arms OHE gets wrong", fontsize=12)
    ax_b.legend(fontsize=9, loc="upper right")
    ax_b.grid(True, alpha=0.4, axis="y")

    # Panel C: the motif-match count, the variable the motif work predicts.
    d = frames["pooled"]
    groups_plot = [("Binder,\nOHE right", (d.y == 1) & d.seq_correct),
                   ("Binder,\nOHE wrong", (d.y == 1) & ~d.seq_correct),
                   ("Nonbinder,\nOHE right", (d.y == 0) & d.seq_correct),
                   ("Nonbinder,\nOHE wrong", (d.y == 0) & ~d.seq_correct),
                   ("Binder,\nMD wrong", (d.y == 1) & ~d.md_correct),
                   ("Nonbinder,\nMD wrong", (d.y == 0) & ~d.md_correct)]
    colors_c = ["#648FFF", "#648FFF", "#DC267F", "#DC267F", "#4D4D4D", "#4D4D4D"]
    for xi, ((lab, m), col) in enumerate(zip(groups_plot, colors_c)):
        v = d.loc[m, "n_motif_match"].to_numpy()
        if not len(v):
            continue
        ax_c.scatter(xi + rng.uniform(-0.16, 0.16, len(v)), v, color=col,
                     s=34, alpha=0.55 if xi % 2 == 0 else 0.95,
                     edgecolors="k", linewidths=0.35, zorder=3)
        ax_c.hlines(np.median(v), xi - 0.3, xi + 0.3, color="black", lw=2,
                    zorder=4)
        ax_c.text(xi, 6.45, f"n={len(v)}\nmed {np.median(v):.0f}",
                  ha="center", fontsize=8)
    ax_c.set_xticks(range(len(groups_plot)))
    ax_c.set_xticklabels([g[0] for g in groups_plot], fontsize=8.5)
    ax_c.set_ylabel("Binder-motif residues carried (of 6)", fontsize=11)
    ax_c.set_ylim(-0.4, 7.2)
    ax_c.set_title("C. Pooled task: what the errors look like in motif space\n"
                   "(open = called right, solid = called wrong)", fontsize=12)
    ax_c.grid(True, alpha=0.4, axis="y")

    # Panel D: the arms themselves, named.
    ax_d.axis("off")
    ax_d.set_title("D. Which arms each model gets wrong (pooled task)",
                   fontsize=12, loc="left")
    d = frames["pooled"]
    blocks = [("Sequence right, MD wrong", "seq_right_md_wrong", "#648FFF"),
              ("Sequence wrong, MD right", "seq_wrong_md_right", "#DC267F"),
              ("Both wrong", "both_wrong", "#4D4D4D")]
    ytop = 0.97
    for title, key, color in blocks:
        sub = d[d.category == key].sort_values(["y", "name"])
        names = [f"{r['name']}{'*' if r.y == 1 else ''}"
                 for _, r in sub.iterrows()]
        ax_d.text(0.0, ytop, f"{title}  (n={len(names)})", fontsize=10,
                  fontweight="bold", color=color, transform=ax_d.transAxes,
                  va="top")
        ytop -= 0.035
        per_line = 3
        for i in range(0, len(names), per_line):
            ax_d.text(0.01, ytop, ",  ".join(names[i:i + per_line]),
                      fontsize=7.6, transform=ax_d.transAxes, va="top",
                      family="monospace")
            ytop -= 0.026
        ytop -= 0.022
    ax_d.text(0.0, ytop, "* marks a true binder; unmarked arms are true "
                         "nonbinders (False Positive).", fontsize=8.5,
              style="italic", transform=ax_d.transAxes, va="top")

    hits = stats[(stats.p_adj < 0.05)]
    top = "; ".join(
        f"{r.error_set.replace('_', ' ')} on {r.task}: {r.variable}"
        for _, r in hits.drop_duplicates(["task", "error_set"]).head(4).iterrows()
    ) or "no variable survived correction in any error set"
    fig.suptitle(
        "Do the MD model and the one-hot sequence baseline fail on the same "
        "arms?\n"
        "Three bile-acid tasks, matched folds (StratifiedGroupKFold, 0.875 "
        "identity clustering), probabilities averaged over 20 fold layouts, "
        "both models thresholded to predict the cohort's own number of "
        "binders.\n"
        f"Strongest shared property of an error set (BH q < 0.05): {top}",
        fontsize=12.5, y=0.985)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved -> {args.out}")


def main():
    """Builds the per-arm table, runs the commonality tests and draws."""
    args = parse_args()
    seq_oof = pd.read_csv(args.seq_oof)
    md_oof = (pd.read_csv(args.md_oof).groupby(["task", "row"])
              .agg(y=("y", "first"), prob=("prob", "mean")).reset_index())

    frames, aucs, stat_frames = {}, {}, []
    for task in TASKS:
        df, sa, ma = build_task(task, args, seq_oof, md_oof)
        frames[task], aucs[task] = df, (sa, ma)
        c = contingency(df.seq_correct.values, df.md_correct.values)
        print(f"\n=== {task}: n={len(df)}, OHE AUC {sa:.3f}, MD AUC {ma:.3f} ===")
        print("   " + ", ".join(f"{k}={v}" for k, v in c.items()))
        for label, mask in (("md_wrong", ~df.md_correct.values),
                            ("seq_wrong", ~df.seq_correct.values),
                            ("both_wrong", (~df.md_correct
                                            & ~df.seq_correct).values)):
            s = commonality(df, mask, label, task)
            stat_frames.append(s)
            sig = s[s.p_adj < 0.05]
            print(f"  {label} (n={int(mask.sum())}): "
                  f"{len(sig)} variable(s) at q<0.05"
                  + (": " + ", ".join(
                      f"{r.variable} (q={r.p_adj:.3g})"
                      for _, r in sig.head(6).iterrows()) if len(sig) else ""))

    stats = pd.concat(stat_frames, ignore_index=True)
    stats.to_csv(args.table_out, index=False)
    roster = pd.concat(
        [f[["task", "name", "Ligand", "y", "n_motif_match", "cluster_size",
            "has_duplicate_sequence", "seq_prob", "md_prob", "seq_correct",
            "md_correct", "category"]] for f in frames.values()],
        ignore_index=True)
    roster.to_csv(args.roster_out, index=False)
    print(f"\nSaved -> {args.table_out}")
    print(f"Saved -> {args.roster_out}")
    draw(frames, aucs, stats, args)


if __name__ == "__main__":
    main()
