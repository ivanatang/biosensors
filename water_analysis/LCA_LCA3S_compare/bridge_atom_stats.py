#!/usr/bin/env python3
"""Cohort statistics and figure for the atom-resolved water bridge.

Reads the per-arm outputs of bridge_atom_analysis.py and writes:
    ba_bridge_atom_per_arm.csv   one row per arm
    ba_bridge_atom_stats.csv     binder vs nonbinder effects and paired ligand tests
    ba_bridge_atom.png           summary figure

Labels are the 2026-11-20 corrected ones (column Label_corr): seven arms
differ from the original 228-arm labels.

Statistical unit is the arm (one 500 ns run each), never the frame. Binders
are a tight sequence family, so effects also get a confidence interval from
resampling whole sequence clusters (identity 0.875); an interval spanning
zero means the family, not the class, could explain the effect. Paired
ligand tests use only designs simulated with both ligands, so the protein
sequence is held fixed.

Usage:
    python bridge_atom_stats.py --data DIR --labels arm_labels_228.csv
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # repo root
from seq_utils import sequence_similarity_groups

COLOR = {1: "#648FFF", 0: "#DC267F"}   # Binder / False Positive, project palette
LIG = {"LCAM": "LCA", "LCA3S": "LCA-3-S"}
METRICS = {"legacy_occ": "4 Å, whole core (existing feature)", "common_occ": "4 Å, atoms both ligands have",
           "polar_occ": "3.5 Å polar contacts on all three legs", "hbond_occ": "H-bonds on all three legs",
           "site_occ": "water at Pro88 O / Arg116 N (site formed)",
           "direct116N": "any ligand O directly H-bonded to Arg116 N",
           # The "_nuc" pair is the superseded head-group-only definition, kept so the
           # cost of having ignored the tail carboxylate stays visible: a flipped arm
           # reads zero there and nonzero above. tail_up is how often the ligand sits
           # flipped at all.
           "hbond_nuc_occ": "H-bonds on all legs, head group only (old)",
           "direct116N_nuc": "head-group O directly H-bonded to Arg116 N (old)",
           "tail_up": "tail carboxylate nearest the gate-latch midpoint"}


def per_arm(data: str, labels: pd.DataFrame) -> pd.DataFrame:
    """Collects one row of occupancies per arm.

    Args:
        data: Directory of bridge_atom_analysis.py outputs.
        labels: Arm labels indexed by key.

    Returns:
        DataFrame indexed by key. site_occ is conditional on the Pro88 O and
        Arg116 N being within 7 A, i.e. on the site existing.
    """
    rows = []
    for k in labels.index:
        s = pd.read_csv(f"{data}/{k}_summary.csv").iloc[0]
        f = pd.read_csv(f"{data}/{k}_frames.csv.gz")
        formed = f.p88o_r116n <= 7.0
        w = f.site_water > 0
        d = f.hb_dir_116N == 1
        d_nuc = f.hb_dir_116N_nuc == 1
        both = formed & d if (formed & d).sum() >= 60 else None
        free = formed & ~d
        rows.append(dict(key=k, legacy_occ=s.legacy_occ, common_occ=s.common_occ, polar_occ=s.polar_occ,
                         hbond_occ=s.hbond_occ, direct116N=d.mean(),
                         hbond_nuc_occ=(f.n_hbond_nuc > 0).mean(), direct116N_nuc=d_nuc.mean(),
                         tail_up=f.mid_class.isin(("COO", "C_tail")).mean(),
                         site_occ=w[formed].mean() if formed.any() else np.nan,
                         site_occ_bound=w[both].mean() if both is not None and free.sum() >= 60 else np.nan,
                         site_occ_free=w[free].mean() if both is not None and free.sum() >= 60 else np.nan))
    return pd.DataFrame(rows).set_index("key").join(labels)


def cliffs(a, b) -> tuple:
    """Cliff's delta and Mann-Whitney p.

    Args:
        a (array-like): Binder values.
        b (array-like): Nonbinder values.

    Returns:
        tuple: (delta, p), delta positive when binders are higher.
    """
    u = mannwhitneyu(a, b)
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def cluster_ci(d: pd.DataFrame, m: str, n: int = 1000, seed: int = 0) -> tuple:
    """95% interval of Cliff's delta from resampling sequence clusters.

    Args:
        d: Arms with Label_corr, grp and m.
        m: Metric column.
        n: Bootstrap draws.
        seed: RNG seed.

    Returns:
        tuple: (low, high).
    """
    rng = np.random.default_rng(seed)
    g, out = [x for _, x in d.groupby("grp")], []
    for _ in range(n):
        y = pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])
        a, b = y[y.Label_corr == 1][m], y[y.Label_corr == 0][m]
        if len(a) > 2 and len(b) > 2:
            out.append(cliffs(a, b)[0])
    return tuple(np.percentile(out, [2.5, 97.5]))


def statistics(t: pd.DataFrame) -> pd.DataFrame:
    """Binder-vs-nonbinder effects and paired ligand tests.

    Args:
        t: Output of per_arm().

    Returns:
        DataFrame of one row per test.
    """
    rows = []
    for lig in LIG:
        d = t[t.Ligand == lig]
        for m in METRICS:
            e = d[d[m].notna()]
            a, b = e[e.Label_corr == 1][m], e[e.Label_corr == 0][m]
            delta, p = cliffs(a, b)
            lo, hi = cluster_ci(e, m)
            rows.append(dict(test="binder_vs_nonbinder", ligand=lig, metric=m, n=len(e), median_1=a.median(),
                             median_0=b.median(), effect=delta, p=p, ci_low=lo, ci_high=hi))
    t = t.assign(id=[k.split("_", 1)[1] for k in t.index])
    for m in METRICS:
        w = t.pivot(index="id", columns="Ligand", values=m).dropna()
        rows.append(dict(test="paired_LCA3S_minus_LCA", ligand="both", metric=m, n=len(w),
                         median_1=w.LCA3S.median(), median_0=w.LCAM.median(),
                         effect=(w.LCA3S > w.LCAM).mean(), p=wilcoxon(w.LCA3S, w.LCAM).pvalue))
    e = t[(t.Ligand == "LCA3S") & t.site_occ_bound.notna()]
    rows.append(dict(test="site_water_when_direct_contact_present_vs_absent", ligand="LCA3S", metric="site_occ",
                     n=len(e), median_1=e.site_occ_bound.median(), median_0=e.site_occ_free.median(),
                     effect=(e.site_occ_bound < e.site_occ_free).mean(), p=wilcoxon(e.site_occ_bound, e.site_occ_free).pvalue))
    return pd.DataFrame(rows)


def figure(t: pd.DataFrame, out: str) -> None:
    """Draws the six metrics, by ligand and class.

    Args:
        t: Output of per_arm().
        out: PNG path.
    """
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, (m, title) in zip(axes.ravel(), METRICS.items()):
        for i, lig in enumerate(LIG):
            for j, lab in enumerate((0, 1)):
                v = t[(t.Ligand == lig) & (t.Label_corr == lab)][m].dropna()
                x = i * 2.6 + j
                ax.boxplot(v, positions=[x], widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="black"),
                           boxprops=dict(facecolor=COLOR[lab], alpha=0.35, edgecolor=COLOR[lab]),
                           whiskerprops=dict(color=COLOR[lab]), capprops=dict(color=COLOR[lab]))
                ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=COLOR[lab], alpha=0.8, linewidths=0)
        ax.set_xticks([0.5, 3.1], ["LCA", "LCA-3-S"])
        ax.set_xlim(-0.7, 4.3)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.4)
        ax.set_ylabel("fraction of frames")
    for lab, n in ((1, "Binder"), (0, "Nonbinder")):
        axes[0, 2].scatter([], [], color=COLOR[lab], s=30, label=n)
    axes[0, 2].legend(fontsize=9, frameon=False, loc="upper left")
    fig.savefig(out, dpi=300)


def main():
    """Parses arguments and writes the outputs next to this script."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()
    lab = pd.read_csv(a.labels).set_index("key")
    lab["grp"] = sequence_similarity_groups(list(lab.Sequence), identity_threshold=0.875)
    t = per_arm(a.data, lab[["Ligand", "Label_corr", "design", "grp"]])
    t.round(4).to_csv(f"{a.out}/ba_bridge_atom_per_arm.csv")
    st = statistics(t)
    st.to_csv(f"{a.out}/ba_bridge_atom_stats.csv", index=False)
    print(st.round(3).to_string())
    figure(t, f"{a.out}/ba_bridge_atom.png")


if __name__ == "__main__":
    main()
