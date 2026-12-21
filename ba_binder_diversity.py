#!/usr/bin/env python3
"""Measures how diverse in sequence space the pooled model's calls are.

A high-precision cut can be an artefact of the model finding one tightly
related family of designs over and over. This asks how much of the binder
sequence space a cut actually reaches, which is the quantity that matters when
the goal is discovering NEW binders rather than confirming known ones.

Everything is counted per DESIGN, not per arm. One arm is a (design, ligand)
pair, so a design simulated against both LCA and LCA-3-S contributes two arms
with the same sequence; counting arms would double-count the family it belongs
to. A design counts as called if any of its arms is called, and as a binder if
any of its arms is labelled one.

Identity is measured over the VARIABLE positions only. The library designs 16
of 181 residues, so every pair in this cohort is already 91 percent identical
over the full length and full-length identity cannot separate anything.

Usage:
    python ba_binder_diversity.py
    python ba_binder_diversity.py --cut 0.45
"""
import argparse
import os

import numpy as np
import pandas as pd

from ba_retrain_eval import prepare_mode
from ml_utils import PRODUCTION_THRESHOLD
from seq_utils import (hamming_distance_matrix, sequence_similarity_groups,
                       variable_positions)

SWEEP = [0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15]
CLUSTER_IDENTITY = 0.875


def load_designs(ba_table: str, oof_csv: str) -> pd.DataFrame:
    """Collapses the pooled cohort to one row per unique design.

    Args:
        ba_table: Path to the bile-acid feature table CSV.
        oof_csv: Path to the stored out-of-fold prediction table.

    Returns:
        A frame with one row per design, holding its sequence, mean
        out-of-fold probability, binary label, 0.875-identity cluster id and
        whether it carries the called set's shared motif.
    """
    ba, *_ = prepare_mode(ba_table, "pooled", verbose=False)
    ba["seq"] = ba["Sequence"].astype(str).str.strip()
    oof = pd.read_csv(oof_csv)
    oof = oof[oof["task"] == "pooled"]
    # Averaging over seeds first gives each arm one score, which is what a
    # single shipped model would produce; taking the max over a design's arms
    # then asks whether EITHER ligand context would surface that design.
    ba = ba.assign(prob=oof.groupby("row")["prob"].mean()
                   .reindex(range(len(ba))).values)
    d = (ba.groupby("seq")
           .agg(prob=("prob", "max"), binder=("Label_corr", "max"),
                n_arms=("name", "size"))
           .reset_index())
    d["cluster"] = sequence_similarity_groups(
        d["seq"].tolist(), identity_threshold=CLUSTER_IDENTITY)
    return d


def mean_identity(seqs, var_pos) -> float:
    """Returns mean pairwise identity over the given positions, or NaN."""
    if len(seqs) < 2:
        return float("nan")
    reduced = ["".join(s[p] for p in var_pos) for s in seqs]
    d = hamming_distance_matrix(reduced)
    return float(1 - d[np.triu_indices(len(reduced), 1)].mean())


def shared_motif(seqs, var_pos) -> dict:
    """Finds variable positions where every given sequence carries one residue.

    Args:
        seqs: The sequences to test.
        var_pos: Variable positions to consider.

    Returns:
        A dict of 0-indexed position to the residue fixed there.
    """
    out = {}
    for p in var_pos:
        aas = {s[p] for s in seqs}
        if len(aas) == 1:
            out[p] = aas.pop()
    return out


def pairwise_identities(seqs, var_pos) -> np.ndarray:
    """Returns every pairwise identity among the given sequences.

    Args:
        seqs: The sequences to compare.
        var_pos: Positions to measure over, normally the variable ones.

    Returns:
        A 1-D array of identities, empty when fewer than two sequences.
    """
    if len(seqs) < 2:
        return np.array([])
    reduced = ["".join(s[p] for p in var_pos) for s in seqs]
    d = hamming_distance_matrix(reduced)
    return 1 - d[np.triu_indices(len(reduced), 1)]


def diversity_at(cut: float, ba_table: str, oof_csv: str, motif_cut: float = 0.75):
    """Describes the sequence diversity of one cut's calls.

    Args:
        cut: The decision threshold to describe.
        ba_table: Path to the bile-acid feature table CSV.
        oof_csv: Path to the stored out-of-fold prediction table.
        motif_cut: Reference cut whose calls define the known family.

    Returns:
        A dict holding the design-level counts, the cluster coverage, the
        novel-binder count and the pairwise identity arrays for the called
        designs, the true binders and the whole cohort.
    """
    d = load_designs(ba_table, oof_csv)
    var_pos = variable_positions(d["seq"].tolist())
    motif = shared_motif(d.loc[d["prob"] >= motif_cut, "seq"].tolist(), var_pos)
    d["motif"] = [all(s[p] == aa for p, aa in motif.items()) for s in d["seq"]]
    called, binder = d["prob"] >= cut, d["binder"] == 1
    return dict(
        cut=cut, motif=motif, n_designs=len(d),
        n_called=int(called.sum()), n_binders=int(binder.sum()),
        n_correct=int((called & binder).sum()),
        clusters_called=int(d.loc[called, "cluster"].nunique()),
        clusters_binder=int(d.loc[binder, "cluster"].nunique()),
        clusters_hit=int(d.loc[called & binder, "cluster"].nunique()),
        novel=int((called & binder & ~d["motif"]).sum()),
        novel_pool=int((binder & ~d["motif"]).sum()),
        id_called=pairwise_identities(d.loc[called, "seq"].tolist(), var_pos),
        id_binders=pairwise_identities(d.loc[binder, "seq"].tolist(), var_pos),
        id_cohort=pairwise_identities(d["seq"].tolist(), var_pos),
        n_var=len(var_pos))


def sweep(d: pd.DataFrame, var_pos, motif) -> pd.DataFrame:
    """Builds the threshold-versus-diversity table.

    Args:
        d: Design-level frame from load_designs.
        var_pos: Variable positions, for the identity measure.
        motif: The motif fixed across the shipped cut's calls. Binders that do
            NOT carry it are the ones a sequence lookup cannot reach, so they
            are counted separately as the novel discoveries.

    Returns:
        One row per threshold in SWEEP.
    """
    n_bind = int((d["binder"] == 1).sum())
    novel_pool = int(((d["binder"] == 1) & ~d["motif"]).sum())
    rows = []
    for cut in SWEEP:
        c = d["prob"] >= cut
        if not c.any():
            continue
        tp = int((c & (d["binder"] == 1)).sum())
        rows.append(dict(
            cut=cut, called=int(c.sum()), precision=tp / int(c.sum()),
            recall=tp / n_bind, clusters=int(d.loc[c, "cluster"].nunique()),
            binder_clusters=int(d.loc[c & (d["binder"] == 1), "cluster"].nunique()),
            mean_identity=mean_identity(d.loc[c, "seq"].tolist(), var_pos),
            novel=int((c & (d["binder"] == 1) & ~d["motif"]).sum()),
            novel_pool=novel_pool))
    return pd.DataFrame(rows)


def main() -> None:
    """Writes the diversity sweep and prints the summary at the shipped cut."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ba_table", default="ba_500ns_feat_table_280_persist.csv")
    p.add_argument("--oof", default="analysis/ML/task_perf/ba_task_perf_oof.csv.gz")
    p.add_argument("--cut", type=float, default=PRODUCTION_THRESHOLD["pooled"])
    # The motif anchors what "novel" means, so it is read at a FIXED reference
    # cut rather than at whatever the shipped cut happens to be. Read at a low
    # cut the called set is diverse, few positions are fixed, the motif shrinks
    # and almost every binder counts as novel, which would make the novelty
    # column rise purely because the threshold fell.
    p.add_argument("--motif_cut", type=float, default=0.75,
                   help="Reference cut whose calls define the known family.")
    p.add_argument("--out", default="analysis/ML/ba_binder_diversity.csv")
    a = p.parse_args()

    d = load_designs(a.ba_table, a.oof)
    var_pos = variable_positions(d["seq"].tolist())
    # The motif describes the family the model finds at the reference cut. It
    # is a description of those calls, not an independent rule, so its
    # in-sample specificity must not be read as a validated classifier.
    motif = shared_motif(d.loc[d["prob"] >= a.motif_cut, "seq"].tolist(), var_pos)
    d["motif"] = [all(s[p] == aa for p, aa in motif.items()) for s in d["seq"]]

    tbl = sweep(d, var_pos, motif)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tbl.to_csv(a.out, index=False)

    n_bind = int((d["binder"] == 1).sum())
    print(f"{len(d)} designs | {n_bind} binders in "
          f"{d.loc[d['binder'] == 1, 'cluster'].nunique()} clusters at "
          f"{CLUSTER_IDENTITY} identity | {len(var_pos)} variable positions")
    print(f"motif fixed across the calls at the {a.motif_cut} reference cut: "
          + (", ".join(f"{p + 1}{aa}" for p, aa in sorted(motif.items()))
             or "none"))
    print(f"\n{tbl.to_string(index=False)}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
