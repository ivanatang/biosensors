#!/usr/bin/env python3
"""Chooses and honestly scores a decision threshold before a prospective holdout.

Every threshold metric the project reports is computed at 0.50, which is the
sklearn default rather than a choice. A balanced random forest on a cohort with
a 31 percent base rate has no reason to be best there, and a sweep over the
stored out-of-fold probabilities says it is not: pooled F1 peaks near 0.34.

Reading that sweep as the shipped operating point would be optimistic, because
the threshold would have been picked on the same predictions used to score it.
This script instead selects the threshold nested inside cross-validation: for
each outer fold, an inner cross-validation over the training arms alone picks
the threshold, and that threshold is then applied once to the held-out fold.
No test arm influences its own threshold, so the resulting score is what a
collaborator should expect on a true holdout.

Two numbers matter in the output. The nested score says what moving off 0.50
is actually worth. The spread of selected thresholds says whether a single
fixed number can be written into the shipped model, which is what a prospective
test needs: a threshold chosen after seeing holdout labels is not a prediction.

Usage:
    python ba_threshold_selection.py --n_seeds 5
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, make_pipeline
from seq_utils import sequence_similarity_groups

TABLE = "ba_500ns_feat_table_280_persist.csv"
OUTDIR = "analysis/ML/threshold"
GRID = np.round(np.arange(0.15, 0.81, 0.01), 2)
# The inner loop gets fewer splits than the outer one: the training portion of
# an outer fold is already short of binders, and 7 inner folds on it produced
# single-binder folds whose F1 is 0 or 1 by arithmetic rather than by skill.
INNER_SPLITS = 4


def pick_threshold(y, prob, objective: str, target: float = 0.95) -> float:
    """Returns the grid threshold maximizing an objective on given predictions.

    Args:
        y: Binary labels.
        prob: Predicted probability of the positive class.
        objective: "f1", "balanced_accuracy", or "precision_target".
        target: Precision floor for the "precision_target" objective. Ignored
            by the other two.

    Returns:
        float: Best threshold. Ties resolve to the lowest, which favors recall,
        the side that matters when a missed binder costs an assay that is never
        run while a false positive costs one that is.
    """
    if objective == "precision_target":
        # A precision floor is a constraint, not a quantity to maximize: pushing
        # precision as high as it will go ends at a threshold that calls two or
        # three arms, where precision is estimated on almost nothing. So take
        # the LOWEST threshold clearing the floor, which keeps the most recall
        # the constraint allows. When no threshold clears it on this inner fold,
        # fall back to the most precise one rather than silently returning the
        # grid minimum, which would invert the objective.
        prec = np.array([precision_score(y, (prob >= t).astype(int),
                                         zero_division=0) for t in GRID])
        ok = np.flatnonzero(prec >= target)
        return float(GRID[ok[0]] if ok.size else GRID[int(np.argmax(prec))])
    fn = (f1_score if objective == "f1" else balanced_accuracy_score)
    kw = dict(zero_division=0) if objective == "f1" else {}
    scores = [fn(y, (prob >= t).astype(int), **kw) for t in GRID]
    return float(GRID[int(np.argmax(scores))])


def run(mode: str, n_seeds: int, objective: str,
        transferable_only: bool = False, target: float = 0.95) -> pd.DataFrame:
    """Scores nested threshold selection against the fixed 0.50 default.

    Args:
        mode: Cohort mode for prepare_mode.
        n_seeds: Number of outer CV shuffle seeds.
        objective: Objective the inner loop optimizes.
        transferable_only: Restrict to the ligand-agnostic 62-column subset.
            The shipped model carries that schema as well as the full one, and
            a schema with 44 fewer columns has no reason to break even at the
            same cut, so it needs its own measured threshold.

    Returns:
        pandas.DataFrame: One row per (seed, outer fold) with the selected
        threshold and the held-out scores at both that threshold and 0.50.
    """
    ba, X, y, fcols, fgc = prepare_mode(TABLE, mode, verbose=False,
                                        transferable_only=transferable_only)
    groups = np.asarray(sequence_similarity_groups(
        ba["Sequence"].astype(str).str.strip().tolist(), identity_threshold=0.875))
    rows = []
    for seed in range(n_seeds):
        outer = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(outer.split(X, y, groups)):
            pipe = make_pipeline(fgc, fcols)
            inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True,
                                         random_state=seed)
            inner_prob = cross_val_predict(pipe, X[tr], y[tr], cv=inner,
                                           groups=groups[tr], method="predict_proba")[:, 1]
            t = pick_threshold(y[tr], inner_prob, objective, target)
            pipe.fit(X[tr], y[tr])
            p_te = pipe.predict_proba(X[te])[:, 1]
            rows.append(dict(
                mode=mode, schema=("transferable" if transferable_only else "full"),
            seed=seed, fold=k, n_test=len(te), n_pos=int(y[te].sum()),
                threshold=t,
                f1_sel=f1_score(y[te], (p_te >= t).astype(int), zero_division=0),
                f1_050=f1_score(y[te], (p_te >= 0.50).astype(int), zero_division=0),
                rec_sel=recall_score(y[te], (p_te >= t).astype(int), zero_division=0),
                rec_050=recall_score(y[te], (p_te >= 0.50).astype(int), zero_division=0),
                prec_sel=precision_score(y[te], (p_te >= t).astype(int), zero_division=0),
                prec_050=precision_score(y[te], (p_te >= 0.50).astype(int), zero_division=0),
                tp_sel=int(((p_te >= t) & (y[te] == 1)).sum()),
                fp_sel=int(((p_te >= t) & (y[te] == 0)).sum()),
                tp_050=int(((p_te >= 0.50) & (y[te] == 1)).sum()),
                fp_050=int(((p_te >= 0.50) & (y[te] == 0)).sum()),
            ))
        print(f"[done] {mode} seed {seed}", flush=True)
    return pd.DataFrame(rows)


def main():
    """Runs nested threshold selection and reports pooled held-out counts."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--modes", nargs="+", default=["pooled", "lcam", "lca3s"])
    p.add_argument("--objective", default="f1",
                   choices=["f1", "balanced_accuracy", "precision_target"])
    p.add_argument("--precision_target", type=float, default=0.95,
                   help="Precision floor for the precision_target objective.")
    p.add_argument("--transferable_only", action="store_true")
    p.add_argument("--out", default=None,
                   help="Output CSV. Defaults to the full-schema filename.")
    args = p.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.concat([run(m, args.n_seeds, args.objective, args.transferable_only,
                       args.precision_target)
                    for m in args.modes], ignore_index=True)
    out = args.out or (f"{OUTDIR}/ba_threshold_nested"
                       + ("_transferable" if args.transferable_only else "") + ".csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}")

    for m in args.modes:
        s = df[df["mode"] == m]
        # Counts are pooled over folds rather than averaged, since a fold with
        # one binder makes a per-fold F1 arithmetic rather than informative.
        for tag in ("sel", "050"):
            tp, fp = s[f"tp_{tag}"].sum(), s[f"fp_{tag}"].sum()
            pos = s.n_pos.sum()
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / pos if pos else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            lab = "nested threshold" if tag == "sel" else "fixed 0.50      "
            print(f"{m:7} {lab}  precision {prec:.4f}  recall {rec:.4f}  F1 {f1:.4f}  "
                  f"(TP {tp}, FP {fp}, of {pos} binders)")
        print(f"{m:7} selected thresholds: median {s.threshold.median():.2f}, "
              f"IQR {s.threshold.quantile(.25):.2f}-{s.threshold.quantile(.75):.2f}, "
              f"range {s.threshold.min():.2f}-{s.threshold.max():.2f}\n")


if __name__ == "__main__":
    main()
