#!/usr/bin/env python3
"""Retrains the classifier on the bile-acid arms and cross-validates it.

Uses the same pipeline as the LCA cohort (MinMaxScaler ->
GroupAwareSelector -> balanced RandomForest) and the same grouped CV, but
fits it on the BA arms instead of applying the LCA-trained model to them.
Answers a different question from ba_apply_lca_model.py: not "does an
LCA-trained model transfer" but "how much signal do these features carry
about this set".

Folds are grouped by protein-sequence similarity, so near-identical designs
never straddle train and test. For the pooled mode that also keeps both arms
of a shared design in the same fold, since they have identical protein
sequences; otherwise one arm would leak its design into the other's fold.

Modes:
    lcam     binder vs nonbinder, LCAM arms only
    lca3s    binder vs nonbinder, LCA3S arms only
    pooled   binder vs nonbinder, all arms, with a ligand indicator feature

Usage:
    python ba_retrain_eval.py --mode lcam
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

from ba_exclusions import read_ba_table
from ml_utils import (make_pipeline, grouped_permutation_test, SCORING, N_SPLITS,
                      RANDOM_STATE, ROLE_BRIDGE_COLS,
                      ROLE_BRIDGE_COLS_ALL, GENERALIZABLE_SWAP,
                      POCKET_FRAME_COLS, POCKET_FRAME_COLS_ANCHORED,
                      POLAR_ANCHOR_COLS, POCKET_RESIDUES)
from model_swap_eval import load_baseline_df
from seq_utils import sequence_similarity_groups


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ba_table", default="ba_500ns_feat_table.csv")
    p.add_argument("--mode", default="lcam", choices=["lcam", "lca3s", "pooled"])
    p.add_argument("--n_permutations", type=int, default=100)
    p.add_argument("--label_col", default="Label_corr",
                   help="Label column to train on. Label_corr is the corrected "
                        "label written by build_ba_feat_table.py "
                        "--arm_csv_update; Label is the original seq-list label.")
    # On by default since 2026-12-11: the role_bridge family is what makes the
    # water-bridge signal ligand-agnostic, which is the point of retraining at
    # all. --no_role_bridge reproduces the old 106-column feature set, which is
    # still what the previously trained LCA model expects.
    p.add_argument("--no_role_bridge", dest="with_role_bridge",
                   action="store_false", default=True,
                   help="Drop the orientation-aware role_bridge family and use "
                        "the original 106-column feature set. By default the "
                        "family is included, which needs a table built with "
                        "build_ba_feat_table.py --role_bridge_csv.")
    p.add_argument("--identity_threshold", type=float, default=0.875,
                   help="Sequence identity above which two arms share a CV fold. "
                        "0.875 is the clustering used for every other grouped "
                        "result in this project. Values near 0.95 put each arm in "
                        "its own group on this library, which silently removes the "
                        "grouping.")
    p.add_argument("--out_prefix", default=None)
    return p.parse_args()


def prepare_mode(ba_table: str, mode: str, label_col: str = "Label_corr",
                 with_role_bridge: bool = True, verbose: bool = True,
                 role_bridge_cols=None, generalizable: bool = False,
                 end_anchor: str = "chemistry"):
    """Builds the feature matrix, labels and feature grouping for one ligand mode.

    Factored out so ba_paired_seed_eval.py evaluates exactly the same matrix this
    script does. Keeping one copy matters because the pooled mode adds a feature
    (is_lca3s) that the single-ligand modes must not have, and a silent divergence
    between the two scripts would make their numbers look comparable when they
    are not.

    Args:
        ba_table: Path to the bile-acid feature table CSV.
        mode: One of "lcam", "lca3s", "pooled".
        label_col: Label column to train on.
        with_role_bridge: Whether to include the orientation-aware role_bridge
            family. Defaults to True: it is part of the retrained model's feature
            set. Pass False only to reproduce the original 106-column schema.
        verbose: Whether to print cohort composition.
        generalizable: Swaps the three bile-acid-specific families for their
            ligand-agnostic replacements as a set: core_tail_delta for
            pharm_end_delta, role_bridge for pocket_frame, salt_bridge for
            polar_anchor. The column count is unchanged, so a model built this
            way is the same size as the one it is compared against. Requires a
            table carrying ba_generalizable_contacts.py's output, and overrides
            with_role_bridge, since role_bridge is one of the families replaced.
        end_anchor: How the ligand's two ends are ordered, with generalizable.
            "chemistry" by anionic content, "protein" by pocket depth. Only the
            latter means the same thing across ligands; see ml_utils.
        role_bridge_cols: Subset of ROLE_BRIDGE_COLS to use as the family, for
            ablation. None (the default) uses all of them. Ignored unless
            with_role_bridge is set. The family is neither correlation-pruned nor
            capped by K_PER_GROUP, so every column passed here survives feature
            selection and an ablation over this argument is not confounded by the
            selector silently dropping columns.

    Returns:
        tuple: (ba, X, y, feature_cols, feature_group_cols) where ba is the filtered
        DataFrame, X the feature matrix, and y the label vector.

    Raises:
        SystemExit: If label_col is absent from the table, since silently falling
            back to another label column would train on the wrong target.
    """
    # The feature grouping (which columns belong to which family) is a
    # property of the feature set, not the cohort, so it is reused as-is.
    _, feature_group_cols = load_baseline_df()
    # load_baseline_df describes the trained model's schema, whose table still
    # carries the legacy water_bridge family. BA tables built after its retirement
    # do not, so the family is dropped here rather than there: the trained model
    # has to stay reproducible against the cohort it was fitted on.
    feature_group_cols = {g: cols for g, cols in feature_group_cols.items()
                          if g != "water_bridge"}
    if with_role_bridge:
        # load_baseline_df returns the groups for the trained model's schema, which
        # predates these columns, so this family is added here rather than there.
        feature_group_cols = dict(feature_group_cols)
        cols = ROLE_BRIDGE_COLS if role_bridge_cols is None else role_bridge_cols
        # Validated against every column the table can hold, not just the three
        # the model uses, so an ablation can still ask for a dropped column.
        unknown = [c for c in cols if c not in ROLE_BRIDGE_COLS_ALL]
        if unknown:
            raise SystemExit(f"\nNot role_bridge columns: {unknown}. "
                             f"Choose from {list(ROLE_BRIDGE_COLS_ALL)}.")
        if not list(cols):
            raise SystemExit("\nrole_bridge_cols is empty, which would make an "
                             "empty feature family. Pass with_role_bridge=False "
                             "instead to get the base feature set.")
        feature_group_cols["role_bridge"] = list(cols)
    if generalizable:
        # Swapped as a set, after role_bridge has been attached, so the
        # replacement removes it rather than leaving both. Keeping one of a pair
        # would give a model that is neither the old one nor the new one.
        for old_name in GENERALIZABLE_SWAP:
            feature_group_cols.pop(old_name, None)
        pre = "o" if end_anchor == "protein" else ""
        feature_group_cols["pharm_end_delta"] = [
            f"{pre}ped_{letter}_{r}" for r in POCKET_RESIDUES
            for letter in ("D", "W")]
        feature_group_cols["pocket_frame"] = list(
            POCKET_FRAME_COLS_ANCHORED if end_anchor == "protein"
            else POCKET_FRAME_COLS)
        feature_group_cols["polar_anchor"] = list(POLAR_ANCHOR_COLS)
    elif end_anchor != "chemistry":
        raise SystemExit("\nend_anchor only applies with generalizable=True")
    feature_cols = [c for cols in feature_group_cols.values() for c in cols]

    # Arms the collaborators reclassified are dropped here rather than in each
    # caller: prepare_mode is the shared entry point for every bile-acid
    # model script, so one filter covers them all. See ba_exclusions.py.
    ba = read_ba_table(ba_table, verbose=verbose)
    if mode == "lcam":
        ba = ba[ba["Ligand"] == "LCAM"]
    elif mode == "lca3s":
        ba = ba[ba["Ligand"] == "LCA3S"]
    ba = ba.reset_index(drop=True)

    feature_group_cols = {g: list(cols) for g, cols in feature_group_cols.items()}
    if mode == "pooled":
        # One indicator so the pooled model can condition on which ligand an
        # arm carries; identical features mean different things for a -1 and
        # a -2 ligand. Its own group, so GroupAwareSelector cannot drop it in
        # favour of a correlated MD feature.
        ba["is_lca3s"] = (ba["Ligand"] == "LCA3S").astype(int)
        feature_cols = feature_cols + ["is_lca3s"]
        feature_group_cols["ligand"] = ["is_lca3s"]

    if label_col not in ba.columns:
        raise SystemExit(
            f"\n{ba_table} has no column {label_col!r}. Rebuild it with "
            "build_ba_feat_table.py --arm_csv_update orig_data/md_arm_set_20261120.csv, "
            "or pass --label_col Label to train on the original labels.")
    X = ba[feature_cols].values
    y = ba[label_col].values
    if verbose:
        if label_col != "Label" and "Label" in ba.columns:
            n_diff = int((ba[label_col] != ba["Label"]).sum())
            print(f"Labels: {label_col} ({n_diff} arm(s) differ from Label)")
        print(f"Mode: {mode}")
        print(f"Arms: {len(y)}  (binders {int(y.sum())} | "
              f"nonbinders {int((y == 0).sum())}, base rate {y.mean():.3f})")
    return ba, X, y, feature_cols, feature_group_cols


def main():
    """Cross-validates a model retrained on the selected BA subset."""
    args = parse_args()
    prefix = args.out_prefix or f"ba_retrain_{args.mode}"

    ba, X, y, feature_cols, feature_group_cols = prepare_mode(
        args.ba_table, args.mode, args.label_col, args.with_role_bridge)

    sequences = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(sequences,
                                        identity_threshold=args.identity_threshold)
    n_groups = len(np.unique(groups))
    print(f"Sequence-similarity groups: {n_groups} "
          f"(identity threshold {args.identity_threshold})")
    # This library is a mutational scan around one scaffold, so most arms differ at
    # only a handful of positions and sit above 0.95 identity to a neighbour. At that
    # threshold every arm becomes its own group, StratifiedGroupKFold degenerates to
    # an ungrouped split, and near-duplicate sequences land on both sides of a fold
    # boundary. That leaks and inflates every score (LCA ROC AUC reads 0.94 grouped
    # at 0.95 versus 0.74 at 0.875), so warn loudly rather than report it silently.
    if n_groups == len(y):
        print("  WARNING: one group per arm, so the grouped CV is not actually "
              "grouped and these scores are leak-inflated. Lower "
              "--identity_threshold (0.875 is this project's clustering).")

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pipe = make_pipeline(feature_group_cols, feature_cols)

    res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=SCORING,
                         return_train_score=False)
    metrics = {k.replace("test_", ""): v for k, v in res.items() if k.startswith("test_")}
    # Group integrity beats stratification in StratifiedGroupKFold, so on a mode with
    # few binders spread over many sequence clusters a fold can come out single-class.
    # ROC AUC is undefined there and sklearn returns NaN, which poisons a plain mean
    # (LCA-3-S lost its AUC entirely this way: 3 of 7 folds held one class). Average
    # over the folds where the metric is defined instead of dropping to fewer splits,
    # so every ligand mode keeps the same N_SPLITS and the modes stay comparable. The
    # fold count is reported with the value, since an average over 4 folds is noisier
    # than one over 7.
    n_used = {k: int(np.isfinite(v).sum()) for k, v in metrics.items()}
    print(f"\n=== {N_SPLITS}-fold grouped stratified CV ===")
    for k, v in metrics.items():
        note = "" if n_used[k] == N_SPLITS else f"   [{n_used[k]}/{N_SPLITS} folds defined]"
        if n_used[k] == 0:
            print(f"  {k:<20} undefined in every fold")
            continue
        print(f"  {k:<20} {np.nanmean(v):.3f} +/- {np.nanstd(v):.3f}{note}")

    score, perm, pval = grouped_permutation_test(
        pipe, X, y, groups, cv, scoring="balanced_accuracy",
        n_permutations=args.n_permutations, random_state=RANDOM_STATE)
    print(f"\nPermutation test ({args.n_permutations} shuffles)")
    print(f"  observed balanced accuracy : {score:.4f}")
    print(f"  null mean / SD / max       : {perm.mean():.4f} / {perm.std():.4f} / {perm.max():.4f}")
    print(f"  p-value                    : {pval:.4f}")

    y_pred = cross_val_predict(pipe, X, y, cv=cv, groups=groups)
    y_prob = cross_val_predict(pipe, X, y, cv=cv, groups=groups,
                               method="predict_proba")[:, 1]
    cm = confusion_matrix(y, y_pred)
    print("\nConfusion matrix (OOF; rows = true, cols = predicted):")
    print(f"                 pred_nonbinder  pred_binder")
    print(f"  true_nonbinder {cm[0, 0]:>14} {cm[0, 1]:>12}")
    print(f"  true_binder    {cm[1, 0]:>14} {cm[1, 1]:>12}")
    print("\n" + classification_report(y, y_pred, target_names=["Nonbinder", "Binder"],
                                       zero_division=0))

    order = np.argsort(-y_prob)
    y_sorted = y[order]
    print(f"Precision@N (OOF, base rate {y.mean():.3f}):")
    for n in [5, 10, 20, 30, 50]:
        if n <= len(y):
            print(f"  N={n:<4} {y_sorted[:n].sum() / n:.3f}  ({int(y_sorted[:n].sum())} true binders)")

    keep = ["name", "ba_id", "Ligand", args.label_col]
    if "Label" not in keep:
        keep.append("Label")   # keep the original alongside, to see which arms moved
    out = ba[keep].copy()
    out["oof_pred"] = y_pred
    out["oof_prob_binder"] = y_prob
    out["correct"] = out["oof_pred"] == out[args.label_col]
    out.sort_values("oof_prob_binder", ascending=False).to_csv(
        f"{prefix}_oof_predictions.csv", index=False)
    perf = {k: [np.nanmean(v) if n_used[k] else np.nan] for k, v in metrics.items()}
    # Only carry a fold-count column for a metric that actually lost folds, so the
    # usual case stays a clean one-row table.
    for k in metrics:
        if n_used[k] != N_SPLITS:
            perf[f"{k}_folds_used"] = [n_used[k]]
    pd.DataFrame(perf).assign(
        permutation_p=pval, n=len(y), n_splits=N_SPLITS,
        identity_threshold=args.identity_threshold).to_csv(
        f"{prefix}_performance.csv", index=False)
    print(f"\nSaved -> {prefix}_oof_predictions.csv")
    print(f"Saved -> {prefix}_performance.csv")


if __name__ == "__main__":
    main()
