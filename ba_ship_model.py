#!/usr/bin/env python3
"""Fits, freezes and applies the single shipped PYR1 bile-acid classifier.

One artifact ships. It holds two fitted pipelines over the same 277 training
arms, and scores each arm with whichever one its features support:

    full (106 columns)
        The production bile-acid model. Needs core_tail_delta, role_bridge and
        salt_bridge, each of which is defined against a bile acid's own
        chemistry: a single ring system with a detectable side chain, the
        LCAM/LCA3S scaffold, and exactly one carboxylate. Verified computable
        for LCAM, LCA3S and CDCA.

    transferable (62 columns)
        The same pipeline with the five ligand-dependent families dropped
        (ml_utils.LIGAND_DEPENDENT_FAMILIES). Everything left is measured on
        the protein or on generic contact counting, so it is computable for any
        ligand with no new extraction code. This is what scores PZQ, TETRAC and
        anything else outside the bile acid series.

Carrying both is what lets one file cover every ligand without paying for it on
the bile acids. Restricting the shipped model to the transferable schema alone
would cost pooled out-of-fold AUC 0.8984 to 0.8875 (19 of 20 seeds, p < 0.0001),
and that loss would apply to LCA and LCA-3-S, where the full schema is both
computable and validated.

WHAT THE TRANSFERABLE SCHEMA IS AND IS NOT. It is not a validated predictor for
chemically distant ligands. The only transfer evidence that exists is between
LCA and LCA-3-S, which differ by one sulfate at Tanimoto 0.719, and it gives
0.757 mean cross-ligand AUC. PZQ sits at Tanimoto 0.086 and TETRAC at 0.116, so
0.757 is an upper bound on what to expect there, not a prediction. The schema
guarantees that a number can be computed, not that the number means anything.
Scoring PZQ or TETRAC is a hypothesis to test, and predict labels those rows
exploratory so the distinction survives into whatever reads the output.

Usage:
    python ba_ship_model.py fit --out models/ba_pyr1_classifier.joblib
    python ba_ship_model.py predict --model models/ba_pyr1_classifier.joblib \
        --ba_table holdout_feat_table.csv --out holdout_scores.csv
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn

from ba_exclusions import read_ba_table
from ba_retrain_eval import prepare_mode
from ml_utils import (DEFAULT_THRESHOLD, PRODUCTION_THRESHOLD,
                      LIGAND_DEPENDENT_FAMILIES, make_pipeline)

DEFAULT_TABLE = "ba_500ns_feat_table_280_persist.csv"
MODE = "pooled"
# Ligands whose full-schema features are verified computable and whose labels
# the model was trained on. CDCA is computable (bile acid scaffold, one
# carboxylate, Tanimoto 0.755 to LCAM) but unseen in training, so it routes to
# the full schema and is reported as in-domain-but-untrained rather than
# silently treated like a training ligand.
TRAINED_LIGANDS = ["LCAM", "LCA3S"]
FULL_SCHEMA_LIGANDS = ["LCAM", "LCA3S", "CDCA", "GLCA"]


def git_commit() -> str:
    """Returns the current commit hash, or a marker when it cannot be read.

    Returns:
        str: Short hash, suffixed "-dirty" when the tree has uncommitted
        changes, or "unknown" outside a repository.
    """
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def fit_one(ba_table: str, label_col: str, transferable_only: bool):
    """Fits one schema's pipeline on the whole cohort.

    Args:
        ba_table: Feature table path.
        label_col: Label column to train on.
        transferable_only: Drop the ligand-dependent families.

    Returns:
        dict: Fitted pipeline, its feature columns in order, its family mapping
        and how many columns the selector kept.
    """
    ba, X, y, feature_cols, fgc = prepare_mode(
        ba_table, MODE, label_col, with_role_bridge=True, verbose=False,
        transferable_only=transferable_only)
    pipe = make_pipeline(fgc, feature_cols)
    pipe.fit(X, y)
    kept = getattr(pipe.named_steps["select"], "selected_indices_", None)
    return {
        "pipeline": pipe,
        "feature_cols": list(feature_cols),
        "feature_group_cols": {k: list(v) for k, v in fgc.items()},
        "n_selected": (int(len(kept)) if kept is not None else None),
        "selected_features": ([feature_cols[i] for i in kept]
                              if kept is not None else None),
        "n_train_arms": int(len(y)),
        "n_train_binders": int(y.sum()),
    }


def do_fit(args):
    """Fits both schemas and writes the single shipped bundle.

    Args:
        args: Parsed arguments carrying ba_table, label_col, thresholds and out.

    Raises:
        SystemExit: If either schema has no frozen threshold, so a model never
            leaves here with an unexamined operating point.
    """
    schemas = {}
    for name, tr_only in (("full", False), ("transferable", True)):
        schemas[name] = fit_one(args.ba_table, args.label_col, tr_only)
        key = MODE if name == "full" else f"{MODE}_transferable"
        override = getattr(args, f"threshold_{name}")
        if override is not None:
            thr = float(override)
        elif key in PRODUCTION_THRESHOLD:
            thr = PRODUCTION_THRESHOLD[key]
        else:
            raise SystemExit(
                f"\nno frozen threshold for schema '{name}' (looked for "
                f"PRODUCTION_THRESHOLD['{key}']). Run ba_threshold_selection.py "
                f"for it, or pass --threshold_{name}. 0.50 is sklearn's default, "
                f"not a choice, and this model is not calibrated at it.")
        schemas[name]["threshold"] = thr

    bundle = {
        "schemas": schemas,
        "mode": MODE,
        "ligand_dependent_families": sorted(LIGAND_DEPENDENT_FAMILIES),
        "trained_ligands": TRAINED_LIGANDS,
        "full_schema_ligands": FULL_SCHEMA_LIGANDS,
        "label_col": args.label_col,
        "ba_table": os.path.basename(args.ba_table),
        "fit_date": str(date.today()),
        "git_commit": git_commit(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": sys.version.split()[0],
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump(bundle, args.out)

    meta = {k: v for k, v in bundle.items() if k != "schemas"}
    meta["schemas"] = {n: {k: v for k, v in s.items() if k != "pipeline"}
                       for n, s in schemas.items()}
    with open(os.path.splitext(args.out)[0] + "_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"wrote {args.out}")
    for n, s in schemas.items():
        print(f"  {n:13} {len(s['feature_cols']):3d} features "
              f"({s['n_selected']} kept by the selector) | threshold "
              f"{s['threshold']:.2f} | trained on {s['n_train_arms']} arms "
              f"({s['n_train_binders']} binders)")
    print(f"  code {bundle['git_commit']} | sklearn {sklearn.__version__}")


def route(df: pd.DataFrame, bundle: dict) -> pd.Series:
    """Decides which schema scores each row.

    A row takes the full schema only when every column that schema needs is
    present in the table and not null for that row. Routing on the data rather
    than on the ligand name means a bile acid whose extraction partly failed
    falls back instead of being scored against missing features, and a ligand
    nobody has classified yet is handled without editing a list.

    Args:
        df: Feature table.
        bundle: Loaded model bundle.

    Returns:
        pandas.Series: "full" or "transferable" per row, indexed like df.
    """
    cols = [c for c in bundle["schemas"]["full"]["feature_cols"] if c != "is_lca3s"]
    have = [c for c in cols if c in df.columns]
    if len(have) < len(cols):
        return pd.Series("transferable", index=df.index)
    ok = df[have].notna().all(axis=1)
    return pd.Series(np.where(ok, "full", "transferable"), index=df.index)


def do_predict(args):
    """Scores a feature table, routing each arm to the schema it supports.

    Args:
        args: Parsed arguments carrying model, ba_table, out and column names.

    Raises:
        SystemExit: If even the transferable schema's columns are absent, since
            nothing can then be scored.
    """
    bundle = joblib.load(args.model)
    df = read_ba_table(args.ba_table).reset_index(drop=True)
    lig = (df[args.ligand_col].astype(str) if args.ligand_col in df.columns
           else pd.Series("UNKNOWN", index=df.index))

    # is_lca3s is added by prepare_mode rather than stored in the table. For a
    # third ligand 0 is the right value, since the column marks 3-sulfation and
    # CDCA is not sulfated; what no column encodes is CDCA's extra 7-OH.
    full_cols = bundle["schemas"]["full"]["feature_cols"]
    if "is_lca3s" in full_cols and "is_lca3s" not in df.columns:
        df["is_lca3s"] = (lig == "LCA3S").astype(int)

    which = route(df, bundle)
    prob = pd.Series(np.nan, index=df.index, dtype=float)
    thr = pd.Series(np.nan, index=df.index, dtype=float)
    for name, sub in which.groupby(which):
        sch = bundle["schemas"][name]
        missing = [c for c in sch["feature_cols"] if c not in df.columns]
        if missing:
            raise SystemExit(
                f"\n{len(missing)} column(s) the '{name}' schema needs are absent "
                f"from {args.ba_table}, e.g. {missing[:5]}.\nScoring against a "
                f"different schema than the model was fitted on would give numbers "
                f"that look valid and are not.")
        idx = sub.index
        block = df.loc[idx, sch["feature_cols"]]
        # sklearn's forest accepts NaN and routes it down a learned missing-value
        # branch, but these trees were fitted on a table with no missing values,
        # so that branch is arbitrary rather than learned. A row that reaches its
        # own schema still holding a NaN means extraction partly failed, and the
        # honest answer is to refuse it rather than return a number the forest
        # improvised.
        bad = block.isna().any(axis=1)
        if bad.any():
            cols = block.columns[block.isna().any(axis=0)].tolist()
            raise SystemExit(
                f"\n{int(bad.sum())} arm(s) routed to the '{name}' schema still have "
                f"missing values in it, e.g. arms {list(idx[bad][:3])} in column(s) "
                f"{cols[:5]}.\nThe forest would accept the NaN and score them anyway, "
                f"down a branch it never learned. Re-extract those arms, or drop them.")
        X = block.to_numpy(dtype=float)
        prob.loc[idx] = sch["pipeline"].predict_proba(X)[:, 1]
        thr.loc[idx] = sch["threshold"]

    trained = set(bundle["trained_ligands"])
    status = np.where(lig.isin(trained), "trained",
                      np.where(which == "full", "in_domain_untrained", "exploratory"))
    out = pd.DataFrame({
        "arm": df[args.arm_col] if args.arm_col in df.columns else np.arange(len(df)),
        "ligand": lig,
        "schema": which.to_numpy(),
        "status": status,
        "prob_binder": prob.round(4),
        "threshold": thr,
        "predicted_binder": (prob >= thr).astype(int),
    })
    if bundle["label_col"] in df.columns:
        out["true_label"] = df[bundle["label_col"]].to_numpy()
    out.to_csv(args.out, index=False)

    print(f"scored {len(out)} arms with {os.path.basename(args.model)} "
          f"(fitted {bundle['fit_date']} at {bundle['git_commit']})")
    for (sch, st), g in out.groupby(["schema", "status"]):
        print(f"  {sch:13} {st:20} {len(g):4d} arms, "
              f"{int(g.predicted_binder.sum())} called binder "
              f"(threshold {g.threshold.iloc[0]:.2f}), "
              f"ligand(s) {sorted(g.ligand.unique())}")
    if (out.status == "exploratory").any():
        n = int((out.status == "exploratory").sum())
        print(f"\n  NOTE: {n} arm(s) scored exploratory. Their ligand is outside the "
              f"bile acid series,\n  so only the transferable schema applies and no "
              f"transfer at that chemical distance has\n  been validated. Treat those "
              f"probabilities as a hypothesis, not a prediction.")
    print(f"wrote {args.out}")

    if "true_label" in out.columns:
        from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                                     recall_score)
        yt = out.true_label.to_numpy(dtype=int)
        if len(set(yt)) > 1:
            yp = out.predicted_binder.to_numpy()
            print(f"  against the labels in the table: "
                  f"AUC {roc_auc_score(yt, out.prob_binder):.4f} | "
                  f"precision {precision_score(yt, yp, zero_division=0):.4f} | "
                  f"recall {recall_score(yt, yp, zero_division=0):.4f} | "
                  f"F1 {f1_score(yt, yp, zero_division=0):.4f}")
        else:
            print("  the table's label column holds one class, so no score is defined.")


def main():
    """Dispatches the fit and predict subcommands."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="train both schemas and save the shipped bundle")
    f.add_argument("--ba_table", default=DEFAULT_TABLE)
    f.add_argument("--label_col", default="Label_corr")
    f.add_argument("--threshold_full", default=None)
    f.add_argument("--threshold_transferable", default=None)
    f.add_argument("--out", default="models/ba_pyr1_classifier.joblib")
    f.set_defaults(func=do_fit)

    q = sub.add_parser("predict", help="score a feature table with the bundle")
    q.add_argument("--model", required=True)
    q.add_argument("--ba_table", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--arm_col", default="arm")
    q.add_argument("--ligand_col", default="Ligand")
    q.set_defaults(func=do_predict)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
