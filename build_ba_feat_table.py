#!/usr/bin/env python3
"""Builds a bile-acid (LCA / LCA-3-S) feature table.

Produces the same 106 feature columns as qfix_500ns_feat_table.csv, under the
same names, so the model trained on the 95-sequence LCA cohort can be applied
to these arms without retraining or remapping. Mirrors
build_qfix_feat_table.py's joins; only the sequence set and the source paths
differ.

Deliberately adds no new feature columns by default. The sulfate salt bridge and
the conserved-water-site occupancy proposed for this set would both be
informative here, but either one breaks schema compatibility with the trained
model, so they belong to a retraining step rather than this table.

--role_bridge_csv is that retraining step, made explicit. It appends the six
orientation-aware role_bridge columns and, because they are by construction
absent from the trained model's schema, refuses to run with --schema_ref still
set. The resulting table is for retraining only and cannot be fed to the
existing model.

Arm metadata (true label, ligand, protein sequence, binding mode, and the
co-folding scores) is joined alongside the features but kept out of
FEATURE_COLS: the co-folding scores in particular are the baseline the MD
features are meant to be tested against, so letting them reach the model
would defeat the comparison.

Cohort label and feature tag are CLI arguments rather than constants.
Each handoff is featurized under its own labels so its aggregates sit beside
the previous cohort's instead of overwriting them (the reason
agg_output_guard.py exists), and the builder has to read back whichever pair
the extraction run used. The defaults reproduce the original 228-arm table.

Usage:
    # original 228-arm cohort
    python build_ba_feat_table.py --seq_list seq_ids_ba.txt \
        --config config_ba.yaml --out ba_500ns_feat_table.csv

    # 2026-11-20 handoff, 280 arms
    python build_ba_feat_table.py --seq_list seq_ids_ba280.txt \
        --config config_ba280.yaml --arm_csv orig_data/md_arm_set_20261120.csv \
        --cohort ba280 --ba_tag 500ns_ba280 \
        --out ba_500ns_feat_table_280.csv --schema_ref qfix_500ns_feat_table.csv
"""
import argparse
import os
import re

import pandas as pd
import yaml

from make_ba_seq_ids import design_short_id
from ml_utils import ROLE_BRIDGE_COLS_ALL

POCKET_RESIDUES = [58, 59, 62, 83, 87, 88, 89, 92, 110, 115, 116, 117, 120, 122, 159, 160, 163, 164]
RMSD_REGIONS = ["Gate", "Latch"]
TAG = "40_500ns"
# Defaults reproduce the original 228-arm cohort; --ba_tag / --cohort
# override them for a later handoff.
DEFAULT_BA_TAG = "500ns_ba"   # tag the two batch-family scripts were run with
DEFAULT_COHORT = "ba"         # agg_output_guard cohort label used when aggregating

SEQ_ID_RE = re.compile(r"^(lcam|lca3s)_(.+)_(binder|nb)$")
LIGAND_FOR_PREFIX = {"lcam": "LCAM", "lca3s": "LCA3S"}

# Carried through for the co-folding baseline and the binding-mode sensitivity
# analysis. Not features: see the module docstring.
# Cohort suffix on a seq_id (lcam_1392_binder -> lcam_1392). The suffix records which
# directory an arm was simulated under, so it goes stale when an arm is relabelled and
# must never be used to join anything label-dependent. Joins use the bare arm instead.
ARM_SUFFIX = r"_(binder|nb|low_pkt|fail_gate)$"

META_COLS = [
    "plddt_ligand", "plddt_pocket", "geometry_score", "iptm", "ligand_iptm",
    "binary_confidence_score", "binary_iptm", "binary_ligand_iptm",
    "binary_affinity_probability_binary", "binary_n_interface_unsatisfied",
    "binary_binding_mode", "needs_restrained_min", "pose_rmsd_spread",
    "flipped_fraction", "seed_agreement",
]


def parse_args():
    """Parses CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq_list", default="seq_ids_ba.txt")
    p.add_argument("--config", default="config_ba.yaml")
    p.add_argument("--arm_csv", default="orig_data/md_arm_set.csv")
    p.add_argument("--out", default="ba_500ns_feat_table.csv")
    p.add_argument("--cohort", default=DEFAULT_COHORT,
                   help="Cohort label the salt-bridge, hydration, water-bridge "
                        "and D/W aggregates were written under (the "
                        "aggregators' --cohort). Default reproduces the "
                        "original 228-arm table")
    p.add_argument("--ba_tag", default=DEFAULT_BA_TAG,
                   help="Tag the rmsf and gate-latch-RMSD batch families were "
                        "run with (their --tag, without the leading "
                        "underscore)")
    p.add_argument("--schema_ref", default="qfix_500ns_feat_table.csv",
                   help="LCA table whose feature columns this one must match. "
                        "Set to '' to skip the check.")
    p.add_argument("--arm_csv_update", action="append", default=None,
                   help="Later md_arm_set roster whose labels supersede --arm_csv, "
                        "e.g. orig_data/md_arm_set_20261120.csv. Repeatable, applied "
                        "in order. Writes the Label_corr column that "
                        "ba_retrain_eval.py --label_col Label_corr trains on. Arms "
                        "absent from every update keep their original label.")
    p.add_argument("--role_bridge_csv", default=None,
                   help="role_features.py per-arm output. Appends the six "
                        "orientation-aware role_bridge features, keyed by arm "
                        "(lcam_1392), for RETRAINING ONLY: the result no longer "
                        "matches the trained model's schema, so --schema_ref "
                        "must be set to '' as well.")
    return p.parse_args()


def report(df, cols, n_base, label):
    """Prints a match-rate summary for one merged feature family.

    Args:
        df: Merged feature table.
        cols (list[str]): Columns belonging to this feature family.
        n_base (int): Total row count, for the match-rate denominator.
        label (str): Feature-family name for the printed line.
    """
    matched = df[cols[0]].notna().sum()
    flag = "" if matched == n_base else "   <-- INCOMPLETE"
    print(f"  + {label:<24}: {matched}/{n_base} matched{flag}")


def arm_key(names: pd.Series) -> pd.Series:
    """Strips the cohort suffix from seq_ids to get the bare arm key.

    Args:
        names: seq_ids such as "lcam_1392_binder".

    Returns:
        The arm keys, such as "lcam_1392".
    """
    return names.str.replace(ARM_SUFFIX, "", regex=True)


def label_updates(arm_csv: str) -> pd.DataFrame:
    """Reads one roster's labels, keyed by arm rather than by seq_id.

    Keyed by ligand and design so the join survives a relabelling: an arm that
    moved from binder to nonbinder keeps its original directory suffix, so
    joining on seq_id would silently miss exactly the arms whose label changed.

    Args:
        arm_csv: Path to an md_arm_set roster.

    Returns:
        DataFrame of arm key and that roster's label.
    """
    m = pd.read_csv(arm_csv)
    return pd.DataFrame({
        "_arm": m["ligand"].str.lower() + "_" + m["sequence_id"].map(design_short_id),
        "_lab": m["binds_this_ligand"].astype(int),
    }).dropna(subset=["_arm"]).drop_duplicates("_arm")


def arm_metadata(arm_csv):
    """Loads per-arm metadata keyed by seq_id.

    md_arm_set.csv is keyed by (sequence_id, ligand); this rebuilds the
    seq_id used everywhere else (<prefix>_<id>_<suffix>) so the metadata can
    be joined onto the feature rows.

    Args:
        arm_csv (str): Path to md_arm_set.csv.

    Returns:
        pandas.DataFrame: Metadata indexed by seq_id.
    """
    meta = pd.read_csv(arm_csv)
    prefix = meta["ligand"].str.lower().map({"lcam": "lcam", "lca3s": "lca3s"})
    # BA_PYR1_0004 -> 0004; POS_G0 -> G0; RS_PYR1_0004 -> rs0004. Shared with
    # make_ba_seq_ids.py rather than reimplemented: the two must agree exactly
    # or the metadata joins onto nothing, and the later namespaces collide on
    # the bare number (BA_PYR1_0004 and RS_PYR1_0004 are different designs).
    arm_id = meta["sequence_id"].map(design_short_id)
    suffix = meta["class"].map({"binder": "binder", "nonbinder": "nb"})
    meta["seq_id"] = prefix + "_" + arm_id + "_" + suffix
    meta["Ligand"] = meta["ligand"]
    meta["ba_id"] = arm_id
    meta["Sequence"] = meta["protein_sequence"]
    meta["true_label"] = meta["binds_this_ligand"].astype(int)
    keep = ["seq_id", "ba_id", "Ligand", "Sequence", "true_label"] + \
           [c for c in META_COLS if c in meta.columns]
    return meta[keep]


def main():
    """Builds the BA feature table and writes it to CSV."""
    args = parse_args()

    with open(args.config) as fh:
        base = yaml.safe_load(fh)["paths"]["base"]
    cohort, ba_tag = args.cohort, args.ba_tag

    rows = []
    with open(args.seq_list) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            name = parts[0]
            group_label = parts[1] if len(parts) > 1 else "Unknown"
            rows.append({"name": name, "Group": group_label,
                         "Label": 1 if group_label == "Binder" else 0})
    df = pd.DataFrame(rows)
    n_base = len(df)
    print(f"BA cohort ({args.seq_list}): {n_base} arms")

    dw_cols = []
    for r in POCKET_RESIDUES:
        dw_cols += [f"D_{r}", f"W_{r}"]
    ct_type_cols = ["mean_n_neg_charged", "std_n_neg_charged", "occ_n_neg_charged_gt0"]
    rmsf_cols = ["Y23 RMSF (A)", "R79 RMSF (A)", "I110 RMSF (A)", "G163 RMSF (A)",
                 "Gate (r84-90) mean (A)", "Gate (r84-90) SD (A)"]

    # ── dw_pocket: whole-ligand D/W panel ────────────────────────────────────
    dw = pd.read_csv(f"water_analysis/results_{cohort}/dw_scores_all_sequences_{TAG}.csv")[["seq_id"] + dw_cols]
    df = df.merge(dw, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, dw_cols, n_base, "dw_pocket")

    # ── contact_type ─────────────────────────────────────────────────────────
    # Lives under the BA scratch base, not the repo: contact_type_analysis.py
    # resolves input and output from the same --config base.
    # Unlike the other six families the contact filename carried no cohort
    # label, so a second arm set run against the same paths.base overwrote the
    # first cohort's table in place. agg_contact_feats.py --cohort now appends
    # one; the default empty cohort still reads the original filename.
    ct_cohort = f"_{cohort}" if cohort and cohort != DEFAULT_COHORT else ""
    ct = pd.read_csv(os.path.join(
        base, f"contact_features_all_{TAG}_qfix{ct_cohort}.csv"))[["seq_id"] + ct_type_cols]
    df = df.merge(ct, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, ct_type_cols, n_base, "contact_type")

    # ── rmsf: single-residue + Ca region summary ─────────────────────────────
    rmsf_single = pd.read_csv(f"analysis/rmsf_single_residues_per_seq_{ba_tag}.csv") \
        .rename(columns={"Sequence": "seq_id"})
    rmsf_ca = pd.read_csv(f"analysis/rmsf_ca_per_seq_summary_{ba_tag}.csv") \
        .rename(columns={"Sequence": "seq_id"})
    rmsf = rmsf_single[["seq_id"] + [c for c in rmsf_single.columns if c in rmsf_cols]].merge(
        rmsf_ca[["seq_id"] + [c for c in rmsf_ca.columns if c in rmsf_cols]],
        on="seq_id", how="outer")
    df = df.merge(rmsf, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, rmsf_cols, n_base, "rmsf")

    # ── Gate-latch RMSD-to-reference ─────────────────────────────────────────
    gl_cols = []
    for r in RMSD_REGIONS:
        gl_cols += [f"{r} RMSD mean (A)", f"{r} RMSD SD (A)", f"{r} drift100 (A)", f"{r} slope (A/ns)"]
    gl = pd.read_csv(f"analysis/gate_latch_rmsd_to_ref_summary_{ba_tag}.csv")
    gl = gl.rename(columns={"Sequence": "seq_id"})[["seq_id"] + gl_cols]
    df = df.merge(gl, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, gl_cols, n_base, "gate-latch RMSD-to-ref")

    # ── Salt bridges ─────────────────────────────────────────────────────────
    sb_cols = ["max_saltbridge_occupancy_pct", "n_saltbridges_gt50pct", "mean_top3_occupancy_pct"]
    sb = pd.read_csv(f"salt_bridge/saltbridge_features_{cohort}.csv")[["seq_id"] + sb_cols]
    df = df.merge(sb, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, sb_cols, n_base, "salt bridges")
    df[sb_cols] = df[sb_cols].fillna(0.0)

    # ── Core vs. tail ligand-region D/W delta ────────────────────────────────
    core = pd.read_csv(f"water_analysis/results_{cohort}/dw_scores_all_sequences_{TAG}_core.csv")
    tail = pd.read_csv(f"water_analysis/results_{cohort}/dw_scores_all_sequences_{TAG}_tail.csv")
    dw_names = [f"D_{r}" for r in POCKET_RESIDUES] + [f"W_{r}" for r in POCKET_RESIDUES]
    core_sub = core[["seq_id"] + dw_names].rename(columns={c: f"{c}_core" for c in dw_names})
    tail_sub = tail[["seq_id"] + dw_names].rename(columns={c: f"{c}_tail" for c in dw_names})
    ct_delta = core_sub.merge(tail_sub, on="seq_id", how="inner")
    ct_cols = []
    for r in POCKET_RESIDUES:
        for letter in ("D", "W"):
            col = f"delta_{letter}_{r}"
            ct_delta[col] = ct_delta[f"{letter}_{r}_core"] - ct_delta[f"{letter}_{r}_tail"]
            ct_cols.append(col)
    df = df.merge(ct_delta[["seq_id"] + ct_cols], left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, ct_cols, n_base, "core/tail D/W delta")
    df[ct_cols] = df[ct_cols].fillna(0.0)

    # ── Pocket-residue-referenced hydration ──────────────────────────────────
    hyd_cols = ["hydration_count_pocket_4A_mean", "hydration_count_pocket_4A_std",
                "hydration_count_pocket_4A_min", "hydration_count_pocket_4A_max",
                "hydration_count_pocket_4A_early20_mean", "hydration_count_pocket_4A_late20_mean",
                "hydration_count_pocket_4A_drift20", "hydration_count_pocket_4A_slope",
                "hydration_count_pocket_4A_slope_per_ns"]
    hyd = pd.read_csv(f"water_spatial/water_density_feats_pocket_{cohort}.csv")[["seq_id"] + hyd_cols]
    df = df.merge(hyd, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, hyd_cols, n_base, "pocket hydration (4A)")

    # ── Gate-latch-ligand water bridge ───────────────────────────────────────
    wb_cols = ["gate_bridge_occupancy", "triple_bridge_occupancy",
               "mean_n_triple_bridge_waters", "co_occurrence_occupancy",
               "mean_run_duration_ns"]
    wb = pd.read_csv(f"water_analysis/gate_latch_bridge_all_{cohort}_{TAG}_core_qfix.csv")[["seq_id"] + wb_cols]
    df = df.merge(wb, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    report(df, wb_cols, n_base, "gate-latch water bridge")
    # A NaN duration means the triple bridge never formed, so there were no
    # runs to average: zero is the value, not a gap. Matches the LCA table.
    n_never_formed = int(df["mean_run_duration_ns"].isna().sum())
    if n_never_formed:
        print(f"      ({n_never_formed} arm(s) never formed a triple bridge; "
              f"duration -> 0.0)")
    df[wb_cols] = df[wb_cols].fillna(0.0)

    feature_cols = dw_cols + ct_type_cols + rmsf_cols + gl_cols + sb_cols + ct_cols + hyd_cols + wb_cols

    # ── Arm metadata (NOT features) ──────────────────────────────────────────
    meta = arm_metadata(args.arm_csv)
    df = df.merge(meta, left_on="name", right_on="seq_id", how="left").drop(columns=["seq_id"])
    n_meta = df["Ligand"].notna().sum()
    print(f"  + {'arm metadata':<24}: {n_meta}/{n_base} matched"
          f"{'' if n_meta == n_base else '   <-- INCOMPLETE'}")

    # seq_ids_ba.txt's Binder/False Positive label and md_arm_set.csv's
    # binds_this_ligand are independent sources for the same fact; a mismatch
    # means one of them is stale.
    disagree = df[df["true_label"].notna() & (df["Label"] != df["true_label"])]
    if len(disagree):
        print(f"\nWARNING: {len(disagree)} arm(s) where seq_ids_ba.txt and "
              f"md_arm_set.csv disagree on the label:")
        print(disagree[["name", "Group", "true_label"]].to_string(index=False))

    # ── Corrected labels ─────────────────────────────────────────────────────
    df["Label_corr"] = df["Label"]
    if args.arm_csv_update:
        df["_arm"] = arm_key(df["name"])
        for f in args.arm_csv_update:
            upd = label_updates(f)
            df = df.merge(upd, on="_arm", how="left")
            hit = df["_lab"].notna()
            flip = hit & (df["_lab"] != df["Label_corr"])
            df.loc[hit, "Label_corr"] = df.loc[hit, "_lab"].astype(int)
            print(f"  + {'labels from ' + os.path.basename(f):<24}: {int(hit.sum())}/{n_base} "
                  f"matched, {int(flip.sum())} label(s) changed")
            if flip.any():
                print(df.loc[flip, ["name", "Label", "Label_corr"]].to_string(index=False))
            df = df.drop(columns=["_lab"])
        df = df.drop(columns=["_arm"])
    n_corr = int((df["Label_corr"] != df["Label"]).sum())
    print(f"  Label_corr differs from Label on {n_corr} arm(s); base rate "
          f"{df['Label'].mean():.3f} -> {df['Label_corr'].mean():.3f}")

    # ── Orientation-aware role-based water bridge (opt-in, retrain only) ─────
    if args.role_bridge_csv:
        if args.schema_ref:
            raise SystemExit(
                "\n--role_bridge_csv adds columns the trained model has never seen, so it "
                "cannot be combined with --schema_ref. Pass --schema_ref '' to confirm this "
                "table is for retraining only.")
        src = {c[len("rb_"):]: c for c in ROLE_BRIDGE_COLS_ALL}
        rb = pd.read_csv(args.role_bridge_csv)
        miss = [k for k in src if k not in rb.columns]
        if miss:
            raise SystemExit(f"\n{args.role_bridge_csv} is missing column(s): {miss}")
        rb = rb[["key"] + list(src)].rename(columns=src)
        # The feature table is keyed by seq_id (lcam_1392_binder); the role tables are
        # keyed by arm (lcam_1392). The suffix encodes the cohort, not the arm.
        df["_arm"] = arm_key(df["name"])
        df = df.merge(rb, left_on="_arm", right_on="key", how="left").drop(columns=["key", "_arm"])
        feature_cols = feature_cols + list(ROLE_BRIDGE_COLS_ALL)
        report(df, list(ROLE_BRIDGE_COLS_ALL), n_base, "role-based water bridge (orientation aware)")
        n_gap = int(df[list(ROLE_BRIDGE_COLS_ALL)].isna().any(axis=1).sum())
        if n_gap:
            # Unlike the legacy bridge columns, a gap here means the arm was never scored,
            # not that the bridge never formed, so it must not be filled with zero.
            print(f"      WARNING: {n_gap} arm(s) have no role_bridge values and will be NaN")

    print(f"\nFinal BA table: {df.shape[0]} arms x {df.shape[1]} columns")
    print(f"Feature columns: {len(feature_cols)}")

    n_incomplete = df[feature_cols].isna().any(axis=1).sum()
    if n_incomplete:
        print(f"\nWARNING: {n_incomplete} arm(s) have at least one missing feature.")

    # ── Schema check against the LCA table the model was trained on ──────────
    if args.schema_ref:
        ref = pd.read_csv(args.schema_ref, nrows=1)
        missing = [c for c in feature_cols if c not in ref.columns]
        if missing:
            raise SystemExit(
                f"\nSchema mismatch: {len(missing)} feature column(s) are not in "
                f"{args.schema_ref}, so the trained model cannot be applied:\n"
                f"  {missing}")
        print(f"Schema check: all {len(feature_cols)} feature columns present in "
              f"{args.schema_ref}")

    df.to_csv(args.out, index=False)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
