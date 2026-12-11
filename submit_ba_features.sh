#!/bin/bash
# submit_ba_features.sh -- runs the feature-extraction submit drivers on the
# bile acid (LCA / LCA-3-S) 228-arm set.
#
# Regenerates the eight feature families that build_ba_feat_table.py joins,
# using the SAME feature definitions as the 95-sequence LCA cohort: no new
# columns, so the resulting table is schema-compatible with
# qfix_500ns_feat_table.csv and the existing model can be applied to it.
#
# The per-arm drivers are pointed at the BA tree through FEAT_CONFIG
# (config_ba.yaml), which the workers turn into --config on the python call.
# Trajectories are read from BA scratch, not the PetaLibrary archive: these
# runs have not been archived yet.
#
# Usage (on Alpine, from /projects/ivta1597/biosensors):
#   bash submit_ba_features.sh all      [seq_list]   # every family below
#   bash submit_ba_features.sh dw       [seq_list]   # R-score D/W, whole
#   bash submit_ba_features.sh dwcore   [seq_list]   # R-score D/W, core
#   bash submit_ba_features.sh dwtail   [seq_list]   # R-score D/W, tail
#   bash submit_ba_features.sh contact  [seq_list]   # contact types
#   bash submit_ba_features.sh salt     [seq_list]   # salt bridges
#   bash submit_ba_features.sh bridge   [seq_list]   # gate-latch water bridge
#   bash submit_ba_features.sh hydration [seq_list]  # pocket hydration
#
# Default seq_list is seq_ids_ba.txt (all 228). Pass a subset to pilot first;
# the two post-processed pilots are seq_ids_ba_pilot.txt.
#
# The rmsf and gate-latch-RMSD families are NOT here: they read the
# post-processing .xvg outputs rather than trajectories, run as a single
# batch job over the whole seq_list, and already take --config directly.
# Run them with:
#   python extract_rmsf_feats.py seq_ids_ba.txt --config config_ba.yaml --suffix _qfix
#   python rmsd_to_ref/extract_gate_latch_rmsd_feats.py seq_ids_ba.txt \
#       --config config_ba.yaml --suffix _qfix

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Overridable so a later arm set can be featurized without editing this file:
#   CONFIG=.../config_ba280.yaml COHORT=ba280 bash submit_ba_features.sh ...
CONFIG="${CONFIG:-${SCRIPT_DIR}/config_ba.yaml}"

STAGE="${1:-}"
SEQ_LIST="${2:-${SCRIPT_DIR}/seq_ids_ba.txt}"

if [[ ! -f "$SEQ_LIST" ]]; then
    echo "ERROR: seq list not found: $SEQ_LIST" >&2
    exit 1
fi

# FEAT_CONFIG is what the workers read; SBATCH_EXPORT=NONE is required so the
# jobs get the compute-node MODULEPATH (a login-node environment's MODULEPATH
# lacks the compute module trees, which makes the workers' "module load
# anaconda" fail), and FEAT_CONFIG has to be named explicitly to survive it.
export FEAT_CONFIG="$CONFIG"
export SBATCH_EXPORT="NONE,FEAT_CONFIG=${CONFIG}"

# Cohort label for the contact family only. The other six families already
# separate cohorts through their aggregators' own --cohort/--out_dir flags,
# but the contact output filename carried no cohort token, so a second arm set
# run against the same paths.base overwrote the first in place. Empty keeps
# the original unlabelled paths, so the 228-arm cohort is unaffected.
export COHORT="${COHORT:-}"

# The BA runs reuse the qfix MD scripts, so their run directory carries the
# _qfix suffix; the drivers append it to both the run dir and the output names.
SUF="_qfix"

run_stage() {
    case "$1" in
        dw)        bash "${SCRIPT_DIR}/water_analysis/submit_water_analysis.sh"          "$SEQ_LIST" 40 500 whole "$SUF" ;;
        dwcore)    bash "${SCRIPT_DIR}/water_analysis/submit_water_analysis.sh"          "$SEQ_LIST" 40 500 core  "$SUF" ;;
        dwtail)    bash "${SCRIPT_DIR}/water_analysis/submit_water_analysis.sh"          "$SEQ_LIST" 40 500 tail  "$SUF" ;;
        contact)   bash "${SCRIPT_DIR}/LIG_contacts/submit_contact_analysis.sh"          "$SEQ_LIST" 40 500 whole "$SUF" ;;
        # salt_bridge_analysis.py already takes a config path positionally, so
        # it gets config_ba.yaml directly rather than through FEAT_CONFIG.
        salt)      bash "${SCRIPT_DIR}/salt_bridge/submit_salt_bridge.sh"                "$SEQ_LIST" 40 500 "$CONFIG" ;;
        # 40-500 ns, core: aligned with every other family's window. The
        # driver's own default start is 0 ns (for first_appearance_ns, which
        # is not a model feature), so the start must be passed explicitly.
        bridge)    bash "${SCRIPT_DIR}/water_analysis/submit_gate_latch_water_bridge.sh" "$SEQ_LIST" 40 500 core "$SUF" ;;
        hydration) bash "${SCRIPT_DIR}/water_spatial/submit_hydration_analysis.sh"       "$SEQ_LIST" pocket_residues 40 500 3,4,5,6,8 10 "$SUF" ;;
        *) echo "Unknown stage: $1" >&2; return 1 ;;
    esac
}

case "$STAGE" in
    all)
        for s in dw dwcore dwtail contact salt bridge hydration; do
            echo ""
            echo "######## stage: $s ########"
            run_stage "$s"
        done
        ;;
    dw|dwcore|dwtail|contact|salt|bridge|hydration)
        run_stage "$STAGE"
        ;;
    *)
        echo "Usage: bash submit_ba_features.sh {all|dw|dwcore|dwtail|contact|salt|bridge|hydration} [seq_list]" >&2
        exit 1
        ;;
esac
