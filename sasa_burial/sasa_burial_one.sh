#!/bin/bash
# sasa_burial_one.sh - Buried SASA for one protein-ligand trajectory.
#
# Usage: bash sasa_burial_one.sh <structure> <trajectory> <out_prefix> [gmx]
#
# Writes three .xvg files that build_sasa_features.py turns into features:
#   <prefix>_cplx.xvg   surface = the whole complex
#                       cols: total, LIG, LIG polar, protein, pocket
#   <prefix>_lig.xvg    surface = the ligand ALONE (protein deleted)
#                       cols: total, LIG polar
#   <prefix>_prot.xvg   surface = the protein ALONE (ligand deleted)
#                       cols: total, pocket
#
# Buried area is the difference between the alone and complex runs, which is
# why the alone runs are needed at all: a single pass over the complex gives
# what is still exposed, not what binding took away. Both are computed on the
# SAME frames of the SAME trajectory, so the comparison is a rigid-body
# reference that isolates burial from any conformational change.
#
# Hydrogens carry about three quarters of this ligand's surface in an all-atom
# force field, so dropping them would make the polar/apolar split meaningless.
# Polar hydrogens are instead assigned to their parent by a 0.125 nm distance
# test, and apolar area is taken as total minus polar.
set -uo pipefail

STRUCT="${1:?structure (.pdb/.tpr)}"
TRAJ="${2:?trajectory (.xtc)}"
PREFIX="${3:?output prefix}"
GMX="${4:-gmx}"

# Leonard et al. 2024 consensus pocket positions, the same 27 used by
# compute_Rg_sasa.sh so the two analyses refer to one definition of "pocket".
POCKET="59 60 61 62 79 81 83 87 88 89 91 92 94 108 109 110 115 117 120 122 141 158 159 160 163 164 167"

LIG='resname LIG'
POLAR='resname LIG and (name "O*" or name "N*" or name "S*" or (name "H*" and within 0.125 of (resname LIG and (name "O*" or name "N*"))))'
PROT='not resname LIG'
POCKET_SEL="not resname LIG and resid $POCKET"

run() {  # run <surface> <out> [outputs...]
    local surface="$1" out="$2"; shift 2
    local args=()
    for o in "$@"; do args+=("$o"); done
    "$GMX" sasa -s "$STRUCT" -f "$TRAJ" -surface "$surface" \
        ${args:+-output "${args[@]}"} -o "$out" >> "${PREFIX}_sasa.log" 2>&1
}

run "all"   "${PREFIX}_cplx.xvg" "$LIG" "$POLAR" "$PROT" "$POCKET_SEL"
run "$LIG"  "${PREFIX}_lig.xvg"  "$POLAR"
run "$PROT" "${PREFIX}_prot.xvg" "$POCKET_SEL"

for f in cplx lig prot; do
    if [[ ! -s "${PREFIX}_${f}.xvg" ]]; then
        echo "ERROR: ${PREFIX}_${f}.xvg not written; see ${PREFIX}_sasa.log" >&2
        exit 1
    fi
done
echo "OK ${PREFIX}"
