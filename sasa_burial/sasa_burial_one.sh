#!/bin/bash
# sasa_burial_one.sh - Buried SASA for one protein-ligand trajectory.
#
# Usage: bash sasa_burial_one.sh <structure> <trajectory> <out_prefix> [gmx] [index.ndx]
#
# Writes three .xvg files that build_sasa_features.py turns into features:
#   <prefix>_cplx.xvg   surface = the protein-ligand complex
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
# force field, measured, so dropping them would make the polar/apolar split
# meaningless. Polar hydrogens are instead assigned to their parent by a
# 0.125 nm distance test, and apolar area is taken as total minus polar.
#
# When an index file is given the surfaces are taken from its groups rather
# than from "all". The bile-acid production trajectories hold the whole
# solvated system, so "all" there would wrap the surface around the water box
# and every burial number would be meaningless. Selections go through
# group "Protein" rather than the bare protein macro, which fails to parse on
# this GROMACS 2025.3 build.
set -uo pipefail

STRUCT="${1:?structure (.gro/.pdb/.tpr)}"
TRAJ="${2:?trajectory (.xtc)}"
PREFIX="${3:?output prefix}"
GMX="${4:-gmx}"
NDX="${5:-}"

# Leonard et al. 2024 consensus pocket positions, the same 27 used by
# compute_Rg_sasa.sh so the two analyses refer to one definition of "pocket".
POCKET="59 60 61 62 79 81 83 87 88 89 91 92 94 108 109 110 115 117 120 122 141 158 159 160 163 164 167"

if [[ -n "$NDX" ]]; then
    NDX_ARGS=(-n "$NDX")
    CPLX_SURF='group "Protein_LIG"'
    LIG='group "LIG"'
    PROT='group "Protein"'
else
    NDX_ARGS=()
    CPLX_SURF='all'
    LIG='resname LIG'
    PROT='not resname LIG'
fi
POLAR="$LIG"' and (name "O*" or name "N*" or name "S*" or (name "H*" and within 0.125 of ('"$LIG"' and (name "O*" or name "N*"))))'
POCKET_SEL="$PROT and resid $POCKET"

run() {  # run <surface> <out> [outputs...]
    local surface="$1" out="$2"; shift 2
    "$GMX" sasa -s "$STRUCT" -f "$TRAJ" "${NDX_ARGS[@]}" -surface "$surface" \
        ${1:+-output "$@"} -o "$out" >> "${PREFIX}_sasa.log" 2>&1
}

run "$CPLX_SURF" "${PREFIX}_cplx.xvg" "$LIG" "$POLAR" "$PROT" "$POCKET_SEL"
run "$LIG"       "${PREFIX}_lig.xvg"  "$POLAR"
run "$PROT"      "${PREFIX}_prot.xvg" "$POCKET_SEL"

for f in cplx lig prot; do
    if [[ ! -s "${PREFIX}_${f}.xvg" ]]; then
        echo "ERROR: ${PREFIX}_${f}.xvg not written; see ${PREFIX}_sasa.log" >&2
        exit 1
    fi
done
echo "OK ${PREFIX}"
