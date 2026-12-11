#!/bin/bash
#SBATCH --job-name=role_feats_280
#SBATCH --output=output_%j.out
#SBATCH --error=error_%j.err
#SBATCH --account=ucb351_asc4
#SBATCH --partition=acpu
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --constraint=ib
#SBATCH --qos=cpu-normal
#SBATCH --mail-user=ivana.tang@colorado.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# Computes role-based gate-latch features for arms that do not have them yet.
#
# Two stages, because role_features.py reads the strided explorer cache rather
# than the production trajectory:
#
#   1. build_explorer_cache.py  prod_md_500ns_pbc.xtc -> {key}.pdb/.xtc/_waters.npy
#   2. role_features.py         that cache -> per-arm tables + role_features_per_arm.csv
#
# --reference points at the 228-arm run's reference_core_ca.npy on purpose. Each
# arm is superposed on one shared reference so arms can be overlaid and compared
# directly; letting this run build its own would put the new arms in a different
# frame from the ones already computed, and the two sets could not be pooled.
#
# Usage (from /projects/ivta1597/biosensors):
#   sbatch role_features_test/submit_role_features.sh ARMS_TSV OUT_DIR
# where ARMS_TSV is "key<TAB>ligand<TAB>run_directory" per arm.
set -euo pipefail

ARMS="${1:?arms TSV required}"
OUT="${2:?output directory required}"
REF=/scratch/alpine/ivta1597/bridge_atom_228/cache/reference_core_ca.npy

# CLAUDE.md's module block (purge; load gcc, openmpi, anaconda; conda activate) is
# NOT used here because it fails in a batch shell as of 2026-12-10: MODULEPATH comes
# through as only /projects/ivta1597/modules plus the slurm and lmod trees, so
# "module load gcc" aborts with "The following module(s) are unknown: gcc" and takes
# the whole job with it under set -e. The modulefiles still exist under
# /curc/sw/modules/{compilers,idep,mpis}, they are simply not on MODULEPATH, so this
# is an environment change rather than a missing install.
#
# Calling the env's interpreter by absolute path needs no module system and is what
# every other job in this analysis has used successfully. LD_LIBRARY_PATH is still
# required: without it the linker picks the image's old libstdc++ and pandas fails
# with "GLIBCXX_3.4.29 not found".
ENV_DIR=/projects/ivta1597/software/anaconda/envs/biosensors
PY="$ENV_DIR/bin/python"
export LD_LIBRARY_PATH="$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PATH="$ENV_DIR/bin:$PATH"

# build_explorer_cache.py does "from bridge_atom_analysis import NAMES, STRIDE,
# START_PS, END_PS" so that the cache window and stride cannot drift from the
# analysis that reads it. The two files live in different directories here, so the
# import only resolves with both on PYTHONPATH. The original 228-arm run worked
# because every script had been copied flat into one scratch directory.
# SLURM copies the batch script into /var/spool/slurmd/job<id>/, so BASH_SOURCE points
# there rather than at the checkout; SLURM_SUBMIT_DIR is the directory sbatch ran from.
# The 200-arm run (job 37481584) resolved its imports anyway because it never cd'd and
# invoked the scripts by relative path from that same directory, but the PYTHONPATH it
# exported was bogus, so fix it rather than leave a trap for the next run.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ ! -f "$REPO/water_analysis/LCA_LCA3S_compare/bridge_atom_analysis.py" ]; then
    echo "$REPO does not look like the repo (bridge_atom_analysis.py not found)." >&2
    exit 1
fi
cd "$REPO"
export PYTHONPATH="$REPO/water_analysis/LCA_LCA3S_compare:$REPO/interactive/LCA_LCA3S_compare:$REPO:${PYTHONPATH:-}"
if [ ! -x "$PY" ]; then
    echo "Interpreter $PY is missing; the conda env has moved or been rebuilt." >&2
    exit 1
fi

if [ ! -f "$REF" ]; then
    echo "Shared reference $REF is gone (90-day scratch purge?)." >&2
    echo "Rebuilding it here would put these arms in a different frame from the" >&2
    echo "existing role features, so stop rather than silently diverge." >&2
    exit 1
fi

# Take the worker count from the allocation rather than hardcoding it, so an
# override like --cpus-per-task=8 for a pilot does not oversubscribe the node.
NPROC="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$OUT/cache" "$OUT/out"
echo "=== stage 1: explorer cache for $(wc -l < "$ARMS") arms, nproc $NPROC ==="
time "$PY" interactive/LCA_LCA3S_compare/build_explorer_cache.py \
    --arms "$ARMS" --out "$OUT/cache" --reference "$REF" --nproc "$NPROC"

echo "=== stage 2: role features ==="
time "$PY" role_features_test/role_features.py \
    --cache "$OUT/cache" --map role_features_test/role_map.json \
    --out "$OUT/out" --nproc "$NPROC"

echo "=== done ==="
ls "$OUT/cache"/*.pdb | wc -l | sed 's/^/cached arms: /'
wc -l < "$OUT/out/role_features_per_arm.csv" | sed 's/^/role rows (incl header): /'
