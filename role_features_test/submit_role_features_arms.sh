#!/bin/bash
#SBATCH --job-name=role_feats_arms
#SBATCH --output=output_%j.out
#SBATCH --error=error_%j.err
#SBATCH --account=ucb351_asc4
#SBATCH --partition=acpu
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --constraint=ib
#SBATCH --qos=cpu-normal
#SBATCH --mail-user=ivana.tang@colorado.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# Computes role-based gate-latch features straight from a trajectory, for arms
# that have no explorer cache and cannot get one: the 95-sequence LCA cohort's
# solvated trajectories were purged from scratch after 90 days, and the
# PetaLibrary archive kept only PL_only_40_500ns.xtc (protein and ligand, no
# solvent), so build_explorer_cache.py has nothing to read.
#
# That is enough for the three columns the model actually uses. rb_d_site_nuc,
# rb_d_site_tail and rb_d_latch are a distance to the gate-latch midpoint and a
# direct ligand-to-latch H-bond, none of which involves a water. The
# water-mediated columns cannot be scored and role_features.py writes them NaN
# rather than zero, so they cannot be mistaken for a measured absence.
#
# --stride 10 turns the raw 37.5 ps trajectory into 1227 frames over 40-500 ns,
# which is exactly the sampling the explorer caches already carry, so the values
# are comparable with the 280-arm cohort's.
#
# Usage (from /projects/ivta1597/biosensors):
#   sbatch role_features_test/submit_role_features_arms.sh ARMS_TSV OUT_DIR [STRIDE]
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$REPO/role_features.py" ] || { echo "no role_features.py under $REPO" >&2; exit 1; }

ARMS="${1:?usage: sbatch submit_role_features_arms.sh ARMS_TSV OUT_DIR [STRIDE]}"
OUT="${2:?usage: sbatch submit_role_features_arms.sh ARMS_TSV OUT_DIR [STRIDE]}"
STRIDE="${3:-10}"
NPROC="${SLURM_CPUS_PER_TASK:-4}"

ENV_DIR=/projects/ivta1597/software/anaconda/envs/biosensors
export LD_LIBRARY_PATH="$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
# The forest and MDAnalysis are single-threaded here; one BLAS thread per worker
# keeps 24 processes from each spawning their own pool and oversubscribing.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$REPO"
mkdir -p "$OUT"
echo "arms: $(grep -cve '^\s*$' "$ARMS")  stride: $STRIDE  nproc: $NPROC"
"$ENV_DIR/bin/python" role_features.py \
    --arms "$ARMS" --map role_map.json --out "$OUT" \
    --stride "$STRIDE" --nproc "$NPROC"
echo "ALLDONE $(date)"
