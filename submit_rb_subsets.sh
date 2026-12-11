#!/bin/bash
#SBATCH --job-name=rb_subsets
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
# Runs ba_rb_subsets.py for all three ligand modes: minimal role_bridge subsets
# compared against both the base feature set and the full six, paired across seeds.
#
# Usage (from /projects/ivta1597/biosensors):
#   sbatch submit_rb_subsets.sh BA_TABLE OUT_DIR [N_SEEDS]
set -euo pipefail
TABLE="${1:?feature table required}"
OUT="${2:?output directory required}"
SEEDS="${3:-20}"

# CLAUDE.md's module block fails in a batch shell as of 2026-12-10: MODULEPATH no
# longer carries the compiler, MPI or Python trees, so "module load gcc" aborts the
# job under set -e. Calling the env's interpreter by absolute path needs no module
# system. LD_LIBRARY_PATH stays required, or pandas fails on GLIBCXX_3.4.29.
ENV_DIR=/projects/ivta1597/software/anaconda/envs/biosensors
PY="$ENV_DIR/bin/python"
export LD_LIBRARY_PATH="$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
# SLURM copies the batch script into /var/spool/slurmd/job<id>/ before running it, so
# BASH_SOURCE points there, not at the checkout. SLURM_SUBMIT_DIR is the directory
# sbatch was run from, which is the repo; the BASH_SOURCE fallback only applies when
# the script is run directly from a shell.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ ! -f "$REPO/ba_rb_subsets.py" ]; then
    echo "$REPO does not look like the repo (no ba_rb_subsets.py)." >&2
    echo "Submit this from the checkout, or set SLURM_SUBMIT_DIR." >&2
    exit 1
fi
cd "$REPO"

# The classifier is single-threaded, so joblib over variants is the only
# parallelism. Pin the BLAS thread pools to 1 or each of those workers spawns its
# own pool and 24 cores are oversubscribed several times over.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
NJOBS="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$OUT"
for m in lcam lca3s pooled; do
    echo "=== $m ==="
    "$PY" ba_rb_subsets.py --ba_table "$TABLE" --mode "$m" \
        --label_col Label_corr --identity_threshold 0.875 --n_seeds "$SEEDS" \
        --n_jobs "$NJOBS" --out_prefix "$OUT/rb_subsets_${m}" \
        > "$OUT/rb_subsets_${m}.log" 2>&1
    grep -A 10 "=== auc_oof" "$OUT/rb_subsets_${m}.log" || true
done
echo ALLDONE
