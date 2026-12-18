#!/bin/bash
#SBATCH --job-name=genfeat
#SBATCH --output=genfeat_%A_%a.out
#SBATCH --error=genfeat_%A_%a.err
#SBATCH --account=ucb351_asc4
#SBATCH --partition=acpu
#SBATCH --time=04:00:00
#SBATCH --constraint=ib
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --qos=cpu-normal
#SBATCH --array=0-39
#SBATCH --mail-user=ivana.tang@colorado.edu
#SBATCH --mail-type=END,FAIL
#
# Extracts pharm_end_delta, pocket_frame and polar_anchor for the 277-arm
# bile-acid cohort, one array task per slice of the arm list.
#
# Reads prod_md_500ns.xtc, the full solvated trajectory, NOT prod_md_40_500ns.xtc.
# The latter is already windowed and would be the obvious choice, but it carries
# no solvent, so every ped_W column came back NaN from it. The extractor now
# refuses a solvent-free trajectory rather than writing those columns silently.
# The 40-500 ns window is applied in the script instead, matching the window the
# families being replaced were computed over.
#
# Usage:
#   sbatch submit_generalizable_contacts.sh ARMS_TSV OUT_DIR

set -euo pipefail

ARMS=${1:?arms tsv}
OUT=${2:?output dir}
CODE=/scratch/alpine/ivta1597/genfeat
NCHUNK=40

# No modules are loaded. CLAUDE.md's SLURM pattern loads gcc, openmpi and
# anaconda, but "module load gcc" fails on these compute nodes ("Unable to
# find: gcc", and module spider agrees), which under set -e killed all 40 tasks
# of the first submission before any work started. None of the three is needed
# here: the env's interpreter is called by absolute path, so there is no conda
# hook to source, and LD_LIBRARY_PATH is pointed at the env's own lib directory
# so pandas and scipy find its libstdc++ instead of the image's older one.
export LD_LIBRARY_PATH="/projects/ivta1597/software/anaconda/envs/biosensors/lib:$LD_LIBRARY_PATH"
PY=/projects/ivta1597/software/anaconda/envs/biosensors/bin/python
export PYTHONPATH="$CODE"

mkdir -p "$OUT"
SLICE="$OUT/slice_${SLURM_ARRAY_TASK_ID}.tsv"
awk -v n="$NCHUNK" -v k="$SLURM_ARRAY_TASK_ID" 'NR % n == k' "$ARMS" > "$SLICE"
echo "task $SLURM_ARRAY_TASK_ID: $(wc -l < "$SLICE") arms"

$PY "$CODE/ba_generalizable_contacts.py" \
    --arms "$SLICE" \
    --out "$OUT/part_${SLURM_ARRAY_TASK_ID}.csv" \
    --start-ns 40 --end-ns 500
