#!/bin/bash
#SBATCH --job-name=sasa_burial
#SBATCH --output=/projects/ivta1597/biosensors/logs/sasa_bur_%A_%a.out
#SBATCH --error=/projects/ivta1597/biosensors/logs/sasa_bur_%A_%a.err
#SBATCH --account=ucb351_asc4
#SBATCH --partition=acpu
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=ib
#SBATCH --qos=cpu-normal
#SBATCH --mail-user=ivana.tang@colorado.edu
#SBATCH --mail-type=END,FAIL
#
# Buried SASA for the bile-acid cohort, one array task per arm.
#
#   mkdir -p /projects/ivta1597/biosensors/logs          # once, SLURM will not
#   sbatch --array=1-277%30 sasa_burial/submit_sasa_burial.sh
#
# The arm list is ba_arms_277.tsv, which already carries absolute paths to each
# arm's structure and trajectory and is already the post-exclusion cohort. The
# alternative, rebuilding paths from seq_ids plus a label-to-subdirectory map,
# would also have to know that this cohort sits under BA_boltz_models in a
# _qfix run directory, which is not what CLAUDE.md's production path says.
#
# Outputs go to one flat directory keyed by arm name, NOT beside each
# trajectory, because /scratch auto-deletes after 90 days and these are the
# inputs to a feature table that has to outlive the trajectories.
set -uo pipefail

GMX="/projects/ivta1597/pkgs/gromacs-2025.3/bin/gmx"
REPO="/projects/ivta1597/biosensors"
MANIFEST="${1:-/scratch/alpine/ivta1597/ba_arms_277.tsv}"
OUTDIR="${2:-/scratch/alpine/ivta1597/sasa_burial}"

module purge
module load gcc
module load openmpi
# Without this the linker picks the HPC image's old /lib64/libstdc++.so.6 and
# gmx dies on missing GLIBCXX_3.4.26/29/32 and CXXABI_1.3.13/15, measured on
# this cohort. CLAUDE.md documents the same fallback for pandas; it bites any
# binary built against a newer libstdc++, GROMACS included. The env's own copy
# (libstdc++.so.6.0.34) carries every symbol the error names.
export LD_LIBRARY_PATH="/projects/ivta1597/software/anaconda/envs/biosensors/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUTDIR"

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [[ -z "$line" ]]; then
    echo "No entry for array task ${SLURM_ARRAY_TASK_ID} - exiting"
    exit 0
fi
IFS=$'\t' read -r arm gro xtc sdf <<< "$line"
ndx="$(dirname "$xtc")/index.ndx"

echo "Task ${SLURM_ARRAY_TASK_ID}: $arm"

if [[ -s "${OUTDIR}/${arm}_prot.xvg" ]]; then
    echo "  SKIP: already done"
    exit 0
fi
for f in "$gro" "$xtc" "$ndx"; do
    if [[ ! -f "$f" ]]; then
        echo "  ERROR: missing $f" >&2
        exit 1
    fi
done

bash "$REPO/sasa_burial/sasa_burial_one.sh" "$gro" "$xtc" \
    "${OUTDIR}/${arm}" "$GMX" "$ndx"
echo "Task ${SLURM_ARRAY_TASK_ID} complete"
