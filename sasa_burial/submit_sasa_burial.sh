#!/bin/bash
#SBATCH --job-name=sasa_burial
#SBATCH --output=/projects/ivta1597/biosensors/logs/sasa_bur_%A_%a.out
#SBATCH --error=/projects/ivta1597/biosensors/logs/sasa_bur_%A_%a.err
#SBATCH --account=ucb351_asc4
#SBATCH --partition=acpu
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=ib
#SBATCH --qos=cpu-normal
#SBATCH --mail-user=ivana.tang@colorado.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --array=1-280%25
#
# Buried SASA for the bile-acid cohort, one array task per arm.
#
#   mkdir -p /projects/ivta1597/biosensors/logs          # once, SLURM will not
#   sbatch --array=1-$(wc -l < seq_ids_ba280.txt)%25 \
#          sasa_burial/submit_sasa_burial.sh seq_ids_ba280.txt
#
# Each task is three gmx sasa passes over one 1227-frame PL_only trajectory,
# which ran in about two minutes per arm locally on one core, so the one hour
# wall clock is generous rather than tight.
#
# Outputs go to a single flat directory keyed by arm name, NOT beside each
# trajectory, because /scratch auto-deletes after 90 days and these are the
# inputs to a feature table that has to outlive the trajectories.
set -uo pipefail

GMX="/projects/ivta1597/pkgs/gromacs-2025.3/bin/gmx"
BASE="/scratch/alpine/ivta1597/LCA_boltz_models"
RUNREL="prod_md_0p9_cutoff_3dt_64x1_16PME_642dd"
OUTDIR="/scratch/alpine/ivta1597/sasa_burial"
REPO="/projects/ivta1597/biosensors"
SEQ_IDS="${1:-$REPO/seq_ids_ba280.txt}"

declare -A TYPE_SUBDIR=(
    ["Binder"]="binders"
    ["False Positive"]="nonbinders"
    ["Low Confidence"]="neg_low_pkt"
    ["Fail Geometry"]="neg_fail_gate"
)

module purge
module load gcc
module load openmpi

mkdir -p "$OUTDIR"

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$SEQ_IDS")
if [[ -z "$line" ]]; then
    echo "No entry for array task ${SLURM_ARRAY_TASK_ID} - exiting"
    exit 0
fi
IFS=$'\t' read -r folder_name label custom_base <<< "$line"

subdir="${TYPE_SUBDIR[$label]:-}"
if [[ -z "$subdir" ]]; then
    echo "ERROR: unknown label '$label' for $folder_name" >&2
    exit 1
fi
if [[ -n "${custom_base:-}" ]]; then
    rundir="${custom_base}/${RUNREL}"
else
    rundir="${BASE}/${subdir}/${folder_name}/${RUNREL}"
fi

echo "Task ${SLURM_ARRAY_TASK_ID}: $folder_name ($label)"
echo "  rundir: $rundir"

if [[ -f "${OUTDIR}/${folder_name}_prot.xvg" ]]; then
    echo "  SKIP: already done"
    exit 0
fi
for f in medoid_PL.pdb PL_only_40_500ns.xtc; do
    if [[ ! -f "${rundir}/${f}" ]]; then
        echo "  ERROR: missing ${rundir}/${f}" >&2
        exit 1
    fi
done

bash "$REPO/sasa_burial/sasa_burial_one.sh" \
    "${rundir}/medoid_PL.pdb" \
    "${rundir}/PL_only_40_500ns.xtc" \
    "${OUTDIR}/${folder_name}" \
    "$GMX"
echo "Task ${SLURM_ARRAY_TASK_ID} complete"
