#!/bin/bash
# ba_feature_backfill.sh -- submits the remaining BA feature-extraction stages
# under the cpu-normal QOS's 1000-job-per-user submit cap.
#
# submit_ba_features.sh fires every stage at once, which is fine for a pilot
# but not for 228 arms: 7 families x 228 = ~1600 jobs against a hard cap of
# 1000 submitted jobs per user (shared with whatever else is queued), so
# sbatch starts rejecting with QOSMaxSubmitJobPerUserLimit partway through.
# This script instead submits in chunks, waiting for the queue to drain
# enough before each one, so no submission is silently lost.
#
# It is resumable: the seq list and the stage list are arguments, so a re-run
# after an interruption only needs the stages that remain.
#
# Usage (nohup it; it sleeps between chunks and outlives the ssh session):
#   nohup bash ba_feature_backfill.sh > /scratch/alpine/ivta1597/ba_backfill/log 2>&1 &
#   nohup bash ba_feature_backfill.sh seq_ids_ba280.txt > .../log 2>&1 &
#   nohup bash ba_feature_backfill.sh seq_ids_ba280.txt salt,bridge > .../log 2>&1 &
#
# A stage can carry its own list as stage=path, for resuming a stage that was
# cut off partway:
#   bash ba_feature_backfill.sh seq_ids_ba280.txt contact=/path/ct_remaining.txt
#
# COHORT and CONFIG are passed through to submit_ba_features.sh, which needs
# them to keep a later arm set's outputs off the earlier cohort's files:
#   COHORT=ba280 CONFIG=${REPO}/config_ba280.yaml \
#     nohup bash ba_feature_backfill.sh seq_ids_ba280.txt > .../log 2>&1 &
set -u

REPO=/projects/ivta1597/biosensors
WORK=/scratch/alpine/ivta1597/ba_backfill
mkdir -p "$WORK"

# Hard cap from `sacctmgr show qos cpu-normal` (MaxSubmitJobsPU). HEADROOM
# keeps a margin so a chunk can't be partly rejected, and leaves room for
# other work submitted from outside this script.
LIMIT=1000
HEADROOM=60
CHUNK=120
POLL_SECONDS=120

SEQ_LIST="${1:-${REPO}/seq_ids_ba.txt}"
# All seven families by default. The previous hardcoded list was a snapshot of
# one interrupted 228-arm run (contact part-done, the three D/W stages already
# finished), which silently featurized the wrong cohort when reused.
STAGE_SPEC="${2:-dw,dwcore,dwtail,contact,salt,bridge,hydration}"

# Cohort label and config, inherited by submit_ba_features.sh. Unset or empty
# reproduces the original 228-arm behaviour exactly.
export COHORT="${COHORT:-}"
export CONFIG="${CONFIG:-}"

# stage:seq_list pairs, run in order. A "stage=path" entry in STAGE_SPEC
# overrides that one stage's list; every other stage gets SEQ_LIST.
STAGES=()
IFS="," read -ra _specs <<< "$STAGE_SPEC"
for _s in "${_specs[@]}"; do
    if [[ "$_s" == *=* ]]; then
        STAGES+=("${_s%%=*}:${_s#*=}")
    else
        STAGES+=("${_s}:${SEQ_LIST}")
    fi
done

queued() { squeue -u ivta1597 -h 2>/dev/null | wc -l; }

# Blocks until the queue can take `need` more jobs without hitting the cap.
wait_for_room() {
    local need=$1
    while true; do
        local q free
        q=$(queued)
        free=$((LIMIT - q))
        if [[ "$free" -ge "$need" ]]; then
            return 0
        fi
        echo "[$(date '+%F %T')]   queue=${q}, need ${need} free, have ${free}; waiting"
        sleep "$POLL_SECONDS"
    done
}

cd "$REPO" || exit 1

for entry in "${STAGES[@]}"; do
    stage="${entry%%:*}"
    list="${entry#*:}"
    if [[ ! -s "$list" ]]; then
        echo "[$(date '+%F %T')] stage=${stage}: list ${list} missing or empty, skipping"
        continue
    fi
    total=$(grep -cvE '^[[:space:]]*(#|$)' "$list")
    echo "[$(date '+%F %T')] ######## stage=${stage}  arms=${total} ########"

    rm -f "${WORK}/${stage}_chunk_"*
    split -l "$CHUNK" -d "$list" "${WORK}/${stage}_chunk_"

    for chunk in "${WORK}/${stage}_chunk_"*; do
        n=$(grep -cvE '^[[:space:]]*(#|$)' "$chunk")
        wait_for_room $((n + HEADROOM))
        echo "[$(date '+%F %T')]   submitting ${stage}: $(basename "$chunk") (${n} arms, queue=$(queued))"
        bash "${REPO}/submit_ba_features.sh" "$stage" "$chunk" 2>&1 \
            | grep -E 'Submitted *:|Submitted [0-9]+ jobs|SUBMIT FAILED|Failed *:' \
            | sed 's/^/      /'
    done
done

echo "[$(date '+%F %T')] ######## backfill done; queue=$(queued) ########"
