#!/bin/bash
# Submit loop: ONE PR at a time; take whichever remaining dataset finished computing first
# (list order = tie-break). Runs alongside the compute lanes, so compute never waits on CI.
# Usage: cd $ARENA_WORK/<Model> && setsid nohup bash <skill>/tools/run_submit.sh "DS1 DS2 ..." \
#          >> $ARENA_WORK/logs/<Model>_submit.log 2>&1 &
# Python: $ARENA_PY (default python3). Per-dataset cycle logs: $ARENA_LOGS (default $ARENA_WORK/logs,
# else ./logs), named <Model>_cycle_<DS>.log.
# A lane signals a compute failure by touching results/<DS>/FAILED -> that dataset is skipped.
# Put DeepVoice before EmoSpoofTTS/LRLspoof: their 1-SRR threshold comes from the model's DeepVoice EER.
CYCLE=$(dirname "$(readlink -f "$0")")/cycle.py
PY=${ARENA_PY:-python3}
LOGS=${ARENA_LOGS:-${ARENA_WORK:+$ARENA_WORK/logs}}; LOGS=${LOGS:-logs}; mkdir -p "$LOGS"
M=$(basename "$PWD")
left="$1"
while [ -n "$(echo $left)" ]; do
  pick=""
  for DS in $left; do
    if [ -f results/$DS/FAILED ]; then echo "SKIP $DS compute failed"; left=$(echo " $left " | sed "s/ $DS / /"); continue 2; fi
    [ -f results/$DS/result.yaml ] && { pick=$DS; break; }
  done
  [ -z "$pick" ] && { sleep 60; continue; }
  log="$LOGS/${M}_cycle_$pick.log"
  "$PY" "$CYCLE" $pick >> "$log" 2>&1
  echo "CYCLE $pick rc=$? $(date +%T) | $(tail -1 "$log")"
  left=$(echo " $left " | sed "s/ $pick / /")
done
echo "SUBMIT ALL DONE $(date +%T)"
