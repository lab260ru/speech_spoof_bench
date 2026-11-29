#!/bin/bash
# EXAMPLE: one compute lane per granted GPU. Copy next to $ARENA_WORK/<Model>/ and adapt the dataset
# split per lane. Each lane writes results/<DS>/result.yaml (or touches results/<DS>/FAILED);
# tools/run_submit.sh picks results up as they land.
#
# Usage: MODEL=<Model> GPUS="<idx> <idx> ..." setsid nohup bash run_lanes.sh >> $ARENA_WORK/logs/<Model>_lanes.log 2>&1 &
#   GPUS = nvidia-smi -L indices the user granted for THIS job (PCI order). Never assume indices.
#   USE_TRT=1 -> the TRT class from arena_entry.yaml (engine must exist for each lane's card:
#   tools/build_engines.py), else the PyTorch class.
set -u
: "${ARENA_WORK:?}" "${ARENA_PY:?}" "${MODEL:?set MODEL=<Model>}" "${GPUS:?set GPUS=\"<idx> ...\"}"
W=$ARENA_WORK/$MODEL; LOGS=$ARENA_WORK/logs; mkdir -p "$LOGS"; cd "$W"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$W/model OMP_NUM_THREADS=1

# module:class from the model's own arena_entry.yaml (no central registry).
ENTRY=$("$ARENA_PY" - "$W/model/arena_entry.yaml" "${USE_TRT:-0}" <<'EOF'
import sys, yaml
e = yaml.safe_load(open(sys.argv[1]))
trt = sys.argv[2] == "1" and e.get("trt_module")
print(f"{e['trt_module']}:{e['trt_class']}" if trt else f"{e['module']}:{e['class']}")
EOF
) || exit 1
echo "model $MODEL entry $ENTRY gpus $GPUS $(date +%T)"

fail () { mkdir -p results/$1; touch results/$1/FAILED; echo "FAILED $1 $(date +%T)"; }
std () {  # gpu ds  -- standard parquet dataset registered with `speech-spoof-bench local set`
  [ -f results/$2/result.yaml ] && return
  echo "START $2 gpu$1 $(date +%T) $(nvidia-smi -i $1 --query-gpu=name --format=csv,noheader)"
  CUDA_VISIBLE_DEVICES=$1 "$ARENA_PY" -m speech_spoof_bench.cli run --model-module "$ENTRY" \
    --datasets SpeechAntiSpoofingBenchmarks/$2 --output-dir ./results > "$LOGS/${MODEL}_run_$2.log" 2>&1 || fail $2
  echo "DONE $2 gpu$1 $(date +%T) $(grep -h eer_percent results/$2/result.yaml 2>/dev/null)"
}

# Split the dataset list over the granted GPUs (cheapest first in each lane; DeepVoice early, it gates
# the 1-SRR sets). Non-standard sets (RuASD/RuASD-Hard, LRLspoof, EmoSpoofTTS, ADD labels-only) go
# through their drivers (tools/ruasd_multi.py, ...) in a lane of their own.
read -r -a G <<< "$GPUS"
lane () { local gpu=$1; shift; for ds in "$@"; do std "$gpu" "$ds"; done; }
lane "${G[0]}" DeepVoice HABLA ASVspoof2019_LA &
[ ${#G[@]} -gt 1 ] && lane "${G[1]}" InTheWild ASVspoof5 &
# [ ${#G[@]} -gt 2 ] && ( cd "$W" && "$ARENA_PY" <skill>/tools/ruasd_multi.py --assign "$MODEL:${G[2]}" --finalize ) &
wait
echo "COMPUTE ALL DONE $(date +%T)"
