#!/bin/bash
# EXAMPLE (SONAR-Full, 2026-10-28): one compute lane per GPU. Copy into benchmarks/<Model>/ and adapt
# the model module/class, GPU indices and dataset split. Each lane writes results/<DS>/result.yaml
# (or results/<DS>/FAILED); tools/run_submit.sh picks results up as they land.
# 2026-10-28 21:58: user allowed the 3x RTX 5060 Ti too. One lane per GPU (nvidia-smi idx, PCI order).
# TRT class picks the engine for the visible card from trt_sonar-full.json (RTX_4070_Ti_SUPER / RTX_5060_Ti).
B=${ARENA_BENCHMARKS:?set to the benchmarks/ dir}; M=$B/SONAR-Full; cd $M
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$M OMP_NUM_THREADS=1
fail () { mkdir -p results/$1; touch results/$1/FAILED; echo "FAILED $1 $(date +%T)"; }
std () {  # gpu ds
  [ -f results/$2/result.yaml ] && return
  echo "START $2 gpu$1 $(date +%T)"
  CUDA_VISIBLE_DEVICES=$1 speech-spoof-bench run --model-module trt_sonar_full:SONARFullTRT \
    --datasets SpeechAntiSpoofingBenchmarks/$2 --output-dir ./results > logs/run_$2.log 2>&1 || fail $2
  echo "DONE $2 gpu$1 $(date +%T) $(grep -h eer_percent results/$2/result.yaml 2>/dev/null)"
}
lane0 () { std 0 ASVspoof2021_DF; }
lane1 () { std 1 ASVspoof5; }
lane3 () {
  cd $B
  [ -f $M/results/ADD22_eval_31/result.yaml ] || { echo "START ADD22_eval_31 gpu3 $(date +%T)"
    python3 _score_localdir.py SONAR-Full trt_sonar_full:SONARFullTRT ADD22_eval_31 \
      ${ADD22_AUDIO:?local ADD22 track3 test audio dir} --gpu 3 > $M/logs/run_ADD22_eval_31.log 2>&1 || (cd $M; fail ADD22_eval_31)
    echo "DONE ADD22_eval_31 gpu3 $(date +%T) $(grep -h eer_percent $M/results/ADD22_eval_31/result.yaml 2>/dev/null)"; }
  [ -f $M/results/ADD2023_track12_test_r1/result.yaml ] || { echo "START ADD2023_track12_test_r1 gpu3 $(date +%T)"
    python3 _score_localdir.py SONAR-Full trt_sonar_full:SONARFullTRT ADD2023_track12_test_r1 \
      ${ADD23_AUDIO:?local ADD2023 track1.2 testR1 wav dir} --gpu 3 > $M/logs/run_ADD2023_track12_test_r1.log 2>&1 || (cd $M; fail ADD2023_track12_test_r1)
    echo "DONE ADD2023_track12_test_r1 gpu3 $(date +%T) $(grep -h eer_percent $M/results/ADD2023_track12_test_r1/result.yaml 2>/dev/null)"; }
  [ -f $M/results/EmoSpoofTTS/result.yaml ] || { echo "START EmoSpoofTTS gpu3 $(date +%T)"
    python3 EmoSpoofTTS/_score_emospoof.py SONAR-Full --gpu 3 > $M/logs/run_EmoSpoofTTS.log 2>&1 || (cd $M; fail EmoSpoofTTS)
    echo "DONE EmoSpoofTTS gpu3 $(date +%T) $(grep -h srr_complement $M/results/EmoSpoofTTS/result.yaml 2>/dev/null)"; }
}
lane2 () {  # after XMAD (already running on idx2) finishes
  until [ -f results/XMAD/result.yaml ] || ! pgrep -f "datasets SpeechAntiSpoofingBenchmarks/XMAD" >/dev/null; do sleep 60; done
  [ -f results/XMAD/result.yaml ] || fail XMAD
  echo "DONE XMAD gpu2 $(date +%T) $(grep -h eer_percent results/XMAD/result.yaml 2>/dev/null)"
  [ -f results/LRLspoof/result.yaml ] && return
  echo "START LRLspoof gpu2 $(date +%T)"; mkdir -p results/LRLspoof
  (cd $B && python3 LRLspoof/_score_lrlspoof.py --model sonar-full --gpu 2 --out $M/results/LRLspoof/scores.txt --workers 32 \
     && python3 _finalize_lrl.py SONAR-Full) > logs/run_LRLspoof.log 2>&1 || fail LRLspoof
  echo "DONE LRLspoof gpu2 $(date +%T) $(grep -h srr_complement results/LRLspoof/result.yaml 2>/dev/null)"
}
lane0 & lane1 & lane2 & lane3 & wait
echo "COMPUTE ALL DONE $(date +%T)"
