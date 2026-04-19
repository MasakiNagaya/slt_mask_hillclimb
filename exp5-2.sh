#!/usr/bin/env bash
set -euo pipefail

PY=python3
HC_SCRIPT=stable_hc.py

INPUTS=(
  /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt
  /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_LFSS0.pt
  /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/KN-0_R0.pt
  /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/KN-0_LFSS0.pt
)

OUT_ROOT=/home/mnagaya/Research/le4_img/exp8-HC-mnist/results-delta0

SPARSITY=0.5
FLIP_BITS=64
CANDIDATES=16
JUDGE_BATCHES=64
TOTAL_STEPS=5000
MIN_DELTA="0"
FREEZE_MODE="score_extreme"

SEEDS_HC=(0 1 2 3 4 5 6 7 8 9)
FREEZE_RATES=(0.0 0.25 0.5 0.75)
# FREEZE_RATES=(0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9)

# sanity checks
[[ -f "$HC_SCRIPT" ]] || { echo "[ERROR] missing script: $HC_SCRIPT"; exit 1; }
for input_pt in "${INPUTS[@]}"; do
  [[ -f "$input_pt" ]] || { echo "[ERROR] missing input: $input_pt"; exit 1; }
done

for seed_hc in "${SEEDS_HC[@]}"; do
  for fr in "${FREEZE_RATES[@]}"; do
    for input_pt in "${INPUTS[@]}"; do

      # 例: SKC-0_R0.pt -> SKC-0_R0
      base="$(basename "$input_pt")"
      tag="${base%.pt}"

      out_dir="${OUT_ROOT}/exp5/${tag}/fr${fr}/seed${seed_hc}"
      mkdir -p "$out_dir"

      echo "=== seed=${seed_hc} fr=${fr} input=${tag} ==="

      $PY "$HC_SCRIPT" \
        --input "$input_pt" \
        --output_dir "$out_dir" \
        --seed "$seed_hc" \
        --sparsity "$SPARSITY" \
        --flip_bits "$FLIP_BITS" \
        --candidates "$CANDIDATES" \
        --judge_batches "$JUDGE_BATCHES" \
        --total_steps "$TOTAL_STEPS" \
        --min_delta "$MIN_DELTA" \
        --freeze_rate "$fr" \
        --freeze_mode "$FREEZE_MODE" \
        --score_signed \
        2>&1 | tee "$out_dir/run.log"

    done
  done
done
