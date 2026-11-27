#!/bin/bash
# Wait for the running evals, then: LoRA SFT of Qwen3.5-4B on the synthetic KQA
# traces (utils/gen_kqa_synth.py) and the 100-ID KQA eval with prompt v2.
set -uo pipefail
cd /workspace/notebooks/refactx_clean
source venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p logs/kqa_synth
while pgrep -f "utils.eval --config configs/sel100_4b_(ownbeam4|kqa_promptv2)" >/dev/null || \
      [ ! -s logs/sel100_4b_kqa_promptv2.out.0 ]; do sleep 60; done
while pgrep -f "sel100_4b_kqa_promptv2.json" >/dev/null; do sleep 60; done
accelerate launch --multi_gpu --num_processes 2 -m utils.sft_train \
  --config configs/sft_config_qwen35_4b_kqa_synth.json \
  --output-dir sft_output_4b_kqa_synth > logs/kqa_synth/train.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -m utils.eval --config configs/sel100_4b_kqa_synth300.json --flush > logs/kqa_synth/eval.log 2>&1
echo DONE > logs/kqa_synth/DONE
