#!/bin/bash
# KQA 100-ID comparison on Qwen3.5-4B, then synthetic SFT:
#   GPU0: prompt v2 + flat qualifier index      (baseline for the index change)
#   GPU1: prompt v3 + statement qualifier index (<S | r | O> <q> <v>)
# then a LoRA SFT on synthetic traces (utils/gen_kqa_synth.py, statement format)
# evaluated with prompt v3 + statement index.
set -uo pipefail
cd /workspace/notebooks/refactx_clean
source venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p logs/kqa_synth logs/sel100
CUDA_VISIBLE_DEVICES=0 python -m utils.eval --config configs/sel100_4b_kqa_promptv2.json --flush > logs/sel100/4b_kqa_promptv2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -m utils.eval --config configs/sel100_4b_kqa_promptv3_statement.json --flush > logs/sel100/4b_kqa_promptv3_statement.log 2>&1 &
wait
accelerate launch --multi_gpu --num_processes 2 -m utils.sft_train \
  --config configs/sft_config_qwen35_4b_kqa_synth.json \
  --output-dir sft_output_4b_kqa_synth > logs/kqa_synth/train.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -m utils.eval --config configs/sel100_4b_kqa_synth300.json --flush > logs/kqa_synth/eval.log 2>&1
echo DONE > logs/kqa_synth/DONE
