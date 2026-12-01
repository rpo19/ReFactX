#!/bin/bash
# Qwen3-4B SFT on the full mix v3 (1 epoch, ~695 steps) and evals on KQA/WebQSP/CWQ.
# Shares the GPUs with other sessions: SFT waits for GPU0, the GPU1 eval waits for GPU1.
cd "$(dirname "$0")/.." && source venv/bin/activate
mkdir -p logs/q3
free_gpu() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -lt 1000 ]; }
until free_gpu 0; do sleep 300; done
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
ev() { done_eval $2 || CUDA_VISIBLE_DEVICES=$1 python utils/eval.py --config configs/$2.json > logs/q3/$2.log 2>&1; }
[ -f sft_output_mixv3ep1_qwen3_4b/adapter_config.json ] || \
  CUDA_VISIBLE_DEVICES=0 python utils/sft_train.py --config configs/sft_mixv3ep1_qwen3_4b.json > logs/q3/sft_mixv3ep1_qwen3_4b.log 2>&1
rm -f sft_output_mixv3ep1_qwen3_4b/checkpoint-*/optimizer.pt
( ev 0 q3_kqa_qwen3_4b_mixv3ep1; ev 0 q3_webqsp_qwen3_4b_mixv3ep1 ) &
( until free_gpu 1; do sleep 300; done; ev 1 q3_cwq_qwen3_4b_mixv3ep1 ) &
wait
touch logs/q3/MIXV3EP1_DONE
