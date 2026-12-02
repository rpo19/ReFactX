#!/bin/bash
# Arrow-format mix v3 SFT (Qwen3-4B, 1 epoch) + KQA eval. Waits until a GPU is completely
# free (other users' jobs share these GPUs and SFT needs the whole T4).
cd "$(dirname "$0")/.." && source venv/bin/activate && mkdir -p logs/arrow
set -a; . ./.env; set +a
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<300{print $1; exit}'; }
until G=$(free_gpu); [ -n "$G" ]; do sleep 300; done
echo "$(date +%T) using GPU $G" > logs/arrow/sft_gpu.txt
[ -f sft_output_mixv3ep1arrow_qwen3_4b/adapter_config.json ] || \
  CUDA_VISIBLE_DEVICES=$G python utils/sft_train.py --config configs/sft_mixv3ep1arrow_qwen3_4b.json > logs/arrow/sft_mixv3ep1arrow_qwen3_4b.log 2>&1
rm -f sft_output_mixv3ep1arrow_qwen3_4b/checkpoint-*/optimizer.pt
CUDA_VISIBLE_DEVICES=$G python utils/eval.py --config configs/arrow_kqa_qwen3_4b_mixv3ep1.json > logs/arrow/arrow_kqa_qwen3_4b_mixv3ep1.log 2>&1
touch logs/arrow/SFT_DONE
