#!/bin/bash
# Few-shot fact-format comparison on KQA Pro (300 val questions, no SFT):
# angle vs arrow, same prompt content (teacher_v4), same inverse rules, greedy.
# Qwen3-4B runs on the first completely free T4; Qwen3-8B (fp16, ~16 GB) waits until
# both T4s are free. Other users' jobs share these GPUs: never start on a busy one.
cd "$(dirname "$0")/.." && source venv/bin/activate && mkdir -p logs/fewshot
set -a; . ./.env; set +a
free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<300{print $1}' | paste -sd,; }

until G=$(free_gpus); [ -n "$G" ]; do sleep 300; done
G=${G%%,*}
echo "$(date +%T) qwen3_4b on GPU $G" >> logs/fewshot/gpu.txt
for fmt in angle arrow; do
  CUDA_VISIBLE_DEVICES=$G python utils/eval.py --config configs/fs_kqa_${fmt}_qwen3_4b.json \
    > logs/fewshot/fs_kqa_${fmt}_qwen3_4b.log 2>&1
done
touch logs/fewshot/QWEN3_4B_DONE

until [ "$(free_gpus)" = "0,1" ]; do sleep 300; done
echo "$(date +%T) qwen3_8b on GPUs 0,1" >> logs/fewshot/gpu.txt
for fmt in angle arrow; do
  CUDA_VISIBLE_DEVICES=0,1 python utils/eval.py --config configs/fs_kqa_${fmt}_qwen3_8b.json \
    > logs/fewshot/fs_kqa_${fmt}_qwen3_8b.log 2>&1
done
touch logs/fewshot/QWEN3_8B_DONE
