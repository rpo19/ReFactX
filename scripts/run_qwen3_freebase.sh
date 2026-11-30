#!/bin/bash
# Qwen3-4B on Freebase (qwen3fbwikiprops): zero-shot and mix v3 SFT on WebQSP/CWQ (GPU1),
# SFT on the 27B traces without Mintaka, 1 epoch (GPU0), then its evals on KQA/WebQSP/CWQ.
# Waits until both GPUs are free (another job may be using them).
cd "$(dirname "$0")/.." && source venv/bin/activate
mkdir -p logs/q3
free_gpu() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -lt 1000 ]; }
until free_gpu 0 && free_gpu 1; do sleep 300; done
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
ev() { done_eval $2 || CUDA_VISIBLE_DEVICES=$1 python utils/eval.py --config configs/$2.json > logs/q3/$2.log 2>&1; }
( [ -f sft_output_nomintaka_qwen3_4b/adapter_config.json ] || \
    CUDA_VISIBLE_DEVICES=0 python utils/sft_train.py --config configs/sft_nomintaka_qwen3_4b.json > logs/q3/sft_nomintaka_qwen3_4b.log 2>&1
  rm -f sft_output_nomintaka_qwen3_4b/checkpoint-*/optimizer.pt
  ev 0 q3_kqa_qwen3_4b_nomintaka; ev 0 q3_webqsp_qwen3_4b_nomintaka ) &
( ev 1 q3_webqsp_qwen3_4b_zs; ev 1 q3_cwq_qwen3_4b_zs; ev 1 q3_webqsp_qwen3_4b_mixv3_sft200; ev 1 q3_cwq_qwen3_4b_mixv3_sft200
  until [ -f sft_output_nomintaka_qwen3_4b/adapter_config.json ]; do sleep 120; done; ev 1 q3_cwq_qwen3_4b_nomintaka ) &
wait
touch logs/q3/ALL_DONE
