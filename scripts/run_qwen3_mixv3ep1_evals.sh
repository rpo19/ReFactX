#!/bin/bash
# Evals for the full-epoch mix v3 Qwen3-4B adapter, all on GPU 0 (GPU 1 is lent to another session).
cd "$(dirname "$0")/.." && source venv/bin/activate
until [ -f sft_output_mixv3ep1_qwen3_4b/adapter_config.json ] && ! pgrep -f "sft_mixv3ep1_qwen3_4b.json" >/dev/null; do sleep 120; done
rm -f sft_output_mixv3ep1_qwen3_4b/checkpoint-*/optimizer.pt
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
for e in q3_kqa_qwen3_4b_mixv3ep1 q3_webqsp_qwen3_4b_mixv3ep1 q3_cwq_qwen3_4b_mixv3ep1; do
  done_eval $e || CUDA_VISIBLE_DEVICES=0 python utils/eval.py --config configs/$e.json > logs/q3/$e.log 2>&1
done
touch logs/q3/MIXV3EP1_DONE
