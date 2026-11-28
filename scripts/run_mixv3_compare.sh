#!/bin/bash
# Same recipe as the family test, on the 27B correct traces (logs/sft_training_mix_v3.jsonl).
# Qwen3 / Qwen2.5 can only be scored on KQA (local index); the Postgres indexes for
# 2Wiki / WebQSP / CWQ are tokenized for Qwen3.5, which is also scored in-domain.
cd "$(dirname "$0")/.." && source venv/bin/activate
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
ev()  { done_eval $2 || CUDA_VISIBLE_DEVICES=$1 python utils/eval.py --config configs/$2.json > logs/fam/$2.log 2>&1; }
sft() { [ -f sft_output_mixv3_$2/checkpoint-200/adapter_model.safetensors ] || \
        CUDA_VISIBLE_DEVICES=$1 python utils/sft_train.py --config configs/sft_mixv3_$2.json > logs/fam/sft_mixv3_$2.log 2>&1
        rm -f sft_output_mixv3_$2/checkpoint-*/optimizer.pt; }
( sft 0 qwen3_4b;  ev 0 mixv3_kqa_qwen3_4b_sft200; sft 0 qwen35_4b; ev 0 mixv3_kqa_qwen35_4b_sft200; ev 0 mixv3_webqsp_qwen35_4b_sft200 ) &
( sft 1 qwen25_3b; ev 1 mixv3_kqa_qwen25_3b_sft200
  until [ -f sft_output_mixv3_qwen35_4b/checkpoint-200/adapter_model.safetensors ] && ! pgrep -f "sft_mixv3_qwen35" >/dev/null; do sleep 60; done
  ev 1 mixv3_2wiki_qwen35_4b_sft200; ev 1 mixv3_cwq_qwen35_4b_sft200 ) &
wait; touch logs/fam/MIXV3_DONE
