#!/bin/bash
# KQA count questions (100, val) for vanilla / synthetic SFT / mix-v3 SFT, and Mintaka test 100
# for Qwen3.5-4B vanilla and mix-v3 (the Wikidata Postgres index is Qwen3.5-tokenized).
cd "$(dirname "$0")/.." && source venv/bin/activate
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
ev() { done_eval $2 || CUDA_VISIBLE_DEVICES=$1 python utils/eval.py --config configs/$2.json > logs/fam/$2.log 2>&1; }
( ev 0 sel100_4b_mintaka; ev 0 mixv3_mintaka_qwen35_4b_sft200; ev 0 cnt100_qwen35_4b_mixv3; ev 0 cnt100_qwen35_4b_zs ) &
( until [ -f logs/fam/MIXV3_DONE ]; do sleep 60; done
  ev 1 cnt100_qwen3_4b_mixv3; ev 1 cnt100_qwen3_4b_zs; ev 1 cnt100_qwen3_4b_synth; ev 1 cnt100_qwen35_4b_synth ) &
wait; touch logs/fam/COUNTS_DONE
