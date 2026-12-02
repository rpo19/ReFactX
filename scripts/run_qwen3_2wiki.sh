#!/bin/bash
# Qwen3-4B on 2Wiki with the new Qwen3-vocab Wikidata index (table qwen3): two queues, one per GPU.
cd "$(dirname "$0")/.." && source venv/bin/activate && mkdir -p logs/q3
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
run() { gpu=$1; shift; for e in "$@"; do done_eval $e || CUDA_VISIBLE_DEVICES=$gpu python utils/eval.py --config configs/$e.json > logs/q3/$e.log 2>&1; done; }
run 0 q3_2wiki_qwen3_4b_zs q3_2wiki_qwen3_4b_mixv3_sft200 &
run 1 q3_2wiki_qwen3_4b_mixv3ep1 q3_2wiki_qwen3_4b_nomintaka &
wait
touch logs/q3/2WIKI_DONE
