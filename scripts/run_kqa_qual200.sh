#!/bin/bash
# After run_4b_kqa_synth.sh: 200 qualifier questions (QueryAttr/RelationQualifier, disjoint
# from the 100-ID set), base 4B flat vs statement index, then the synthetic-SFT adapter.
set -uo pipefail
cd /workspace/notebooks/refactx_clean
source venv/bin/activate
until [ -f logs/kqa_synth/DONE ]; do sleep 60; done
run() { CUDA_VISIBLE_DEVICES=$1 python -m utils.eval --config configs/$2.json --flush > logs/sel100/$2.log 2>&1; }
run 0 sel200q_4b_kqa_promptv2_flat &
( run 1 sel200q_4b_kqa_promptv3_statement; [ -d sft_output_4b_kqa_synth/checkpoint-300 ] && run 1 sel200q_4b_kqa_synth300_statement ) &
wait
echo DONE > logs/sel100/QUAL200_DONE
