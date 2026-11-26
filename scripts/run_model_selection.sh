#!/bin/bash
# Vanilla model selection on the 100-ID sets: 4B (one GPU per job), then 9B (both GPUs).
cd /workspace/notebooks/refactx_clean
source venv/bin/activate
mkdir -p logs/sel100
run() { CUDA_VISIBLE_DEVICES=$1 python -m utils.eval --config configs/sel100_$2.json --flush > logs/sel100/$2.log 2>&1; }
( run 0 4b_webqsp; run 0 4b_kqa ) &
( run 1 4b_cwq; run 1 4b_2wiki ) &
wait
for ds in webqsp cwq kqa 2wiki; do run 0,1 9b_$ds; done
echo done > logs/sel100/DONE
