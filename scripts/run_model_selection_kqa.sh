#!/bin/bash
# Vanilla model selection on the 100-ID KQA set: prompt v3 + statement-qualifier
# index, rebuilt with each model's tokenizer. Compare with Qwen3.5-4B (47).
set -uo pipefail
cd /workspace/notebooks/refactx_clean
source venv/bin/activate
mkdir -p logs/msel
TRIPLES=/workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz
declare -A MODEL=([qwen3_4b_2507]=Qwen/Qwen3-4B-Instruct-2507 [phi4mini]=microsoft/Phi-4-mini-instruct
                  [llama31_8b]=meta-llama/Llama-3.1-8B-Instruct [granite41_8b]=ibm-granite/granite-4.1-8b)
until grep -q "ibm-granite/granite-4.1-8b" logs/model_downloads.log 2>/dev/null; do sleep 60; done
for slug in "${!MODEL[@]}"; do
  out=/workspace/data/kqa_pro/kqapro_${slug}_qualifiers_statement.pkl
  [ -f $out ] || python utils/build_kqa_pro_index.py $TRIPLES --backend local --output $out \
      --model-name ${MODEL[$slug]} > logs/msel/index_$slug.log 2>&1
done
until [ -f logs/sel100/INVERSE_DONE ]; do sleep 60; done
run() { CUDA_VISIBLE_DEVICES=$1 python -m utils.eval --config configs/msel_kqa_$2.json --flush > logs/msel/$2.log 2>&1; }
run 0 qwen3_4b_2507 &
run 1 phi4mini &
wait
run 0,1 llama31_8b
run 0,1 granite41_8b
echo done > logs/msel/DONE
