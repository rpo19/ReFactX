#!/bin/bash
# Family comparison (night run).
#  - small (~3-4B), one GPU each: zero-shot, then the same 200-step all-linear LoRA
#    on the same synthetic traces (logs/fam/synth_<slug>.jsonl), then eval again.
#  - medium (7-9B), both GPUs: zero-shot only; each model is downloaded, evaluated
#    and its HF cache removed again (disk is the limit).
# Everything on KQA val 100, prompt v4 + statement index + inverse rules.
cd "$(dirname "$0")/.." && source venv/bin/activate
mkdir -p logs/fam
HUB=~/.cache/huggingface/hub
done_eval() { grep -q macro_correct_accuracy logs/$1.out.0 2>/dev/null; }
ev()  { local gpu=$1 cfg=$2; done_eval $cfg && return
        CUDA_VISIBLE_DEVICES=$gpu python utils/eval.py --config configs/$cfg.json > logs/fam/$cfg.log 2>&1; }
sft() { local gpu=$1 slug=$2
        [ -f sft_output_fam_$slug/checkpoint-200/adapter_model.safetensors ] || \
        CUDA_VISIBLE_DEVICES=$gpu python utils/sft_train.py --config configs/sft_fam_$slug.json > logs/fam/sft_$slug.log 2>&1
        rm -f sft_output_fam_$slug/checkpoint-*/optimizer.pt   # adapters are enough, keep the disk
        ev $gpu fam_kqa_${slug}_sft200; }
free_gb() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
rmhub() { rm -rf "$HUB/models--${1//\//--}"; echo "$(date +%T) removed cache $1 (free $(free_gb)G)"; }

if [ "$1" != "--medium-only" ]; then
# wait for the 9B run (both GPUs)
until done_eval msel_kqa_qwen35_9b; do sleep 60; done
[ -d "$HUB/models--Qwen--Qwen3.5-9B" ] && rmhub Qwen/Qwen3.5-9B
hf download Qwen/Qwen2.5-3B-Instruct > /dev/null 2>&1
hf download meta-llama/Llama-3.2-3B-Instruct > /dev/null 2>&1
hf download ibm-granite/granite-4.1-3b > /dev/null 2>&1

lane0() { ev 0 msel_kqa_qwen25_3b
          ev 0 fam_kqa_granite41_3b_zs
          sft 0 qwen35_4b; sft 0 qwen25_3b; sft 0 llama32_3b; touch logs/fam/LANE0_DONE; }
lane1() { ev 1 msel_kqa_lfm25_2_6b
          ev 1 fam_kqa_llama32_3b_zs
          sft 1 qwen3_4b; sft 1 granite41_3b; sft 1 lfm25_2_6b; touch logs/fam/LANE1_DONE; }
lane0 & lane1 &
wait
fi

# medium, zero-shot only
for p in "qwen25_7b Qwen/Qwen2.5-7B-Instruct 16" "qwen3_8b Qwen/Qwen3-8B 17" "lfm25_8b_a1b LiquidAI/LFM2.5-8B-A1B 18"; do
  set -- $p
  if [ "$(free_gb)" -lt $(( $3 + 1 )) ]; then echo "$(date +%T) skip $2: only $(free_gb)G free"; continue; fi
  hf download $2 > logs/fam/dl_$1.log 2>&1 || { echo "download $2 failed"; continue; }
  if [ $1 = lfm25_8b_a1b ] && [ ! -f /workspace/data/kqa_pro/kqapro_lfm25_8b_qualifiers_statement.pkl ]; then
    python utils/build_kqa_pro_index.py /workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz \
      --backend local --output /workspace/data/kqa_pro/kqapro_lfm25_8b_qualifiers_statement.pkl --model-name $2 > logs/fam/index_$1.log 2>&1
  fi
  CUDA_VISIBLE_DEVICES=0,1 python utils/eval.py --config configs/fam_kqa_$1_zs.json > logs/fam/fam_kqa_$1_zs.log 2>&1
  rmhub $2
done
touch logs/fam/NIGHT_DONE
