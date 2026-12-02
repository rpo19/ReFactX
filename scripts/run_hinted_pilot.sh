#!/bin/bash
# Hinted teacher pilot with Qwen3-4B on the four benchmarks (train splits, 30 questions each),
# then the student SFT rows. Usage: scripts/run_hinted_pilot.sh [GPU]
cd "$(dirname "$0")/.." && source venv/bin/activate
GPU=${1:-1}
mkdir -p logs/hinted
for d in kqa webqsp cwq 2wiki; do
  CUDA_VISIBLE_DEVICES=$GPU python utils/eval.py --config configs/hint_${d}_qwen3_4b_pilot.json --flush \
    > logs/hinted/hint_${d}_qwen3_4b_pilot.log 2>&1
done
TOK=Qwen/Qwen3-4B-Instruct-2507
python -m utils.build_hinted_sft logs/hint_kqa_qwen3_4b_pilot.out.0 \
  --student-prompt prompts/prompt_kqa_pro_teacher_v4_arrow.yaml --tokenizer $TOK \
  --output logs/hinted/kqa_pilot_sft.jsonl --rejected logs/hinted/kqa_pilot_rejected.jsonl
python -m utils.build_hinted_sft logs/hint_webqsp_qwen3_4b_pilot.out.0 logs/hint_cwq_qwen3_4b_pilot.out.0 \
  logs/hint_2wiki_qwen3_4b_pilot.out.0 --accept partial \
  --student-prompt prompts/prompt_compact.yaml --tokenizer $TOK \
  --output logs/hinted/fb_wd_pilot_sft.jsonl --rejected logs/hinted/fb_wd_pilot_rejected.jsonl
touch logs/hinted/PILOT_DONE
