#!/bin/bash
# Build the prefix tree of the cleaned Freebase v2 dump (arrow format, utils/verbalize_freebase_v2.py)
# for the Qwen3 vocabulary. Same parameters as qwen3fbwikiprops; write connection from .env.
cd "$(dirname "$0")/.."
source venv/bin/activate
set -a; . ./.env; set +a
export POSTGRES_CONNECTION="$POSTGRES_WRITE_URL"
# Deduplicated dump (utils/dedupe_grouped_facts.py); wait for it and its line count.
until [ -s logs/fbv2/dedup.count ]; do sleep 60; done
python -m utils.populate_postgres /workspace/data/freebase_v2/freebase_v2_arrow.dedup.txt.gz \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --prefix " " --end-of-triple ' .' \
  --tokenizer-batch-size 10000 \
  --table-name qwen3fbv2arrow \
  --rootkey -100 --batch-size 5000000 --switch-parameter 7 \
  --total-number-of-triples "$(cat logs/fbv2/dedup.count)" --count-leaves
echo "exit $?" > logs/pg/qwen3fbv2arrow.done
