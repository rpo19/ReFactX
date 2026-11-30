#!/bin/bash
# Build the Freebase prefix tree for the Qwen3 vocabulary (Qwen3-4B / Qwen3-30B-A3B share it).
# Same parameters as qwen36fbwikiprops; the connection comes from POSTGRES_WRITE_URL in .env (write access).
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export POSTGRES_CONNECTION="$POSTGRES_WRITE_URL"
python -m utils.populate_postgres /workspace/data/ReFactX_data/ReFactX_freebase_facts.bz2 \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --prefix " " --end-of-triple ' .' \
  --tokenizer-batch-size 10000 \
  --table-name qwen3fbwikiprops \
  --rootkey -100 --batch-size 5000000 --switch-parameter 7 \
  --total-number-of-triples 921000000 --count-leaves
echo "exit $?" > logs/pg/qwen3fbwikiprops.done
