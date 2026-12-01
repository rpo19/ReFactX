#!/bin/bash
# Build the Wikidata prefix tree for the Qwen3 vocabulary (same parameters as qwen36, hpc/populate_wd.sh).
# Input: ReFactX_wikidata_facts.bz2 from the HF dataset rpozzi/ReFactX_data (main), downloaded if missing.
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export POSTGRES_CONNECTION="$POSTGRES_WRITE_URL"
F=/workspace/data/ReFactX_data/ReFactX_wikidata_facts.bz2
if [ ! -s "$F" ] || [ "$(stat -c %s "$F")" -ne 16086565041 ]; then
  (cd /workspace/data/ReFactX_data && git lfs pull --include ReFactX_wikidata_facts.bz2 && git checkout -- ReFactX_wikidata_facts.bz2) || exit 1
fi
python -m utils.populate_postgres "$F" \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --prefix " " --end-of-triple ' .' \
  --tokenizer-batch-size 10000 \
  --table-name qwen3 \
  --rootkey -100 --batch-size 5000000 --switch-parameter 7 \
  --total-number-of-triples 921000000 --count-leaves
echo "exit $?" > logs/pg/qwen3_wikidata.done
