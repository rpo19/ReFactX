#!/bin/bash
# Wikidata prefix tree for the Qwen3 vocabulary in the arrow fact format (S -> r -> O .).
# Converts the angle-format ReFactX_wikidata_facts.bz2 (no statement nodes) and populates
# table qwen3wdarrow with the same parameters as qwen3. Not run yet: about 1 h to convert,
# ~16 h to populate, ~100 GB in Postgres.
cd "$(dirname "$0")/.."
source venv/bin/activate
set -a; . ./.env; set +a
export POSTGRES_CONNECTION="$POSTGRES_WRITE_URL"
SRC=/workspace/data/ReFactX_data/ReFactX_wikidata_facts.bz2
OUT=/workspace/data/wikidata_arrow/wikidata_arrow.txt.gz
mkdir -p logs/pg "$(dirname "$OUT")"
[ -s "$OUT" ] || python -m utils.convert_fact_format "$SRC" "$OUT" --no-statements || exit 1
python -m utils.populate_postgres "$OUT" \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --prefix " " --end-of-triple ' .' \
  --tokenizer-batch-size 10000 \
  --table-name qwen3wdarrow \
  --rootkey -100 --batch-size 5000000 --switch-parameter 7 \
  --total-number-of-triples 921000000 --count-leaves
echo "exit $?" > logs/pg/qwen3wdarrow.done
