"""Add a privileged ``teacher_question`` to KQA Pro eval samples.

Privileged-knowledge distillation: the teacher runs the normal constrained
decoding (``utils/eval.py`` with ``question_key: teacher_question`` and a
hinted teacher prompt, see ``utils.hinted_tasks prompt``) on the question plus
everything the dataset knows (gold answer, the disambiguated question entities
from the KoPL ``Find`` steps, the KoPL program). The kept traces are then
trained with the plain question only (``utils/build_kqa_ent_rft.py`` swaps the
teacher question and system prompt for the student ones), so the student learns
to do what the hints made easy.

Unlike ``utils.hinted_tasks build`` the rows keep every field of the input
sample (``program``, ``choices``, ``answer``...), so the outputs can be scored
with ``utils/kqa_stage_metrics.py`` and filtered with the RFT builder.

    python utils/kqa_hinted_samples.py configs/samples/kqapro_train_1000_ent_seed42_part0.jsonl \
        configs/samples/kqapro_train_1000_ent_seed42_part0_hinted.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.hinted_tasks import render_hints, render_program  # noqa: E402
from utils.kqa_stage_metrics import KB, gold  # noqa: E402


def question_entities(kb, program, max_gold=3, ids=False):
    """Names of the entities of every ``Find`` step whose gold entity the
    partially executed program (filters, ``And`` with a ``Relate``) narrows to
    at most ``max_gold``. With ``ids`` the index labels (``Public Enemies
    (Q329448)``): a teacher given the id writes the right homonym without
    listing the others, which a student without hints cannot learn, so by
    default the id is dropped."""
    anchors, _, _ = gold(kb, program)
    labels = []
    for a in anchors:
        if len(a["gold"]) <= max_gold:
            found = sorted(kb.labels[q] for q in a["gold"] if q in kb.labels)
            labels += found if ids else [re.sub(r" \(Q\d+\)$", "", x) for x in found]
    return list(dict.fromkeys(labels))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--kqa-dir", default="/workspace/data/kqa_pro")
    ap.add_argument("--no-program", action="store_true", help="hint only the answer and the entities")
    ap.add_argument("--entity-ids", action="store_true", help="hint entities with their ids (not learnable)")
    args = ap.parse_args()

    kb = KB(str(Path(args.kqa_dir) / "kb.json"))
    n = with_ents = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for line in open(args.input, encoding="utf-8"):
            s = json.loads(line)
            entities = question_entities(kb, s["program"], ids=args.entity_ids)
            steps = None if args.no_program else render_program(s["program"])
            s["teacher_question"] = s["question"] + "\n\n" + render_hints([str(s["answer"])], entities, steps)
            out.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
            with_ents += bool(entities)
    print(f"{n} rows ({with_ents} with entities) -> {args.output}")


if __name__ == "__main__":
    main()
