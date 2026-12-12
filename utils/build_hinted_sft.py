"""Turn teacher outputs on hinted tasks into student SFT rows.

Input: ``utils/eval.py`` logs (``.out*``) produced on rows of
:mod:`utils.hinted_tasks` with ``question_key: teacher_question`` and a hinted
teacher prompt. A trace is kept when:

* it ends with an answer block and did not hit ``max_new_tokens``;
* it made at least one fact/count call;
* it does not talk about the hints (``LEAK``) and has at most
  ``--max-sentinels`` exhausted-retrieval sentinels;
* every answer except yes/no appears among the retrieved values or count
  results (``grounded``; ``--no-grounding`` disables it), so a teacher cannot
  copy the hinted answer after unrelated retrievals;
* ``qa`` with several gold answers (``--require-exhausted``): the relation
  that gave each answer ends with the ``no further records`` sentinel in the
  trace (behind a Freebase CVT ``m/...``: the relation that reached the CVTs). The teacher knows how many answers there are from
  the hints; the student must learn to stop at the sentinel instead;
* ``qa``: the answer matches the gold answer (``utils.answer_normalization``;
  ``--accept partial`` also keeps answers that are a correct subset, useful for
  WebQSP/CWQ questions with many answers);
* ``entities``: the answer is the gold entity set (names compared without a
  trailing parenthetical, so ``Titanic (Q44578)`` matches ``Titanic``) and every
  answered entity appears in a retrieved fact.

Output rows follow the SFT format of ``logs/fam/*.jsonl``: ``prompt`` is the
student prompt applied to the plain question (no hints), ``full_prediction`` is
the teacher trace.

Example::

    python -m utils.build_hinted_sft logs/hint_kqa_qwen3_4b.out.0 \\
        --student-prompt prompts/prompt_kqa_pro_teacher_v4_arrow.yaml \\
        --tokenizer Qwen/Qwen3-4B-Instruct-2507 --output logs/hinted/kqa_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import refactx
from refactx.fact_format import SENTINEL_WORDS, get_format
from utils.answer_normalization import fold_entity, verify_answer
from utils.build_kqa_ent_rft import lone_homonym
from utils.hinted_tasks import base_name

FACT_BLOCK = re.compile(r"<fact>(.*?)</fact>", re.S)
COUNT_BLOCK = re.compile(r"<count>")
COUNT_RESULT = re.compile(r"^= *(\d+)", re.M)
YES_NO = {"yes", "no"}
LEAK = re.compile(r"\b(hints?|hinted|gold|correct answer|provided answer|given answer|"
                  r"teacher|dataset|sparql|program)\b", re.I)


ANGLE_ITEM = re.compile(r"<([^<>]*)>|([,;])")
CVT = re.compile(r"^[mg][/.]\w+$")


def card_segments(trace):
    """``(subject, relation, objects)`` of every relation in the angle-format
    fact cards ``<S> <r1> <o> , <o> ; <r2> <o> .``; the sentinel stays in
    ``objects`` (the decoder's ``triples`` drop it)."""
    out = []
    for block in FACT_BLOCK.findall(trace):
        items = ANGLE_ITEM.findall(block)
        if len(items) < 3 or not items[0][0]:
            continue
        subject, rel, objs, expect_rel = items[0][0].strip(), None, [], True
        for name, sep in items[1:]:
            if sep == ";":
                if rel is not None:
                    out.append((subject, rel, objs))
                rel, objs, expect_rel = None, [], True
            elif sep == ",":
                continue
            elif expect_rel:
                rel, expect_rel = name.strip(), False
            else:
                objs.append(name.strip())
        if rel is not None:
            out.append((subject, rel, objs))
    return out


def _same(a, b):
    return entity_key(a) == entity_key(b) or verify_answer([a], [b]).normalized_match


def exhausted(prediction, trace):
    """Every answer comes from a relation the trace read up to the sentinel
    (behind a CVT: the relation that reached the CVT)."""
    segs = card_segments(trace)
    done = {(s.lower(), r.lower()) for s, r, objs in segs if SENTINEL_WORDS in objs}

    def closed(s, r):
        return (s.lower(), r.lower()) in done

    for answer in prediction:
        a = str(answer).strip()
        if a.lower() in YES_NO:
            continue
        ok = False
        for s, r, objs in segs:
            if not any(_same(a, o) for o in objs if o != SENTINEL_WORDS):
                continue
            if CVT.match(s):
                # behind a CVT (one marriage, one sibling...) the list to read to
                # the end is the relation that reached the CVTs
                ok = any(closed(s2, r2) for s2, r2, o2 in segs if s in o2)
            else:
                ok = closed(s, r)
            if ok:
                break
        if not ok:
            return False
    return True


def empty_relations(trace):
    """Relations whose only value is the sentinel (nothing retrieved)."""
    bare = sum(SENTINEL_WORDS in b and len(ANGLE_ITEM.findall(b)) < 3 for b in FACT_BLOCK.findall(trace))
    return bare + sum(objs == [SENTINEL_WORDS] for _, _, objs in card_segments(trace))


def outside_facts(text):
    return FACT_BLOCK.sub(" ", text)


def entity_key(name):
    return fold_entity(base_name(name)) or base_name(name)


def retrieved_facts(row, fmt):
    """``(s, r, o)`` of the retrieved facts: the decoder's expanded ``triples``
    when logged (abbreviated cards ``<S> <r1> <O1> ; <r2> <O2>`` hold several
    facts the text pattern does not see), else the facts in the trace text."""
    if row.get("triples"):
        facts = [fmt.parse(t.strip()) for t in row["triples"]]
        return [f[:3] for f in facts if f]
    return fmt.find_facts(row["full_prediction"])


def grounded(prediction, trace, fmt, facts=None):
    """Every answer (except yes/no) appears among the retrieved values or count results.

    With the gold answer in the prompt a teacher can copy the answer after
    retrieving unrelated facts; this rejects those traces.
    """
    values = []
    for s, _, o in (facts if facts is not None else fmt.find_facts(trace)):
        values += [s, o]
    values += COUNT_RESULT.findall(trace)
    text = " ".join(values).lower()
    for answer in prediction:
        a = str(answer).strip()
        if a.lower() in YES_NO:
            continue
        if re.fullmatch(r"-?\d+(\.\d+)?", a):  # numbers: whole value, not a substring of 800000
            if re.search(rf"(?<![\w.]){re.escape(a)}(?![\w.]|\.\d)", text):
                continue
        elif a.lower() in text:
            continue
        if not any(verify_answer([a], [v]).normalized_match for v in values):
            return False
    return True


def check(row, fmt):
    """Return (keep, reason)."""
    s = row["input_sample"]
    trace = row["full_prediction"]
    prediction = row.get("prediction") or []
    if row.get("reached_max_tokens"):
        return False, "max_tokens"
    if not row.get("answer_complete") or not prediction:
        return False, "no_answer"
    facts = FACT_BLOCK.findall(trace)
    if not facts and not COUNT_BLOCK.search(trace):
        return False, "no_tool_call"
    if LEAK.search(outside_facts(trace)):
        return False, "leak"
    if "i don't know" in str(prediction[0]).lower():
        return False, "dont_know"
    if empty_relations(trace) > MAX_SENTINELS:
        return False, "sentinels"
    if lone_homonym(trace):
        return False, "homonym not listed"
    if REQUIRE_GROUNDED and not grounded(prediction, trace, fmt, retrieved_facts(row, fmt)):
        return False, "ungrounded"
    if s["task"] == "entities":
        if {entity_key(p) for p in prediction} != {entity_key(g) for g in s["answer"]}:
            return False, "wrong_entities"
        retrieved = " ".join(facts).lower()
        if not all(str(p).lower() in retrieved for p in prediction):
            return False, "entity_not_retrieved"
        return True, "ok"
    result = verify_answer(prediction, s["answer"], dataset=s["dataset"], question=s["question"])
    if result.normalized_match or result.strict_match:
        if REQUIRE_EXHAUSTED == "all" or (REQUIRE_EXHAUSTED == "multi" and len(s["answer"]) > 1):
            if not exhausted(prediction, trace):
                return False, "not_exhausted"
        return True, "ok"
    if ACCEPT == "partial" and result.partial_match:
        return True, "ok_partial"
    return False, "wrong_answer"


ACCEPT = "exact"
MAX_SENTINELS = 2
REQUIRE_GROUNDED = True
REQUIRE_EXHAUSTED = "none"


def main():
    global ACCEPT, MAX_SENTINELS, REQUIRE_GROUNDED, REQUIRE_EXHAUSTED
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--student-prompt", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--accept", choices=["exact", "partial"], default="exact")
    parser.add_argument("--rejected", default=None, help="also write the rejected rows (with reason)")
    parser.add_argument("--max-sentinels", type=int, default=2)
    parser.add_argument("--no-grounding", action="store_true",
                        help="do not require the answer to appear in the retrieved facts")
    parser.add_argument("--require-exhausted", choices=["none", "multi", "all"], default="none",
                        help="keep qa traces only if each answer's relation was read up to the "
                             "sentinel: on questions with several gold answers (multi) or on all")
    args = parser.parse_args()
    REQUIRE_EXHAUSTED = args.require_exhausted
    ACCEPT, MAX_SENTINELS = args.accept, args.max_sentinels
    REQUIRE_GROUNDED = not args.no_grounding

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    student = refactx.load_prompt(args.student_prompt)

    stats, seen = Counter(), set()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    rejected = open(args.rejected, "w", encoding="utf-8") if args.rejected else None
    with open(args.output, "w", encoding="utf-8") as out:
        for path in args.logs:
            with open(path, encoding="utf-8") as fh:
                meta = json.loads(fh.readline())
                fmt = get_format(meta.get("fact_format", "angle"))
                for line in fh:
                    row = json.loads(line)
                    if "input_sample" not in row:  # final metrics line
                        continue
                    s = row["input_sample"]
                    keep, reason = check(row, fmt)
                    stats[(s["dataset"], s["task"], reason)] += 1
                    if not keep or s["id"] in seen:
                        if rejected is not None and not keep:
                            rejected.write(json.dumps({"id": s["id"], "reason": reason,
                                                       "full_prediction": row["full_prediction"]},
                                                      ensure_ascii=False) + "\n")
                        continue
                    seen.add(s["id"])
                    out.write(json.dumps(dict(
                        id=s["id"], question=s["question"], gt_answer=s["answer"],
                        prediction=row["prediction"], full_prediction=row["full_prediction"],
                        prompt=refactx.apply_prompt_template(tokenizer, student, s["question"]),
                        triples=row.get("triples", []), dataset=s["dataset"], task=s["task"],
                        kind=f"hinted_{s['task']}", trace_source="hinted_teacher",
                        teacher_model=meta.get("model_name"), num_beams=meta.get("num_beams"),
                        fact_format=meta.get("fact_format", "angle"), source_log=path,
                    ), ensure_ascii=False) + "\n")
    if rejected is not None:
        rejected.close()
    totals = Counter()
    for (d, t, reason), n in sorted(stats.items()):
        totals[(d, t)] += n
    for (d, t), n in sorted(totals.items()):
        kept = sum(v for (d2, t2, r), v in stats.items() if (d2, t2) == (d, t) and r.startswith("ok"))
        reasons = {r: v for (d2, t2, r), v in stats.items() if (d2, t2) == (d, t) and not r.startswith("ok")}
        print(f"{d:7s} {t:8s} kept {kept}/{n}  rejected {reasons}")
    print(f"wrote {len(seen)} rows to {args.output}")


if __name__ == "__main__":
    main()
