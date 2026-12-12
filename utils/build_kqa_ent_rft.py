"""Rejection-sampled SFT data for the entity stage (KQA Pro, ``<ent>``).

Keeps the model's own traces (``utils/eval.py`` output on *train* questions)
that are right at every stage measured by ``utils/kqa_stage_metrics.py``:

* the answer is correct (stage 3);
* every ambiguous question entity resolved to the gold homonym, and no wrong
  homonym was used (stage 1);
* a fact linking a gold entity with a gold relation was retrieved (stage 2),
  when the program has one;
* no budget overrun, no "I don't know", no repeated lookup.

The few-shot system prompt is replaced by a short one (no examples) so the
student learns the behaviour, not the examples.

Traces of a hinted teacher (privileged-knowledge distillation, rows with a
``teacher_question``, see ``utils/kqa_hinted_samples.py``) are trained on the
plain question: the hinted question in the prompt is replaced by the
question, and traces that talk about the hints are dropped.

    python utils/build_kqa_ent_rft.py logs/kqa_ent2_rftgen_train1000.out.0 \
        --system prompts/prompt_kqa_pro_ent2_short.yaml --out logs/kqa_ent_rft/rft.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refactx.fact_format import get_format  # noqa: E402
from utils.kqa_stage_metrics import KB, load, score  # noqa: E402

LEAK = re.compile(r"\b(hints?|hinted|gold|correct answer|provided answer|given answer|"
                  r"teacher|dataset|sparql|program|reasoning steps?)\b", re.I)
TITLE_ID = re.compile(r"^(.*) \((Q\d+|[mg]/\w+)\)$")  # Wikidata or Freebase id


def lone_homonym(pred):
    """An ``<ent>`` list gives a title with an id but no other title with that name:
    the right homonym was picked without listing the others (a hinted teacher
    can, a student cannot)."""
    for items in re.findall(r"<ent>(.*?)</ent>", pred, re.S):
        titles = [t.strip() for t in items.split(";") if t.strip()]
        names = [re.sub(r" \((Q\d+|[mg]/\w+|no further records)\)$", "", t) for t in titles]
        for t in titles:
            m = TITLE_ID.match(t)
            if m and names.count(m.group(1)) < 2:
                return True
    return False


SYSTEM_RE = re.compile(r"(<\|im_start\|>system\n)(.*?)(<\|im_end\|>)", re.DOTALL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--system", required=True, help="prompt yaml whose system message replaces the eval one")
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-s2", action="store_true", default=True)
    ap.add_argument("--max-sentinels", type=int, default=2,
                    help="drop traces with more <fact> calls ending in no further records")
    args = ap.parse_args()

    system = yaml.safe_load(open(args.system))[0]["content"]
    kb = KB()
    reasons = collections.Counter()
    kept = []
    for path in args.outs:
        rows, fmt_name = load(path)
        fmt = get_format(fmt_name)
        for row in rows:
            res = score(kb, fmt, row)
            pred = row.get("full_prediction") or ""
            if not res["correct"]:
                reasons["wrong answer"] += 1
            elif res.get("dont_know") or row.get("reached_max_tokens"):
                reasons["dont know / max tokens"] += 1
            elif "already listed above" in pred:
                reasons["repeated lookup"] += 1
            elif "<answer>" not in pred:
                reasons["no answer tag"] += 1
            elif (re.search(r"<[^<>]*<no further records>", pred)
                  or pred.count("no further records></fact>") + pred.count("<no further records> .</fact>")
                  > args.max_sentinels):
                reasons["sentinel loop"] += 1
            elif LEAK.search(re.sub(r"<(fact|ent|count)>.*?</\1>", " ", pred, flags=re.S)):
                reasons["mentions hints"] += 1
            elif row["input_sample"].get("teacher_question") and lone_homonym(pred):
                reasons["homonym not listed"] += 1
            elif "s1" in res and (not res["s1"] or res.get("wrong_homonym")):
                reasons["wrong entity"] += 1
            elif args.require_s2 and "s2" in res and not res["s2"]:
                reasons["no gold fact"] += 1
            else:
                reasons["kept"] += 1
                prompt, n = SYSTEM_RE.subn(lambda m: m.group(1) + system + m.group(3), row["prompt"], count=1)
                assert n == 1, "no system message in prompt"
                sample = row["input_sample"]
                if sample.get("teacher_question"):
                    assert prompt.count(sample["teacher_question"]) == 1, "hinted question not in prompt"
                    prompt = prompt.replace(sample["teacher_question"], sample["question"])
                kept.append({
                    "prompt": prompt,
                    "full_prediction": pred.rstrip() + "<|im_end|>",
                    "question": row["input_sample"]["question"],
                    "gt_answer": row["gt_answer"],
                    "dataset": "kqa_pro",
                    "ambiguous": res["ambiguous"],
                    "ent_calls": res["ent_calls"],
                    "source_log": path,
                    "id": row["input_sample"]["id"],
                    "trace_source": "hinted_teacher" if sample.get("teacher_question") else "self",
                })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    amb = sum(k["ambiguous"] for k in kept)
    print(dict(reasons), f"kept={len(kept)} ambiguous={amb}")


if __name__ == "__main__":
    main()
