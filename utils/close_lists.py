"""Close the answer lists of hinted-teacher traces with the sentinel.

A teacher that sees the gold answers stops reading a list once it has them,
often by repeating the relation (``<S> <r> <a> ; <r> <b> .``) instead of going
on with ``,`` until the decoder writes ``<no further records>``. The student
does not know how many answers there are and must learn to stop at the
sentinel, so such traces teach it to stop early.

For every fact card (angle format, RDF abbreviations) that lists values of a
relation leading to the answers (an answer, or a CVT ``m/...`` whose facts
hold an answer), this script:

* merges the segments of that relation into one ``<r> <a> , <b>`` segment and
  moves it to the end of the card (the facts and their order within a
  relation are unchanged);
* when the KB holds exactly the values listed for ``S r`` in the trace (all
  cards together), appends ``, <no further records>`` as the decoder does
  when the model writes ``,`` after the last value. The card must have room
  for it (the decoder offers ``,`` only below ``max_block_facts`` facts).

The result is a trace the constrained decoder would produce had the model
written ``,`` after each value. Traces whose lists the KB says are incomplete
are left as they are (``utils/build_hinted_sft.py --require-exhausted`` then
drops them).

    python utils/close_lists.py logs/teacher.out.0 logs/teacher_closed.out.0 --tablename qwen3fbwikiprops
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refactx.fact_format import SENTINEL_WORDS  # noqa: E402
from utils.build_hinted_sft import ANGLE_ITEM, CVT, FACT_BLOCK, _same  # noqa: E402

MAX_BLOCK_FACTS = 10


def parse_card(block):
    """``(subject, [(relation, [objects])])`` of one card, segments in order."""
    items = ANGLE_ITEM.findall(block)
    if len(items) < 3 or not items[0][0]:
        return None
    subject, segs, rel, objs, expect_rel = items[0][0].strip(), [], None, [], True
    for name, sep in items[1:]:
        if sep == ";":
            if rel is not None:
                segs.append((rel, objs))
            rel, objs, expect_rel = None, [], True
        elif sep == ",":
            continue
        elif expect_rel:
            rel, expect_rel = name.strip(), False
        else:
            objs.append(name.strip())
    if rel is not None:
        segs.append((rel, objs))
    return subject, segs


def render_card(subject, segs, closed_rel=None):
    parts = []
    for rel, objs in segs:
        vals = [f"<{o}>" for o in objs]
        if rel == closed_rel:
            vals.append(f"<{SENTINEL_WORDS}>")
        parts.append(f"<{rel}> " + " , ".join(vals))
    return f" <{subject}> " + " ; ".join(parts) + " ."


class KBCounter:
    def __init__(self, tablename, tokenizer):
        from dotenv import load_dotenv
        import refactx
        from refactx.generate import PatternConstrainedState
        from refactx.index import DictIndex
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        url = os.environ["BASE_INDEX_PATH"]
        self.index = refactx.load_index(f"{url}{'&' if '?' in url else '?'}tablename={tablename}")
        self.index.set_tokenizer(tokenizer)
        self.tok, self._state = tokenizer, lambda: PatternConstrainedState(
            tokenizer=tokenizer, cache_index=DictIndex(), subtree_cache=DictIndex())
        self.cache = {}

    def __call__(self, subject, relation):
        """Number of objects of ``S r`` in the KB (the ``<count>`` tool)."""
        key = (subject, relation)
        if key not in self.cache:
            ids = self.tok.encode(f" <{subject}> <{relation}> <", add_special_tokens=False)
            state = self._state()
            sp = getattr(self.index, "switch_parameter", None)
            try:
                if sp is not None and len(ids) >= sp - 1:
                    self.index.next_tokens(ids[:sp - 1], state=state)
                nxt, _ = self.index.next_tokens(ids, state=state)
                self.cache[key] = sum(nxt.values()) if nxt else 0
            except Exception:
                self.cache[key] = -1
        return self.cache[key]


def close_trace(trace, answers, count, max_block_facts=MAX_BLOCK_FACTS):
    """Return (new trace, number of lists closed)."""
    cards = [(m, parse_card(m.group(1))) for m in FACT_BLOCK.finditer(trace)]
    cards = [(m, c) for m, c in cards if c]
    answers = [str(a) for a in answers]

    def holds_answer(objs):
        return any(_same(a, o) for a in answers for o in objs if o != SENTINEL_WORDS)

    answer_cvts = {s for _, (s, segs) in cards if CVT.match(s) and any(holds_answer(o) for _, o in segs)}
    # values listed per (S, r) over the whole trace, and whether a sentinel is there already
    listed, done = {}, set()
    for _, (s, segs) in cards:
        for r, objs in segs:
            listed.setdefault((s, r), [])
            for o in objs:
                if o == SENTINEL_WORDS:
                    done.add((s, r))
                elif o not in listed[(s, r)]:
                    listed[(s, r)].append(o)
    last_card = {}
    for i, (_, (s, segs)) in enumerate(cards):
        for r, _ in segs:
            last_card[(s, r)] = i

    out, pos, closed = [], 0, 0
    for i, (m, (s, segs)) in enumerate(cards):
        targets = []
        for r, objs in segs:
            vals = [o for o in objs if o != SENTINEL_WORDS]
            if (s, r) in done or last_card[(s, r)] != i:
                continue
            if CVT.match(s) or not (holds_answer(vals) or any(o in answer_cvts for o in vals)):
                continue  # inside a CVT the list that matters is the one that reached it
            if r not in targets:
                targets.append(r)
        new_block = None
        if len(targets) == 1:
            r = targets[0]
            merged = [o for rr, objs in segs if rr == r for o in objs]
            rest = [(rr, objs) for rr, objs in segs if rr != r]
            n_facts = sum(len(o) for _, o in rest) + len(merged)
            if n_facts < max_block_facts and count(s, r) == len(listed[(s, r)]):
                new_block = render_card(s, rest + [(r, merged)], closed_rel=r)
                closed += 1
        if new_block is not None:
            out.append(trace[pos:m.start(1)])
            out.append(new_block)
            pos = m.end(1)
    out.append(trace[pos:])
    return "".join(out), closed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--tablename", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--max-block-facts", type=int, default=MAX_BLOCK_FACTS)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    count = KBCounter(args.tablename, AutoTokenizer.from_pretrained(args.tokenizer))
    n = changed = lists = 0
    with open(args.input) as fh, open(args.output, "w") as out:
        out.write(fh.readline())
        for line in fh:
            row = json.loads(line)
            if "input_sample" in row and len(row["input_sample"].get("answer") or []) > 1 and row.get("prediction"):
                n += 1
                new, k = close_trace(row["full_prediction"], row["prediction"], count, args.max_block_facts)
                if k:
                    row["full_prediction"], changed, lists = new, changed + 1, lists + k
                    row["closed_lists"] = k
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{args.input}: {n} multi-answer traces, {changed} rewritten, {lists} lists closed -> {args.output}")


if __name__ == "__main__":
    main()
