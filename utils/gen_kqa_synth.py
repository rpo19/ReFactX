"""Synthetic memreason-style SFT traces over the real KQA Pro KB.

memreason (small_cot/memreason/experiments/synthetic_facts/gen_kb.py) builds a
made-up world and asks templated questions of several kinds, each answered by
the exact list of facts it needs. Here the same idea runs over the KQA Pro KB,
with facts written exactly as the ReFactX index holds them
(``utils.prep_kqa_pro.iter_triples`` with qualifiers), so every trace line is
reachable by constrained decoding.

Kinds (``--kinds``):
  1hop       What is the <r> of <S>?                       (r has one object)
  2hop       What is the <r2> of the <r1> of <S>?
  3hop       What is the <r3> of the <r2> of the <r1> of <S>?
  compare    Which has the greater/earlier <attr>, <A> or <B>?   (same class)
  count      How many <r> does <S> have?                   (<count> tool)
  qualifier  What is the <q> of the <r> <V> of <S>?         (r (q) qualifier)
  verify     Is <O> the <r> of <S>?                         (half are no)
  inverse    Which <class> has <O> as its <r>?               (<O> <is r of> <S>, --rules)
  inverse_hop What is the <r2> of the <class> whose <r> is <O>?

Rows: {"id", "question", "gt_answer", "full_prediction", "prompt", "kind",
"dataset", "trace_source"}; ``prompt`` is the chat-templated system prompt
plus question, as in ``logs/kqa_gold_train_prompted.jsonl``.

Entities named in the gold programs of ``--exclude`` (the 100-ID eval set by
default) are never used as question subjects or answers.

Usage:
  python -m utils.gen_kqa_synth --per-kind 3000 --output logs/kqa_synth_train.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

from utils import prep_kqa_pro as prep

TRIPLE = re.compile(r"^<(.*)> <(.*)> <(.*)> \.$")
QUAL = re.compile(r"^(.*) \((.*)\)$")
NUM = re.compile(r"^(-?\d+(?:\.\d+)?)(?: (.+))?$")
DATE = re.compile(r"^\d{4}(-\d{2}-\d{2})?$")
KINDS = ["1hop", "2hop", "3hop", "compare", "count", "qualifier", "verify", "inverse", "inverse_hop"]
SKIP_HOP = {"instance of", "title", "name", "official website", "native label",
            "described at URL", "image", "logo image"}


def fact(s, r, o):
    return f"<fact> <{s}> <{r}> <{o}> . </fact>"


TEMPLATE = {"pre": "", "eot": "<|im_end|>"}  # set per tokenizer in main(), see turn_markers()


def finish(lines, answer):
    block = "<answer>\n" + json.dumps([bare(str(a)) for a in answer], ensure_ascii=False) + "\n</answer>"
    return TEMPLATE["pre"] + "\n".join(lines + [block]) + TEMPLATE["eot"]


def turn_markers(tok, system):
    """Text around the assistant content for this chat template.

    ``eot`` is what the template writes after the content (``<|im_end|>``,
    ``<|eot_id|>``, ``<|end_of_text|>``...). ``pre`` closes a reasoning block
    the generation prompt opened (LFM2.5 always starts the turn with ``<think>``):
    the trace then begins with an empty thought.
    """
    msgs = system + [{"role": "user", "content": "Q?"}]
    gen = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "§"}],
                                   tokenize=False, enable_thinking=False)
    eot = full.split("§")[-1].rstrip("\n")
    pre = "</think>\n" if gen.rstrip().endswith("<think>") else ""
    return {"pre": pre, "eot": eot}


class Graph:
    def __init__(self, kb_path: Path, qualifier_format: str = "statement"):
        self.qualifier_format = qualifier_format
        kb = json.loads(kb_path.read_text(encoding="utf-8"))
        names = prep.display_names(kb)
        if isinstance(names, tuple):
            names = names[0]
        self.adj = collections.defaultdict(lambda: collections.defaultdict(list))
        seen = set()
        self.stmts = []  # (subject, relation, object, qualifier key, value): one value for that key
        stmt_q = collections.defaultdict(lambda: collections.defaultdict(list))
        for line in prep.iter_triples(kb, names, True, qualifier_format=qualifier_format):
            if line in seen:
                continue
            seen.add(line)
            m = TRIPLE.match(line)
            if m:
                s, r, o = m.groups()
                if " | " in s:  # statement node <S | r | O> <q> <v>
                    stmt_q[s][r].append(o)
                    continue
                self.adj[s][r].append(o)
        for node, quals in stmt_q.items():
            parts = node.split(" | ")
            if len(parts) != 3:
                continue
            for q, vals in quals.items():
                if len(vals) == 1:
                    self.stmts.append((*parts, q, vals[0]))
        self.cls = {s: rels["instance of"][0] for s, rels in self.adj.items()
                    if len(rels.get("instance of", [])) == 1}

    def is_entity(self, x):
        return x in self.adj and len(self.adj[x]) >= 3

    def single(self, s, r):
        objs = self.adj.get(s, {}).get(r, [])
        return objs[0] if len(objs) == 1 else None

    allowed: dict | None = None  # relation -> frequency in KQA Pro train programs

    def ok(self, r):
        return r not in SKIP_HOP and not QUAL.match(r) and (self.allowed is None or r in self.allowed)

    def hop_rels(self, s):
        return [r for r, objs in self.adj[s].items() if len(objs) == 1 and self.ok(r)]


def pick(g, rng, cands):
    """Choose a relation in proportion to its train frequency (uniform without vocab)."""
    if g.allowed is None:
        return rng.choice(cands)
    return rng.choices(cands, weights=[g.allowed[r] for r in cands])[0]


def train_vocab(path: Path, min_count: int = 20):
    """Relation, attribute and qualifier keys used in the gold programs of the train split."""
    rels, quals = collections.Counter(), collections.Counter()
    fn_rel = {"Relate", "QueryAttr", "QueryRelation", "FilterNum", "FilterYear", "FilterDate",
              "SelectBetween", "SelectAmong", "VerifyStr", "VerifyNum", "VerifyYear", "VerifyDate",
              "QueryAttrUnderCondition", "QueryAttrQualifier", "QueryRelationQualifier"}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            for step in json.loads(line).get("program") or []:
                fn, inp = step.get("function"), step.get("inputs") or []
                if fn in fn_rel and inp:
                    rels[inp[0]] += 1
                if fn in ("QueryAttrQualifier", "QueryRelationQualifier") and len(inp) >= 3:
                    quals[inp[-1]] += 1
                if fn == "QueryRelationQualifier" and len(inp) >= 2:
                    quals[inp[1]] += 1
    return {r: c for r, c in rels.items() if c >= min_count}, set(quals)


def bare(name):
    """Question text names entities without the (Qid) disambiguation."""
    return re.sub(r" \(Q\d+\)$", "", name)


def phrase_chain(rels, subject):
    text = subject
    for r in rels:
        text = f"the {r} of {text}"
    return text


def gen_chain(g, rng, subjects, hops, banned):
    s = rng.choice(subjects)
    lines, rels, x = [], [], s
    for h in range(hops):
        cands = g.hop_rels(x)
        if h < hops - 1:
            cands = [r for r in cands if g.is_entity(g.adj[x][r][0])]
        if not cands:
            return None
        r = pick(g, rng, cands)
        o = g.adj[x][r][0]
        if o == x or o in banned:
            return None
        lines.append(fact(x, r, o))
        rels.append(r)
        x = o
    q = f"What is {phrase_chain(rels, bare(s))}?"
    q = q[0].upper() + q[1:]
    return q, finish(lines, [x]), [x]


def as_number(v):
    if DATE.match(v):
        return ("date", v if len(v) == 10 else v + "-00-00")
    m = NUM.match(v)
    if m:
        return ("num:" + (m.group(2) or ""), float(m.group(1)))
    return None


def gen_compare(g, rng, by_class_attr, banned):
    key = rng.choice(list(by_class_attr))
    pool = by_class_attr[key]
    if len(pool) < 2:
        return None
    a, b = rng.sample(pool, 2)
    attr = key[1]
    va, vb = g.single(a, attr), g.single(b, attr)
    ka, kb_ = as_number(va), as_number(vb)
    if not ka or not kb_ or ka[0] != kb_[0] or ka[1] == kb_[1] or a in banned or b in banned:
        return None
    if ka[0] == "date":
        q = f"Which has the earlier {attr}, {bare(a)} or {bare(b)}?"
        win = a if ka[1] < kb_[1] else b
    else:
        q = f"Which has the greater {attr}, {bare(a)} or {bare(b)}?"
        win = a if ka[1] > kb_[1] else b
    return q, finish([fact(a, attr, va), fact(b, attr, vb)], [win]), [win]


def gen_count(g, rng, subjects, banned):
    s = rng.choice(subjects)
    cands = [r for r, objs in g.adj[s].items()
             if 2 <= len(objs) <= 12 and g.ok(r) and not as_number(objs[0])]
    if not cands:
        return None
    r = pick(g, rng, cands)
    n = len(g.adj[s][r])
    line = f"<count> <{s}> <{r}>\n= {n}\n</count>"
    return f"How many {r} does {bare(s)} have?", finish([line], [n]), [str(n)]


def gen_qualifier(g, rng, qual_pairs, banned):
    s, r, v, q, qv = rng.choice(qual_pairs)
    if s in banned or v in banned:
        return None
    if g.allowed is not None and (r not in g.allowed or q not in g.quals):
        return None
    n, vb = bare(s), bare(v)
    if q == "point in time":
        question = f"When did {n} have {vb} as its {r}?"
    elif q == "start time":
        question = f"Since when has {n} had {vb} as its {r}?"
    elif q == "end time":
        question = f"Until when did {n} have {vb} as its {r}?"
    else:
        question = f"What is the {q} of {n}'s {r} {vb}?"
    if g.qualifier_format == "statement":
        lines = [fact(s, r, v), fact(f"{s} | {r} | {v}", q, qv)]
    else:
        lines = [fact(s, r, v), fact(s, f"{r} ({q})", qv)]
    return question, finish(lines, [qv]), [qv]


def gen_verify(g, rng, subjects, by_rel_objects, banned):
    s = rng.choice(subjects)
    cands = [r for r in g.hop_rels(s) if len(by_rel_objects.get(r, ())) > 5]
    if not cands:
        return None
    r = pick(g, rng, cands)
    o = g.adj[s][r][0]
    if o in banned:
        return None
    if rng.random() < 0.5:
        asked, ans = o, "yes"
    else:
        asked = rng.choice(by_rel_objects[r])
        if asked == o or asked in g.adj[s][r]:
            return None
        ans = "no"
    return f"Is {bare(asked)} the {r} of {bare(s)}?", finish([fact(s, r, o)], [ans]), [ans]


def described(g, s):
    """How a question refers to S without naming it: its class, or 'what'."""
    c = g.cls.get(s)
    return f"the {bare(c)}" if c else "the entity"


def gen_inverse(g, rng, inv_pairs, banned):
    """Which <class> has <r> <O>?  ->  <O> <is r of> <S>   (S is unique for (r, O))."""
    r, o, s = rng.choice(inv_pairs)
    if s in banned or o in banned:
        return None
    q = f"Which {described(g, s)[4:]} has {bare(o)} as its {r}?"
    return q, finish([fact(o, g.inverse[r], s)], [s]), [s]


def gen_inverse_hop(g, rng, inv_pairs, banned):
    """What is the <r2> of the <class> whose <r> is <O>?  ->  inverse fact, then forward fact."""
    r, o, s = rng.choice(inv_pairs)
    if s in banned or o in banned:
        return None
    cands = [r2 for r2 in g.hop_rels(s) if r2 != r]
    if not cands:
        return None
    r2 = pick(g, rng, cands)
    x = g.adj[s][r2][0]
    if x in banned or x == o:
        return None
    q = f"What is the {r2} of {described(g, s)} whose {r} is {bare(o)}?"
    q = q[0].upper() + q[1:]
    return q, finish([fact(o, g.inverse[r], s), fact(s, r2, x)], [x]), [x]


def banned_names(path: Path):
    out = set()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for step in row.get("program") or []:
            if step.get("function") == "Find" and step.get("inputs"):
                out.add(step["inputs"][0])
        for a in row.get("answer") if isinstance(row.get("answer"), list) else [row.get("answer")]:
            out.add(str(a))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", type=Path, default=Path("/workspace/data/kqa_pro/kb.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--per-kind", type=int, default=3000)
    ap.add_argument("--kinds", nargs="+", default=KINDS)
    ap.add_argument("--prompt", default="prompts/prompt_kqa_pro_teacher_v4.yaml")
    ap.add_argument("--rules", type=Path, default=Path("configs/rules/kqa_inverse.yaml"),
                    help="inverse rules served by the eval index (refactx.rules); used by the inverse kinds")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--exclude", type=Path, default=Path("configs/samples/kqapro_val_100_seed42.jsonl"))
    ap.add_argument("--train", type=Path, default=Path("/workspace/data/kqa_pro/train.jsonl"),
                    help="restrict relations to those in these gold programs ('' to allow all)")
    ap.add_argument("--qualifier-format", choices=["flat", "statement"], default="statement",
                    help="must match the index (see utils/prep_kqa_pro.py)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import yaml
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    system = yaml.safe_load(open(args.prompt, encoding="utf-8"))
    TEMPLATE.update(turn_markers(tok, system))
    print(f"template: pre={TEMPLATE['pre']!r} eot={TEMPLATE['eot']!r}")

    rng = random.Random(args.seed)
    g = Graph(args.kb, args.qualifier_format)
    if str(args.train):
        g.allowed, g.quals = train_vocab(args.train)
        print(f"train vocab: {len(g.allowed)} relations/attributes, {len(g.quals)} qualifiers")
    banned = banned_names(args.exclude)
    subjects = sorted(s for s in g.adj if g.is_entity(s) and s not in banned)
    by_class_attr = collections.defaultdict(list)
    by_rel_objects = collections.defaultdict(set)
    qual_pairs = []
    for s in subjects:
        for r, objs in g.adj[s].items():
            m = QUAL.match(r) if g.qualifier_format == "flat" else None
            if m and len(objs) == 1 and g.single(s, m.group(1)) is not None:
                qual_pairs.append((s, m.group(1), g.single(s, m.group(1)), m.group(2), objs[0]))
            if len(objs) == 1 and not m and g.ok(r) and s in g.cls and as_number(objs[0]):
                by_class_attr[(g.cls[s], r)].append(s)
            if not m and g.ok(r):
                by_rel_objects[r].update(objs)
    if g.qualifier_format == "statement":
        subj_set = set(subjects)
        qual_pairs = [st for st in g.stmts if st[0] in subj_set]
    # Inverse relations exactly as refactx.rules derives them at eval time.
    from refactx.rules import load_rules, select_inverse
    triples = [(s, r, o) for s, rels in g.adj.items() for r, objs in rels.items() for o in objs]
    g.inverse = select_inverse(triples, load_rules(args.rules)["inverse"])
    rev = collections.defaultdict(list)
    for s, r, o in triples:
        if r in g.inverse:
            rev[(r, o)].append(s)
    subj_set = set(subjects)
    inv_pairs = [(r, o, ss[0]) for (r, o), ss in rev.items()
                 if len(ss) == 1 and ss[0] in subj_set and o not in banned and g.ok(r)]
    print(f"inverse relations {len(g.inverse)}, unique inverse pairs {len(inv_pairs)}")
    by_class_attr = {k: v for k, v in by_class_attr.items() if len(v) >= 2}
    by_rel_objects = {r: sorted(o - banned) for r, o in by_rel_objects.items()}
    print(f"subjects {len(subjects)}, compare groups {len(by_class_attr)}, qualifier pairs {len(qual_pairs)}")

    makers = {
        "1hop": lambda: gen_chain(g, rng, subjects, 1, banned),
        "2hop": lambda: gen_chain(g, rng, subjects, 2, banned),
        "3hop": lambda: gen_chain(g, rng, subjects, 3, banned),
        "compare": lambda: gen_compare(g, rng, by_class_attr, banned),
        "count": lambda: gen_count(g, rng, subjects, banned),
        "qualifier": lambda: gen_qualifier(g, rng, qual_pairs, banned),
        "verify": lambda: gen_verify(g, rng, subjects, by_rel_objects, banned),
        "inverse": lambda: gen_inverse(g, rng, inv_pairs, banned),
        "inverse_hop": lambda: gen_inverse_hop(g, rng, inv_pairs, banned),
    }
    counts = collections.Counter()
    seen = set()
    with args.output.open("w", encoding="utf-8") as out:
        for kind in args.kinds:
            misses = 0
            while counts[kind] < args.per_kind and misses < 200_000:
                item = makers[kind]()
                if item is None or item[0] in seen:
                    misses += 1
                    continue
                question, trace, answer = item
                seen.add(question)
                prompt = tok.apply_chat_template(
                    system + [{"role": "user", "content": question}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                out.write(json.dumps({
                    "id": f"synth-{kind}-{counts[kind]}", "question": question, "gt_answer": [bare(str(a)) for a in answer],
                    "full_prediction": trace, "prompt": prompt, "kind": kind,
                    "dataset": "kqa_pro", "trace_source": "synthetic_kb",
                }, ensure_ascii=False) + "\n")
                counts[kind] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
