"""Per-stage attribution of KQA Pro traces: entity -> fact -> answer.

The gold KQA ``program`` is partially executed on ``kb.json``:

* **anchors**: for every ``Find(name)`` the set of entities with that name,
  narrowed by the Filter* steps that directly follow it (e.g. ``Find(Carrie)
  -> FilterConcept(film) -> FilterYear(2013)``).  These are the question
  entities the model has to identify.  ``FindAll`` chains (entity found
  through a literal, e.g. an official website) are reported separately.
* **relations**: the relation / attribute names the program uses.

Each trace (``triples`` of an eval ``.out`` file) is then scored:

* stage 1 (entity): every Find anchor is touched by at least one retrieved
  fact; ``wrong_homonym`` = a same-name entity was used but no gold one.
* stage 2 (fact): a retrieved fact links a gold anchor with a gold relation.
* stage 3 (answer): ``evaluation.correct``.

Usage::

    python utils/kqa_stage_metrics.py logs/a.out.0 logs/b.out.0 [--fact-format angle]
        [--dump stages.jsonl]

Labels must be v1 (``Name (Q123)``), the label style of the angle/arrow/dash
KBs used in the eval logs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refactx.fact_format import get_format  # noqa: E402
from utils.prep_kqa_pro import clean_text, display_names, value_to_string  # noqa: E402

KB_PATH = "/workspace/data/kqa_pro/kb.json"
FILTERS = {"FilterConcept", "FilterStr", "FilterNum", "FilterYear", "FilterDate",
           "QFilterStr", "QFilterNum", "QFilterYear", "QFilterDate"}
REL_FUNCS = {"Relate", "QueryAttr", "QueryRelation", "QueryAttrQualifier", "QueryRelationQualifier",
             "FilterStr", "FilterNum", "FilterYear", "FilterDate", "SelectBetween", "SelectAmong",
             "VerifyStr", "VerifyNum", "VerifyYear", "VerifyDate", "QueryAttrUnderCondition"}


class KB:
    def __init__(self, path=KB_PATH):
        kb = json.load(open(path))
        self.kb = kb
        self.ent = kb["entities"]
        self.labels, _ = display_names(kb, "qid")
        self.qid_of = {v: k for k, v in self.labels.items()}
        self.by_name = defaultdict(set)
        for section in ("entities", "concepts"):
            for qid, info in kb[section].items():
                self.by_name[clean_text(info.get("name", ""))].add(qid)
        self.concept_by_name = defaultdict(set)
        for qid, info in kb["concepts"].items():
            self.concept_by_name[clean_text(info["name"])].add(qid)
        self._anc = {}

    def ancestors(self, qid):
        """Concepts an entity belongs to, transitively (KQA FilterConcept semantics)."""
        if qid in self._anc:
            return self._anc[qid]
        out, todo = set(), list(self.ent.get(qid, self.kb["concepts"].get(qid, {})).get("instanceOf", []))
        while todo:
            c = todo.pop()
            if c in out:
                continue
            out.add(c)
            todo.extend(self.kb["concepts"].get(c, {}).get("instanceOf", []))
        self._anc[qid] = out
        return out

    def attr_values(self, qid, key):
        info = self.ent.get(qid, {})
        return [a["value"] for a in info.get("attributes", []) if a.get("key") == key]

    def neighbours(self, qids, pred, direction):
        out = set()
        for q in qids:
            for r in self.ent.get(q, {}).get("relations", []):
                if r.get("predicate") == pred and r.get("direction") == direction:
                    out.add(r["object"])
        return out


def _cmp(a, b, op):
    try:
        return {"=": a == b, "!=": a != b, "<": a < b, ">": a > b}[op]
    except (KeyError, TypeError):
        return False


def _num(text):
    m = re.match(r"-?\d+(\.\d+)?", str(text).strip())
    return float(m.group()) if m else None


def apply_filter(kb: KB, qids, step):
    f, inp = step["function"], step["inputs"]
    if f.startswith("QFilter"):
        return qids  # qualifier filters: not needed to identify the entity
    if f == "FilterConcept":
        cs = kb.concept_by_name.get(clean_text(inp[0]), set())
        return {q for q in qids if kb.ancestors(q) & cs}
    key, val = inp[0], inp[1]
    op = inp[2] if len(inp) > 2 else "="
    out = set()
    for q in qids:
        for v in kb.attr_values(q, key):
            if f == "FilterStr":
                ok = value_to_string(v) == clean_text(val)
            elif f == "FilterNum":
                ok = _cmp(_num(v.get("value")), _num(val), op)
            elif f == "FilterYear":
                ok = _cmp(_num(str(v.get("value"))[:4]), _num(val), op)
            else:  # FilterDate
                ok = _cmp(value_to_string(v), val.replace("/", "-") if "/" in val else val, op)
            if ok:
                out.add(q)
                break
    return out


def gold(kb: KB, program):
    """``anchors``: list of dicts (name, gold qids, homonyms) per Find chain;
    ``literal``: FindAll chains; ``relations``: relation names used."""
    consumers = defaultdict(list)
    for i, st in enumerate(program):
        for d in st["dependencies"]:
            consumers[d].append(i)
    # execute the entity-set part of the program
    sets = {}
    for i, st in enumerate(program):
        f, deps = st["function"], st["dependencies"]
        if f == "Find":
            sets[i] = {q for q in kb.by_name.get(clean_text(st["inputs"][0]), set()) if q in kb.ent}
        elif f == "FindAll":
            sets[i] = set(kb.ent)
        elif f in FILTERS and deps and deps[0] in sets:
            sets[i] = apply_filter(kb, sets[deps[0]], st)
        elif f == "Relate" and deps and deps[0] in sets and len(sets[deps[0]]) < 2000:
            sets[i] = kb.neighbours(sets[deps[0]], st["inputs"][0], st["inputs"][1])
        elif f == "And" and len(deps) == 2 and all(d in sets for d in deps):
            sets[i] = sets[deps[0]] & sets[deps[1]]
        elif f == "Or" and len(deps) == 2 and all(d in sets for d in deps):
            sets[i] = sets[deps[0]] | sets[deps[1]]

    def resolved(i):
        """Entity set of step i after the filters / And / Or that narrow it."""
        cur, j = sets[i], i
        while len(consumers[j]) == 1:
            k = consumers[j][0]
            if program[k]["function"] not in FILTERS | {"And", "Or"} or k not in sets:
                break
            j = k
            if program[k]["function"] != "Or":
                cur = cur & sets[k] if program[k]["function"] == "And" else sets[k]
        return cur, j != i

    anchors, literal = [], []
    for i, st in enumerate(program):
        if st["function"] == "Find" and sets[i]:
            cur, narrowed = resolved(i)
            anchors.append({"name": clean_text(st["inputs"][0]), "gold": (cur & sets[i]) or sets[i],
                            "homonyms": sets[i], "filtered": narrowed})
        elif st["function"] == "FindAll":
            cur, _ = resolved(i)
            if 0 < len(cur) <= 5:
                literal.append({"gold": cur})
    rels = set()
    for st in program:
        if st["function"] in REL_FUNCS and st["inputs"]:
            rels.add(clean_text(st["inputs"][0]))
    return anchors, literal, rels


def _norm_rel(r):
    r = clean_text(r)
    m = re.match(r"^is (.*) of$", r)
    return m.group(1) if m else r


def _nodes(fmt, label):
    """Entity labels inside a node (statement nodes contain subject and object)."""
    label = label.strip()
    if fmt.name == "angle" and " | " in label:
        parts = label.split(" | ")
        return [parts[0], parts[-1]]
    if hasattr(fmt, "statement_parts") and fmt.is_statement(label):
        inner = fmt.statement_parts(label)
        return [inner[0], inner[2]] if inner else []
    if fmt.name != "angle" and fmt.is_statement(label):
        inner = fmt.parse(label[1:-1] + " .")
        return [inner[0], inner[2]] if inner else []
    return [label]


def trace_facts(fmt, triples):
    out = []
    for t in triples or []:
        p = fmt.parse(t.strip())
        if p:
            out.append((p[0], p[1], p[2]))
    return out


def score(kb: KB, fmt, row):
    anchors, literal, rels = gold(kb, row["input_sample"]["program"])
    facts = trace_facts(fmt, row.get("triples"))
    touched, links = set(), []
    for s, r, o in facts:
        qs = {kb.qid_of.get(x) for n in (s, o) for x in _nodes(fmt, n)} - {None}
        touched |= qs
        links.append((qs, _norm_rel(r)))
    res = {"id": row["input_sample"]["id"], "correct": row["evaluation"]["correct"],
           "dont_know": row["evaluation"].get("dont_know", 0), "n_facts": len(facts),
           "ent_calls": (row.get("full_prediction") or "").count("<ent>"),
           "has_find": bool(anchors), "ambiguous": any(len(a["homonyms"]) > 1 for a in anchors)}
    if anchors:
        hit = [bool(a["gold"] & touched) for a in anchors]
        amb = [h for a, h in zip(anchors, hit) if len(a["homonyms"]) > 1]
        # ambiguous names must resolve to the gold homonym; otherwise one question entity found
        res["s1"] = all(amb) if amb else any(hit)
        res["wrong_homonym"] = any(not h and (a["homonyms"] - a["gold"]) & touched
                                   for a, h in zip(anchors, hit))
        gold_q = set().union(*(a["gold"] for a in anchors))
        res["s2"] = any(qs & gold_q and r in rels for qs, r in links)
        res["ambig_names"] = [a["name"] for a in anchors if len(a["homonyms"]) > 1]
        res["ent_names"] = re.findall(r"<ent>\s*([^\n<]+)", row.get("full_prediction") or "")
    elif literal:
        gold_q = set().union(*(a["gold"] for a in literal))
        res["s1"] = bool(gold_q & touched)
        res["s2"] = any(qs & gold_q and r in rels for qs, r in links)
    # answer fact: the answer is a value the KB holds (not yes/no, a count or a
    # relation name) and appears in a retrieved fact
    funcs = {st["function"] for st in row["input_sample"]["program"]}
    answer = str(row["input_sample"].get("answer", "")).strip().lower()
    if answer and answer not in ("yes", "no") and not funcs & {"Count", "QueryRelation"}:
        values = {re.sub(r"\s*\(Q\d+\)$", "", x).strip().lower() for f in facts for x in (f[0], f[2])}
        res["af"] = any(v == answer or v.startswith(answer + " ") for v in values)
    return res


def load(path):
    rows, fmt = [], "angle"
    for line in open(path):
        d = json.loads(line)
        if "input_sample" in d:
            rows.append(d)
        elif "fact_format" in d:
            fmt = d.get("fact_format") or "angle"
    return rows, fmt


def summarize(name, res):
    def pct(xs):
        xs = list(xs)
        return f"{100 * sum(xs) / len(xs):5.1f}" if xs else "  -  "

    def row(sub, tag):
        s1 = [r for r in sub if r.get("s1")]
        s12 = [r for r in s1 if r.get("s2")]
        return (f"  {tag:<10} n={len(sub):3d} acc={pct(r['correct'] for r in sub)}"
                f" | S1 ent={pct(r.get('s1', False) for r in sub)}"
                f" wrongHom={pct(r.get('wrong_homonym', False) for r in sub)}"
                f" | S2|S1={pct(r.get('s2', False) for r in s1)}"
                f" | acc|S1S2={pct(r['correct'] for r in s12)}"
                f" acc|notS1={pct(r['correct'] for r in sub if not r.get('s1'))}"
                f" | AF|S1S2={pct(r['af'] for r in s12 if 'af' in r)}"
                f" acc|AF={pct(r['correct'] for r in sub if r.get('af'))}"
                f" acc|notAF={pct(r['correct'] for r in sub if r.get('af') is False)}"
                f" | ent-used={pct(r['ent_calls'] > 0 for r in sub)}")

    find = [r for r in res if r["has_find"]]
    print(name)
    print(row(res, "all"))
    print(row(find, "find"))
    print(row([r for r in find if r["ambiguous"]], "ambiguous"))
    print(row([r for r in find if not r["ambiguous"]], "unique"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--fact-format", default=None, help="override the format read from the log header")
    ap.add_argument("--dump", default=None, help="write per-question stage results (jsonl)")
    args = ap.parse_args()
    kb = KB()
    dump = open(args.dump, "w") if args.dump else None
    for path in args.outs:
        rows, fmt_name = load(path)
        fmt = get_format(args.fact_format or fmt_name)
        res = [score(kb, fmt, r) for r in rows]
        summarize(f"{path} [{fmt.name}]", res)
        if dump:
            for r in res:
                dump.write(json.dumps({"run": path, **r}, default=list) + "\n")


if __name__ == "__main__":
    main()
