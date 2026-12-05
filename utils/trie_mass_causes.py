"""Classify the tokens the trie forces (low kept mass) by likely cause.

Separates format problems we can fix (label suffixes, relation names, literal
nodes, end markers) from the legitimate surprise of a retrieved object.

  python utils/trie_mass_causes.py logs/trie_mass/<exp>.jsonl [--threshold 0.1] [--examples 3]
"""
import collections
import json
import re

import click

LITERAL_RELS = {"is title of", "is name in native language of", "is official name of",
                "is native label of", "is birth name of", "is family name of", "is given name of"}
PREPS = r"(on|by|after|in|of|for|to|from|with|at|as|into|about)"
BAD_INVERSE = re.compile(rf"^is .* {PREPS} of$")
CLOSERS = {">", ")>", " >"}


def components(fact):
    """Split ' <S> <r> <O> .' into [S, r, O] (best effort)."""
    return re.findall(r"<([^<>]*)>", fact)


def cause(tok, fact, prefix_tokens):
    comps = components(fact)
    rel = comps[1] if len(comps) > 1 else ""
    obj = comps[2] if len(comps) > 2 else ""
    seg = tok["seg"]
    wanted_close = tok["top1"] in CLOSERS or tok["top1"].startswith(">")
    if seg == 0:
        return "subject: model wanted to close (label longer than expected)" if wanted_close else "subject"
    if seg == 1:
        if rel in LITERAL_RELS:
            return "relation: literal-node subject (title/name)"
        if BAD_INVERSE.match(rel):
            return "relation: ungrammatical inverse name (… prep of)"
        if rel.startswith("is ") and rel.endswith(" of"):
            return "relation: other inverse"
        return "relation: forward"
    # object
    obj_text = "".join(t["tok"] for t in prefix_tokens if t["seg"] == 2)
    if re.search(r"\(Q\d*$", obj_text + tok["tok"]) or (tok["tok"].strip() == "(" and re.search(r"\(Q\d+\)$", obj)):
        return "object: QID suffix (Q…)"
    if re.search(r"\(Q\d+$", obj_text):
        return "object: QID suffix (Q…)"
    if wanted_close:
        return "object: model wanted to close (label longer than expected)"
    if tok["tok"] in CLOSERS:
        return "object: forced to close (model wanted a longer value)"
    if re.match(r"^\s*<?\d", obj):
        return "object: numeric/date value"
    return "object: entity value"


@click.command()
@click.argument("paths", nargs=-1, required=True)
@click.option("--threshold", default=0.1)
@click.option("--examples", default=0)
def main(paths, threshold, examples):
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        counts = collections.Counter()
        fact_causes = collections.Counter()
        q_causes = collections.defaultdict(set)
        ex = collections.defaultdict(list)
        n_forced = n_facts = 0
        correct = {}
        for r in rows:
            c = r["correct"]
            correct[r["q"]] = bool(c.get("correct")) if isinstance(c, dict) else bool(c)
            for f in r["facts"]:
                n_facts += 1
                toks = [t for t in f["tokens"] if t["mass"] == t["mass"]]
                seen = set()
                for j, t in enumerate(toks):
                    if t["mass"] < threshold:
                        k = cause(t, f["fact"], toks[:j])
                        counts[k] += 1
                        n_forced += 1
                        seen.add(k)
                        if len(ex[k]) < examples:
                            ex[k].append(f"{f['fact'][:100]}  @ {t['tok']!r} wanted {t['top1']!r} mass {t['mass']:.3f}")
                for k in seen:
                    fact_causes[k] += 1
                    q_causes[k].add(r["q"])
        print(f"\n=== {path}: {len(rows)} questions, {n_facts} facts, {n_forced} forced tokens (mass < {threshold})")
        print(f"{'cause':58s} {'tokens':>7s} {'facts':>6s} {'%facts':>7s} {'questions':>9s} {'acc':>6s}")
        for k, v in counts.most_common():
            qs = q_causes[k]
            acc = sum(correct[q] for q in qs) / len(qs)
            print(f"{k:58s} {v:7d} {fact_causes[k]:6d} {100 * fact_causes[k] / n_facts:6.1f}% {len(qs):9d} {100 * acc:5.1f}%")
            for e in ex[k]:
                print(f"      {e}")


if __name__ == "__main__":
    main()
