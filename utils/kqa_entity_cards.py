"""Append entity cards to KQA questions: the homonyms of each mention, so the
model sees the ambiguity before it writes a label.

For every KB name found in the question (longest match first) that more than
one entity shares, list the candidates with their label (as in the trie), type,
and the facts that overlap the question most.

  python utils/kqa_entity_cards.py --triples <kqa triples .txt.gz> \
      --data configs/samples/kqapro_val_100_seed42.jsonl --out <out.jsonl>
"""
import collections
import gzip
import json
import re

import click

SUFFIX = re.compile(r"^(.*) \(([^()]*)\)$")
LINE = re.compile(r"^<(.*?)> <(.*?)> <(.*)> \.$")
WORD = re.compile(r"\w+")
STOP = set("the a an of in on at to for by with and or is was what which who when where how "
           "that this one whose has have did does".split())


def bare(label):
    m = SUFFIX.match(label)
    return m.group(1) if m else label


def load(triples):
    facts = collections.defaultdict(list)
    for line in gzip.open(triples, "rt", encoding="utf-8"):
        m = LINE.match(line.strip())
        if m and " | " not in m.group(1):
            facts[m.group(1)].append((m.group(2), m.group(3)))
    by_name = collections.defaultdict(list)
    for label in facts:
        by_name[bare(label)].append(label)
    return facts, by_name


def mentions(question, by_name, max_len=8):
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", question)]
    found, used = [], set()
    for n in range(min(max_len, len(toks)), 0, -1):
        for i in range(len(toks) - n + 1):
            if any(j in used for j in range(i, i + n)):
                continue
            span = question[toks[i][0]:toks[i + n - 1][1]].strip(" ?,.;:!\"'()")
            if span in by_name and len(by_name[span]) > 1 and span.lower() not in STOP and len(span) > 2:
                found.append(span)
                used.update(range(i, i + n))
    return found


def card(label, facts, qwords, k):
    fs = facts[label]
    types = [o for r, o in fs if r == "instance of"]

    def score(f):
        return len(set(WORD.findall(f"{f[0]} {f[1]}".lower())) & qwords)
    rest = sorted((f for f in fs if f[0] != "instance of"), key=score, reverse=True)[:k]
    body = "; ".join(f"{r}: {o}" for r, o in rest)
    return f"- <{label}> ({', '.join(types[:2]) or 'entity'}; {len(fs)} facts) {body}"


@click.command()
@click.option("--triples", required=True)
@click.option("--data", required=True)
@click.option("--out", required=True)
@click.option("--max-candidates", default=6)
@click.option("--facts-per-card", default=3)
def main(triples, data, out, max_candidates, facts_per_card):
    facts, by_name = load(triples)
    n_cards = 0
    with open(out, "w") as fout:
        for line in open(data):
            row = json.loads(line)
            q = row["question"]
            qwords = {w for w in WORD.findall(q.lower()) if w not in STOP}
            blocks = []
            for name in mentions(q, by_name):
                def rank(lab):
                    hits = max((len(set(WORD.findall(f"{r} {o}".lower())) & qwords)
                                for r, o in facts[lab]), default=0)
                    return (hits, len(facts[lab]))
                cands = sorted(by_name[name], key=rank, reverse=True)
                lines = [card(lab, facts, qwords, facts_per_card) for lab in cands[:max_candidates]]
                more = f"\n  (+{len(cands) - max_candidates} more)" if len(cands) > max_candidates else ""
                blocks.append(f'"{name}" can be:\n' + "\n".join(lines) + more)
            if blocks:
                n_cards += 1
                row["question"] = q + "\n\nEntities with this name in the knowledge base:\n" + "\n".join(blocks)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    click.echo(f"questions with cards: {n_cards}")


if __name__ == "__main__":
    main()
