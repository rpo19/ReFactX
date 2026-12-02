"""One pass over a verbalized KB dump: relation and entity-naming statistics.

Writes, in ``--out-dir``:

* ``relations.tsv``: relation, facts, objects that are bare ids, objects that
  carry an ``(m/...)`` suffix.
* ``subjects.tsv``: one row per subject: name, naming category, number of
  facts, notable type (empty when missing).
* ``summary.json``: totals per naming category (subjects and facts).

Naming categories: ``title`` (plain name), ``title_mid`` (``Name (m/...)``),
``bare_mid`` (``m/...``), ``g_id`` (``g....``), ``other`` (unparsable).

Example::

    python -m utils.kb_stats /workspace/data/ReFactX_data/ReFactX_freebase_facts.bz2 \
        --out-dir logs/kbstats/freebase
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from collections import Counter

LINE = re.compile(r"^<(.*?)> <(.*?)> <(.*)> \.$")
BARE = re.compile(r"^(m/[0-9a-z_]+|g\.[0-9a-z_]+)$")
MID_SUFFIX = re.compile(r" \(m/[0-9a-z_]+\)$")


def category(name: str) -> str:
    if name.startswith("m/") and BARE.match(name):
        return "bare_mid"
    if name.startswith("g.") and BARE.match(name):
        return "g_id"
    if MID_SUFFIX.search(name):
        return "title_mid"
    return "title"


def open_text(path: str, threads: int):
    if path.endswith(".bz2"):
        import indexed_bzip2
        raw = indexed_bzip2.open(path, parallelization=threads)
        return io.TextIOWrapper(io.BufferedReader(raw, 1 << 22), encoding="utf-8")
    return open(path, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rel_facts, rel_bare, rel_mid = Counter(), Counter(), Counter()
    cat_subjects, cat_facts = Counter(), Counter()
    bad = 0
    started = time.time()
    subjects = open(os.path.join(args.out_dir, "subjects.tsv"), "w")
    current, n_facts, notable = None, 0, ""

    def flush():
        if current is not None:
            cat = category(current)
            cat_subjects[cat] += 1
            cat_facts[cat] += n_facts
            subjects.write(f"{current}\t{cat}\t{n_facts}\t{notable}\n")

    with open_text(args.dump, args.threads) as source:
        for i, line in enumerate(source):
            if args.limit and i >= args.limit:
                break
            match = LINE.match(line.rstrip("\n"))
            if not match:
                bad += 1
                continue
            subject, relation, obj = match.groups()
            if subject != current:
                flush()
                current, n_facts, notable = subject, 0, ""
            n_facts += 1
            rel_facts[relation] += 1
            if BARE.match(obj):
                rel_bare[relation] += 1
            elif MID_SUFFIX.search(obj):
                rel_mid[relation] += 1
            if relation == "notable types" and not notable:
                notable = obj
            if (i + 1) % 20_000_000 == 0:
                print(f"{i + 1:,} lines, {time.time() - started:.0f}s", flush=True)
        flush()
    subjects.close()

    with open(os.path.join(args.out_dir, "relations.tsv"), "w") as out:
        out.write("relation\tfacts\tbare_id_objects\tmid_suffix_objects\n")
        for relation, count in rel_facts.most_common():
            out.write(f"{relation}\t{count}\t{rel_bare[relation]}\t{rel_mid[relation]}\n")
    summary = {"lines": i + 1, "unparsable": bad,
               "subjects_by_category": dict(cat_subjects),
               "facts_by_category": dict(cat_facts),
               "seconds": round(time.time() - started)}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as out:
        json.dump(summary, out, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
