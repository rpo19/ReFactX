"""Convert a verbalized KB dump from the angle to the arrow (or dash) fact format.

    <S> <r> <O> .                  ->  S -> r -> O .
    <S | r | O> <q> <v> .          ->  (S -> r -> O) -> q -> v .

Names are escaped with :meth:`refactx.fact_format.ArrowFormat.escape_name`
(arrows inside names, unbalanced parentheses). Lines that do not parse are
counted and skipped. Input and output may be plain, ``.gz`` or ``.bz2``.

Example::

    python -m utils.convert_fact_format \
        /workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz \
        /workspace/data/kqa_pro/arrow/kqa_pro_triples_arrow.txt.gz
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import io
import os
import re

from refactx.fact_format import get_format

ANGLE = re.compile(r"^<(.*?)> <(.*?)> <(.*)> \.$")


def open_any(path, mode):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    if str(path).endswith(".bz2"):
        if "r" in mode:
            try:
                import indexed_bzip2
                raw = indexed_bzip2.open(str(path), parallelization=os.cpu_count() or 4)
                return io.TextIOWrapper(io.BufferedReader(raw, 1 << 22), encoding="utf-8")
            except ImportError:
                pass
        return bz2.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def convert_line(line, arrow=get_format("arrow"), statements=True):
    m = ANGLE.match(line.rstrip("\n"))
    if not m:
        return None
    s, r, o = m.groups()
    esc = arrow.escape_name
    if statements and " | " in s:
        parts = s.split(" | ")
        if len(parts) != 3:
            return None
        subject = arrow.statement(*(esc(p) for p in parts))
    else:
        subject = esc(s)
    return arrow.render(subject, esc(r), esc(o))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--format", choices=["arrow", "dash", "tick"], default="arrow")
    parser.add_argument("--no-statements", action="store_true",
                        help="the dump has no statement nodes (Wikidata): keep ' | ' inside names")
    args = parser.parse_args()
    if os.path.dirname(args.output):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
    written = skipped = 0
    with open_any(args.source, "r") as src, open_any(args.output, "w") as dst:
        for i, line in enumerate(src):
            if args.limit and i >= args.limit:
                break
            out = convert_line(line, get_format(args.format), statements=not args.no_statements)
            if out is None:
                skipped += 1
                continue
            dst.write(out + "\n")
            written += 1
            if written % 50_000_000 == 0:
                print(f"{written:,} lines", flush=True)
    print(f"wrote {written:,} facts to {args.output}, skipped {skipped:,}")


if __name__ == "__main__":
    main()
