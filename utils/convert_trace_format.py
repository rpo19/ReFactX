"""Convert SFT traces from the angle to the arrow fact format.

Rewrites, in ``full_prediction``:

* ``<fact> <S> <r> <O> . </fact>``          -> ``<fact> S -> r -> O . </fact>``
* ``<fact> <S | r | O> <q> <v> . </fact>``  -> ``<fact> (S -> r -> O) -> q -> v . </fact>``
* ``<fact> <O> <is r of> <S> . </fact>``    -> ``<fact> O <- r <- S . </fact>`` (inverse relations
  listed by the rules file, when ``--inverse-triples`` and ``--inverse-rules`` are given)
* ``<count> <S> <r>``                        -> ``<count> S -> r``
* ``<no further records>``                   -> ``no further records``

and swaps the system prompt (``--angle-prompt`` -> ``--arrow-prompt``) inside the
rendered ``prompt``. Rows whose prompt does not contain the angle system prompt
are counted and left unchanged in the prompt (the trace is still converted).

Example::

    python -m utils.convert_trace_format logs/fam/mixv3_chatml_nothink.jsonl \
        logs/fam/mixv3_chatml_nothink_arrow.jsonl \
        --inverse-triples /workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz \
        --inverse-rules configs/rules/kqa_inverse.yaml
"""
from __future__ import annotations

import argparse
import json
import re

import yaml

from refactx.fact_format import SENTINEL_WORDS, get_format

ARROW = get_format("arrow")  # target format; main() switches it with --format
GROUP = re.compile(r"<([^<>\n]*)>")
FACT_BLOCK = re.compile(r"<fact>(.*?)</fact>", re.S)
COUNT_LINE = re.compile(r"<count>((?:\s*<[^<>\n]*>){1,2})")


def system_content(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)[0]["content"]


def node(name):
    name = name.strip()
    if name == SENTINEL_WORDS:
        return SENTINEL_WORDS
    parts = name.split(" | ")
    if len(parts) == 3:
        return ARROW.statement(*(ARROW.escape_name(p) for p in parts))
    return ARROW.escape_name(name)


class Converter:
    def __init__(self, inverse_names=None):
        # {"is r of": "r"} for the relations the rules file inverts.
        self.inverse = {v: k for k, v in (inverse_names or {}).items()}
        self.stats = {"facts": 0, "counts": 0, "inverse": 0, "unparsed_facts": 0}

    def _join(self, groups):
        """Arrow/dash text for 1-3 angle groups (subject, relation, object).

        dash: ``S - r -> O`` / ``S - r <- O``; a count (2 groups) keeps the
        direction, ``S - r ->``.
        """
        nodes = [node(g) for g in groups]
        sep = " -> "
        if len(groups) >= 2 and groups[1].strip() in self.inverse:
            nodes[1] = ARROW.escape_name(self.inverse[groups[1].strip()])
            sep = " <- "
            self.stats["inverse"] += 1
        if ARROW.name == "dash" and len(nodes) >= 2:
            return f"{nodes[0]} - {nodes[1]}{sep.rstrip()}" + (f" {nodes[2]}" if len(nodes) == 3 else "")
        return sep.join(nodes)

    def fact(self, match):
        inner = match.group(1)
        groups = GROUP.findall(inner)
        if not groups or len(groups) > 3:
            self.stats["unparsed_facts"] += 1
            return match.group(0)
        self.stats["facts"] += 1
        text = self._join(groups)
        if len(groups) == 1 and groups[0].strip() == SENTINEL_WORDS:
            text = SENTINEL_WORDS
        return f"<fact> {text} . </fact>"

    def count(self, match):
        groups = GROUP.findall(match.group(1))
        self.stats["counts"] += 1
        return "<count> " + self._join(groups)

    def convert(self, text):
        text = FACT_BLOCK.sub(self.fact, text)
        text = COUNT_LINE.sub(self.count, text)
        return text.replace(f"<{SENTINEL_WORDS}>", SENTINEL_WORDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--angle-prompt", default="prompts/prompt_compact.yaml")
    parser.add_argument("--arrow-prompt", default="prompts/prompt_compact_arrow.yaml")
    parser.add_argument("--inverse-triples", default=None)
    parser.add_argument("--inverse-rules", default=None)
    parser.add_argument("--format", choices=["arrow", "dash"], default="arrow")
    args = parser.parse_args()
    global ARROW
    ARROW = get_format(args.format)

    names = None
    if args.inverse_triples and args.inverse_rules:
        from refactx.rules import _read_triples, load_rules, select_inverse
        triples = list(_read_triples(args.inverse_triples, get_format("angle")))
        names = select_inverse(triples, load_rules(args.inverse_rules)["inverse"], "angle")
    converter = Converter(names)
    angle_system, arrow_system = system_content(args.angle_prompt), system_content(args.arrow_prompt)
    rows = prompts_swapped = 0
    with open(args.source, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            row["full_prediction"] = converter.convert(row["full_prediction"])
            if angle_system in row.get("prompt", ""):
                row["prompt"] = row["prompt"].replace(angle_system, arrow_system)
                prompts_swapped += 1
            row["fact_format"] = args.format
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    print(f"{rows} rows, {prompts_swapped} prompts swapped, {converter.stats}")


if __name__ == "__main__":
    main()
