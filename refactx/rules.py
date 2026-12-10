"""Derived relations defined by rules, served next to a base index.

The KB stays as it is: no derived fact is written to the triple file, the
pickle or Postgres. A rules file says which relations get an inverse and how
it is named; at load time the inverse view is derived in memory from the base
triples and served together with the base index by :class:`UnionIndex`.

Rule file (YAML)::

    inverse:
      name: "is {relation} of"   # <S> <r> <O> .  also answers  <O> <is r of> <S> .
      max_avg_fanin: 2.0         # invert r when facts(r) / distinct objects(r) <= this
      min_facts: 20              # ...and r has at least this many facts
      include: []                # always invert these
      exclude: ["instance of"]   # never invert these
      names: {}                  # per-relation name overrides, e.g. {"instance of": "has instance"}
      skip_name_literals: false  # drop <v> <is r of> <S> when r is name-like (its object is
                                 # often the subject's own name) and v is also an entity
                                 # name: the literal would shadow the entity
                                 # (<Carrie> <is title of> ... next to <Carrie (1976 film)>)

With ``fact_format: arrow`` the inverse reuses the relation name
(``O <- r <- S .``) and ``name``/``names`` are ignored.

Low average fan-in selects identifying relations (websites, ISNI, codes,
titles, populations): starting from the value reaches one subject or a few.
Statement nodes (``<S | r | O> <q> <v>``) are never inverted.

``<count>`` and the sentinel only use leaf counts, which :class:`UnionIndex`
sums, so both keep working over the union.
"""
from __future__ import annotations

import collections
import gzip
import re

import yaml

from refactx.fact_format import get_format
from refactx.index import DictIndex, EmptyIndexException, Index, TripleNotFoundException


class UnionIndex(Index):
    """Union of prefix tries: next tokens are merged and leaf counts summed.

    The first index is the base one and receives the lookup kwargs (the
    Postgres backend keeps its subtree cache on the decode state); the others
    are in-memory views.
    """

    def __init__(self, indexes):
        super().__init__()
        self.indexes = list(indexes)
        base = self.indexes[0]
        self.is_thread_safe = all(getattr(i, "is_thread_safe", False) for i in self.indexes)
        for attr in ("rootkey", "switch_parameter", "tokenizer_name"):
            setattr(self, attr, getattr(base, attr, None))

    def __deepcopy__(self, memo):  # read-only during decoding: share it
        return self

    def set_tokenizer(self, tokenizer):
        super().set_tokenizer(tokenizer)
        for index in self.indexes:
            index.set_tokenizer(tokenizer)

    def next_tokens(self, sequence, **kwargs):
        merged, extra, found = {}, {}, False
        for i, index in enumerate(self.indexes):
            try:
                tokens, ext = index.next_tokens(sequence, **(kwargs if i == 0 else {}))
            except (EmptyIndexException, TripleNotFoundException):
                continue
            found = True
            if i == 0:
                extra = ext
            for tok, n in tokens.items():
                merged[tok] = merged.get(tok, 0) + n
        if not found:
            raise TripleNotFoundException(sequence)
        return merged, extra

    def flush_cache(self):
        for index in self.indexes:
            flush = getattr(index, "flush_cache", None)
            if callable(flush):
                flush()


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def _read_triples(path, fmt):
    with _open(path) as fh:
        for line in fh:
            parsed = fmt.parse(line)
            if parsed and not parsed[3]:
                yield parsed[:3]


def load_rules(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def select_inverse(triples, rule, fmt=None):
    """Return {relation: inverse name} for the relations the rule inverts."""
    fmt = get_format(fmt)
    facts = collections.Counter()
    objects = collections.defaultdict(set)
    for s, r, o in triples:
        if fmt.is_statement(s):
            continue
        facts[r] += 1
        objects[r].add(o)
    max_fanin = float(rule.get("max_avg_fanin", 2.0))
    min_facts = int(rule.get("min_facts", 20))
    include, exclude = set(rule.get("include") or []), set(rule.get("exclude") or [])
    pattern, names = rule.get("name", "is {relation} of"), rule.get("names") or {}
    chosen = {}
    for r, n in facts.items():
        if r in exclude:
            continue
        if r in include or (n >= min_facts and n / len(objects[r]) <= max_fanin):
            chosen[r] = names.get(r, pattern.format(relation=r))
    return chosen


_SUFFIX = re.compile(r" \([^()]*\)$")


def name_literal_shadows(triples, fmt=None, min_self_ratio=0.2):
    """(name-like relations, entity names incl. names without their homonym suffix).

    A relation is name-like (title, name in native language, official name, ...)
    when often enough its object is the subject's own name.
    """
    fmt = get_format(fmt)
    subjects = {s for s, _, _ in triples if not fmt.is_statement(s)}
    names = subjects | {_SUFFIX.sub("", s) for s in subjects}
    facts, own = collections.Counter(), collections.Counter()
    for s, r, o in triples:
        if fmt.is_statement(s):
            continue
        facts[r] += 1
        own[r] += _SUFFIX.sub("", s) == o
    name_rels = {r for r, n in facts.items() if own[r] / n > min_self_ratio}
    return name_rels, names


def derive_inverse(triples, chosen, existing, fmt=None, skip_name_literals=False):
    """Inverse lines for the chosen relations, skipping lines already in the KB."""
    fmt = get_format(fmt)
    out = []
    literal_rels, names = name_literal_shadows(triples, fmt) if skip_name_literals else (set(), set())
    for s, r, o in triples:
        name = chosen.get(r)
        if name is None or fmt.is_statement(s):
            continue
        if r in literal_rels and o in names:
            continue
        line = fmt.render_inverse(s, r, o, name)
        if line not in existing:
            out.append(line)
    return sorted(set(out))


def build_rules_index(base_index, triples_path, rules_path, tokenizer, prefix=" ", verbose=True,
                      fact_format="angle"):
    """Wrap ``base_index`` with the relations derived by ``rules_path``.

    ``triples_path`` is the verbalized triple file the base index was built
    from (``.txt`` or ``.txt.gz``, one fact per line in ``fact_format``).
    """
    fmt = get_format(fact_format)
    prefix = getattr(fmt, "trie_prefix", prefix)
    rules = load_rules(rules_path)
    triples = list(_read_triples(triples_path, fmt))
    views = []
    if "inverse" in rules:
        chosen = select_inverse(triples, rules["inverse"], fmt)
        existing = {fmt.render(s, r, o) for s, r, o in triples}
        lines = derive_inverse(triples, chosen, existing, fmt,
                               skip_name_literals=bool(rules["inverse"].get("skip_name_literals")))
        if verbose:
            print(f"rules: {len(chosen)} inverse relations, {len(lines):,} derived facts (in memory)")
        view = DictIndex()
        view.set_tokenizer(tokenizer)
        view.verbalized_triples = [prefix + line for line in lines]
        view.tokenize_triples(batch_size=10_000, split_suffix=getattr(fmt, "END", None))
        view.clean()
        views.append(view)
        view.inverse_relations = chosen
    union = UnionIndex([base_index] + views)
    union.set_tokenizer(tokenizer)
    return union
