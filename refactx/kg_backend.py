"""Graph backends for :class:`refactx.graph_span.GraphSpanGeneration`.

The decoder needs five lookups; relations and objects are read at decode time,
so the KB is never verbalized into a token trie (only entity names are indexed):

    names()                  labels that can start a span (entities, concepts, literals)
    relations(s)             [(relation, "-->" | "<--")]  outgoing, and incoming for inverse relations
    objects(s, r, d)         objects of (s, r) in direction d
    qualifiers(s, r, o)      {qualifier: [values]} of the fact s -r-> o
    homonyms(name)           titles "name (Qid)" of the entities sharing a name

:class:`InMemoryKG` reads a verbalized triple file (tests, verification);
:class:`Neo4jKQA` reads the ``(:KQA2 {label})-[:F {p}]->`` graph of
``utils/build_kqa_neo4j_v2.py``.  Both apply the same inverse rule
(:func:`refactx.rules.select_inverse`), so they serve the same facts as the trie.
"""
from __future__ import annotations

import collections
import gzip
import re
from functools import lru_cache

FWD, INV = "-->", "<--"
QID = re.compile(r"^(.*) \(Q\d+\)$")


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def base_name(title):
    m = QID.match(title)
    return m.group(1) if m else None


class InMemoryKG:
    """Graph from angle-format lines ``<S> <r> <O> .`` (statement subjects ``<S | r | O>``)."""

    def __init__(self, lines, inverse_relations=()):
        self.out = collections.defaultdict(lambda: collections.defaultdict(list))
        self.inc = collections.defaultdict(lambda: collections.defaultdict(list))
        self.quals = collections.defaultdict(lambda: collections.defaultdict(list))
        self.kinds = {}
        self.inverse = set(inverse_relations)
        pat = re.compile(r"^<(.*?)> <(.*?)> <(.*)> \.$")
        for line in lines:
            m = pat.match(line.strip())
            if not m:
                continue
            s, r, o = m.groups()
            if " | " in s:
                parts = s.split(" | ")
                if len(parts) == 3:
                    self.quals[tuple(parts)][r].append(o)
                continue
            self.out[s][r].append(o)
            self.inc[o][r].append(s)
            self.kinds.setdefault(s, "entity")
            self.kinds.setdefault(o, "literal")
        self.by_name = collections.defaultdict(list)
        for label in self.kinds:
            b = base_name(label)
            if b:
                self.by_name[b].append(label)

    @classmethod
    def from_file(cls, path, inverse_relations=()):
        with _open(path) as fh:
            return cls(fh, inverse_relations)

    def names(self):
        return list(self.kinds)

    def relations(self, s):
        rels = [(r, FWD) for r in self.out.get(s, {})]
        rels += [(r, INV) for r in self.inc.get(s, {}) if r in self.inverse]
        return rels

    def objects(self, s, r, d):
        table = self.out if d == FWD else self.inc
        return list(table.get(s, {}).get(r, []))

    def qualifiers(self, s, r, o):
        return {q: list(v) for q, v in self.quals.get((s, r, o), {}).items()}

    def homonyms(self, name):
        return list(self.by_name.get(name, []))


class Neo4jKQA:
    """KQA Pro in Neo4j (``utils/build_kqa_neo4j_v2.py``), with cached lookups."""

    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password",
                 database="freebase-v2", node_label="KQA2", inverse_relations=()):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database, self.L = database, node_label
        self.inverse = sorted(set(inverse_relations))
        # per-instance caches (the KB is read-only during decoding)
        self.relations = lru_cache(maxsize=200_000)(self._relations)
        self.objects = lru_cache(maxsize=500_000)(self._objects)
        self.qualifiers = lru_cache(maxsize=200_000)(self._qualifiers)
        self.homonyms = lru_cache(maxsize=100_000)(self._homonyms)

    def _run(self, query, **params):
        with self.driver.session(database=self.database) as session:
            return list(session.run(query, **params))

    def names(self):
        rows = self._run(f"MATCH (n:{self.L}) WHERE n.kind <> 'statement' RETURN n.label AS l")
        return [r["l"] for r in rows]

    def _relations(self, s):
        out = self._run(f"MATCH (n:{self.L} {{label: $s}})-[f:F]->() RETURN DISTINCT f.p AS p", s=s)
        inc = self._run(f"MATCH (n:{self.L} {{label: $s}})<-[f:F]-(m) WHERE f.p IN $inv "
                        f"AND m.kind <> 'statement' RETURN DISTINCT f.p AS p", s=s, inv=self.inverse)
        return [(r["p"], FWD) for r in out] + [(r["p"], INV) for r in inc]

    def _objects(self, s, r, d):
        if d == FWD:
            q = f"MATCH (n:{self.L} {{label: $s}})-[f:F {{p: $r}}]->(m) RETURN m.label AS o"
        else:
            q = (f"MATCH (n:{self.L} {{label: $s}})<-[f:F {{p: $r}}]-(m) "
                 f"WHERE m.kind <> 'statement' RETURN m.label AS o")
        return [row["o"] for row in self._run(q, s=s, r=r)]

    def _qualifiers(self, s, r, o):
        rows = self._run(f"MATCH (n:{self.L} {{label: $st}})-[f:F]->(v) RETURN f.p AS q, v.label AS v",
                         st=f"{s} | {r} | {o}")
        out = collections.defaultdict(list)
        for row in rows:
            out[row["q"]].append(row["v"])
        return dict(out)

    def _homonyms(self, name):
        rows = self._run(f"MATCH (n:{self.L} {{name: $b}}) WHERE n.kind IN ['entity', 'concept'] "
                         f"AND n.label <> $b RETURN n.label AS l", b=name)
        return [r["l"] for r in rows if base_name(r["l"]) == name]


def kqa_inverse_relations(triples_path, rules_path, fact_format="angle"):
    """The relations the trie reads backwards (same rule as refactx.rules)."""
    from refactx.fact_format import get_format
    from refactx.rules import _read_triples, load_rules, select_inverse
    fmt = get_format(fact_format)
    rules = load_rules(rules_path)
    if "inverse" not in rules:
        return set()
    return set(select_inverse(list(_read_triples(triples_path, fmt)), rules["inverse"], fmt))
