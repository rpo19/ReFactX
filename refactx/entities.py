"""``<ent>`` tool: list the KB entities that share a name.

The model writes ``<ent> Milan`` and a newline; the name is constrained to the
trie of entity names (bare names, no disambiguation suffix), and the system
answers with every entity carrying that name::

    <ent> Milan
    = <Milan (Q490)> city, 97 facts
    = <Milan (Q6850484)> film, 2003, 8 facts
    ...
    </ent>

The labels are the ones the fact trie uses, so the model can go on with
``<fact> <Milan (Q6850484)> <distributor> ...`` after deciding which one the
question is about.  Unlike entity cards in the prompt, the model decides when
to look a name up and reasons over the candidates itself.

``Neo4jEntityLookup`` serves names and candidates from the ``:KQA2`` graph
(``utils/build_kqa_neo4j_v2.py``); any object with ``names()`` and
``candidates(name)`` works.
"""
from __future__ import annotations

import math
import re

from refactx.generate import PatternConstrainedGeneration
from refactx.index import DictIndex


def format_candidate(c: dict) -> str:
    desc = [", ".join(c.get("types") or []) or "entity"]
    if c.get("year"):
        desc.append(str(c["year"]))
    desc.append(f"{c.get('degree', 0)} facts")
    line = f"= <{c['label']}> {', '.join(desc)}"
    if c.get("hints"):
        line += "; " + "; ".join(f"{p}: {o}" for p, o in c["hints"])
    return line


# relations that usually tell homonyms apart, most useful first
HINT_RELATIONS = (
    "occupation", "position played on team / speciality", "member of sports team", "genre",
    "director", "author", "performer", "country of origin", "country of citizenship", "country",
    "located in the administrative territorial entity", "narrative location", "producer",
    "cast member", "publication date", "date of birth", "original language of film or TV show",
)
_SKIP_RELATIONS = {"title", "instance of", "name in native language", "official website",
                   "birth name", "official name", "native label"}


WORD = re.compile(r"\w+")
STOP = set("the a an of in on at to for by with and or is was what which who when where how "
           "that this one whose has have did does".split())


def question_words(question: str | None, name: str = "") -> set[str]:
    """Content words of the question, minus the looked-up name itself."""
    if not question:
        return set()
    drop = set(WORD.findall(name.lower())) | STOP
    return {w for w in WORD.findall(question.lower()) if w not in drop}


def pick_hints(facts_by_candidate: dict[str, list[tuple[str, str]]], k: int = 3,
               qwords: set[str] | None = None):
    """Up to ``k`` (relation, object) facts per candidate: those that overlap the
    question first (``qwords``), then those no other homonym shares."""
    shared: dict[tuple[str, str], int] = {}
    for facts in facts_by_candidate.values():
        for f in set(facts):
            shared[f] = shared.get(f, 0) + 1
    rank = {r: i for i, r in enumerate(HINT_RELATIONS)}
    out = {}
    for label, facts in facts_by_candidate.items():
        def overlap(f):
            return len(set(WORD.findall(f"{f[0]} {f[1]}".lower())) & qwords) if qwords else 0
        cands = [f for f in dict.fromkeys(facts)
                 if f[0] not in _SKIP_RELATIONS and (shared[f] == 1 or overlap(f))
                 and len(f[1]) <= 40 and " | " not in f[1] and not f[1].startswith("http")]
        # facts that echo the question first (as in entity cards), then distinguishing ones
        cands.sort(key=lambda f: (-overlap(f), shared[f] > 1, rank.get(f[0], len(rank)), len(f[1])))
        picked, used = [], set()
        for p, o in cands:  # one value per relation
            if p not in used:
                picked.append((p, o))
                used.add(p)
            if len(picked) == k:
                break
        out[label] = picked
    return out


class Neo4jEntityLookup:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password",
                 database="freebase-v2", node_label="KQA2", max_candidates=8, hints=0,
                 question_aware=False):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database, self.node_label, self.max_candidates = database, node_label, max_candidates
        self.hints = hints  # distinguishing facts per candidate when a name is shared
        # entity-card mode: rank candidates and facts by overlap with the question
        self.question_aware = question_aware

    def _run(self, query, **params):
        with self.driver.session(database=self.database) as session:
            return session.run(query, **params).data()

    def names(self) -> list[str]:
        rows = self._run(f"MATCH (n:{self.node_label}) WHERE n.kind IN ['entity', 'concept'] "
                         f"RETURN DISTINCT n.name AS name")
        return [r["name"] for r in rows]

    def candidates(self, name: str) -> list[dict]:
        return self._run(
            f"MATCH (n:{self.node_label} {{name: $name}}) WHERE n.kind IN ['entity', 'concept'] "
            f"RETURN n.label AS label, n.types AS types, n.year AS year, n.degree AS degree "
            f"ORDER BY n.degree DESC", name=name)

    def answer(self, name: str, question: str | None = None) -> str:
        """Candidate list for ``name``.  With ``question`` (entity-card mode) the
        candidates whose facts overlap the question come first, and so do those
        facts in each line."""
        cands = self.candidates(name)
        if not cands:
            return "= <no entity with this name>"
        total = len(cands)
        qwords = question_words(question, name)
        if self.hints and total > 1:
            pool = cands if qwords else cands[:self.max_candidates]
            pool = pool[:50]
            rows = self._run(
                f"MATCH (n:{self.node_label})-[f:F]->(m) WHERE n.label IN $labels "
                f"RETURN n.label AS label, f.p AS p, m.label AS o", labels=[c["label"] for c in pool])
            facts: dict[str, list] = {c["label"]: [] for c in pool}
            for r in rows:
                facts[r["label"]].append((r["p"], r["o"]))
            if qwords:
                def hits(c):
                    return max((len(set(WORD.findall(f"{p} {o}".lower())) & qwords)
                                for p, o in facts[c["label"]]), default=0)
                pool = sorted(pool, key=lambda c: (hits(c), c.get("degree") or 0), reverse=True)
            cands = pool[:self.max_candidates]
            hints = pick_hints({c["label"]: facts[c["label"]] for c in cands}, self.hints, qwords)
            cands = [{**c, "hints": hints.get(c["label"])} for c in cands]
        else:
            cands = cands[:self.max_candidates]
        lines = [format_candidate(c) for c in cands]
        if total > len(cands):
            lines.append(f"= ... {total - len(cands)} more with this name")
        return "\n".join(lines)


def build_name_index(names, tokenizer, prefix=" ", terminator="\n") -> DictIndex:
    index = DictIndex()
    for name in names:
        index.add(tokenizer.encode(f"{prefix}{name}{terminator}", add_special_tokens=False))
    return index


class EntityLookupGeneration(PatternConstrainedGeneration):
    """Collect a name under the name trie, then force the candidate list."""

    def __init__(self, state, tokenizer, start_idx, name_index, lookup, eot="</ent>\n"):
        super().__init__(state, tokenizer, start_idx)
        self.name_index = name_index
        self.lookup = lookup
        self.eot = eot
        self.emit: list[int] | None = None
        self.calls: list[str] = []

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__ = dict(self.__dict__)
        clone.emit = list(self.emit) if self.emit is not None else None
        clone.calls = list(self.calls)
        return clone

    def _tok(self):
        return getattr(self.tokenizer, "tokenizer", self.tokenizer)

    def _cache(self):
        """Names already looked up in this answer (per state), as a trie."""
        cache = getattr(self.state, "ent_cache", None)
        if cache is None:
            cache = DictIndex()
            setattr(self.state, "ent_cache", cache)
        return cache

    def _question(self):
        """Last user turn of the prompt (ChatML), for entity-card ranking."""
        ids = getattr(self.state, "input_ids", None) or []
        turns = self._tok().decode(ids).split("<|im_start|>user\n")
        return turns[-1].split("<|im_end|>")[0] if len(turns) > 1 else None

    def constrain(self, sequence, mask, mask_idx):
        if self.emit is None:
            try:
                possible, _ = self.name_index.next_tokens(list(sequence))
            except Exception:
                possible = {}
            # as for <fact>: names already looked up are removed from the trie,
            # so the model cannot repeat a lookup (same leaf-count subtraction)
            cache = self._cache()
            if possible and cache.tree[0]:
                try:
                    visited, _ = cache.next_tokens(list(sequence))
                    cache.subtract_tokens(possible, visited)
                except Exception:
                    pass
            possible = [t for t in possible if 0 <= t < mask.shape[-1]]
            if possible:
                mask[mask_idx, possible] = 0
                return
            name = self._tok().decode(list(sequence)).strip()
            self.calls.append(name)
            self.state.tool_calls += 1
            cache.add(list(sequence), new_leaf=True)
            question = self._question() if getattr(self.lookup, "question_aware", False) else None
            answer = self.lookup.answer(name, question=question) if question else self.lookup.answer(name)
            self.emit = self._tok().encode(answer + "\n" + self.eot, add_special_tokens=False)
        mask[mask_idx, :] = -math.inf
        if self.emit:
            mask[mask_idx, self.emit.pop(0)] = 0
        if not self.emit:
            self.done = True
