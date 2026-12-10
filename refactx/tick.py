"""One-line code spans as the single KB access syntax (``fact_format: tick``).

A backtick opens a span; what follows is constrained by the KB::

    `Titanic (Q44578)`                                   an entity (a verified reference)
    `Titanic (Q1197729) | Titanic (Q44578) | Titanic (no further records)`
                                                         the titles of one name, no repetition
    `Titanic (Q44578) -- director --> James Cameron (Q42574)`        a fact
    `James Cameron (Q42574) -- director <-- Titanic (Q44578)`        the inverse view
    `Titanic (Q44578) -- instance of --> film ; duration --> 194 minute`   RDF ``;`` / ``,``
    `Dublin -- population --> 553165 @ point in time --> 2016-04-24`   a qualifier
    `Donald Trump (Q22686) -- residence --> # 4`         a count (the number is written by the system)

After a complete title the model chooses: ``"`"`` (reference), `` |`` (list
mode, only for titles with an id, i.e. names with homonyms) or `` --`` (fact
mode, see :class:`refactx.generate.FactGeneration` with ``abbrev``).  Right
after the arrow `` #`` asks for the number of objects.

List mode works as ``<ent>`` (:class:`refactx.entities.EntityListGeneration`):
one name per list, titles already listed in the answer cannot be listed again,
and writing the name once every homonym is listed gives
``Name (no further records)`` and closes the span.  References are not
recorded, so a title can be mentioned again in the reasoning.
"""
from __future__ import annotations

import math
import re

from refactx.generate import FactGeneration, PatternConstrainedGeneration
from refactx.index import DictIndex

QID_END = re.compile(r" \(Q\d+\)$")


def tick_trigger_ids(tokenizer):
    """Token ids that end with one opening backtick (`` ` ``, ``(`` + backtick, ...)."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    out = set()
    for i in range(len(tok)):
        text = tok.decode([i])
        if re.fullmatch(r"[\s(\[{:,;]*`", text):
            out.add(i)
    return out


def tick_free_block_ids(tokenizer):
    """Tokens with a backtick that do not open a span (``), ``` , `( , `, ...):
    blocked in free text, so every span starts on a trigger token."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    triggers = tick_trigger_ids(tokenizer)
    return {i for i in range(len(tok)) if "`" in tok.decode([i]) and i not in triggers}


def tick_label_index(triples_path, tokenizer):
    """Titles (fact subjects that are not statements) as a trie of `` Title |``."""
    import gzip

    from refactx.entities import build_name_index
    from refactx.fact_format import get_format
    fmt = get_format("tick")
    opener = gzip.open if str(triples_path).endswith(".gz") else open
    labels = set()
    with opener(triples_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            p = fmt.parse(line)
            if p and not p[3] and not fmt.is_statement(p[0]):
                labels.add(p[0])
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    return build_name_index(sorted(labels), tok, prefix=" ", terminator=" |"), labels


def tick_qualifier_index(triples_path, tokenizer):
    """Trie of the qualifier lines only, to subtract them from counts."""
    import gzip
    opener = gzip.open if str(triples_path).endswith(".gz") else open
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    index = DictIndex()
    with opener(triples_path, "rt", encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh if " @ " in line]
    end = tok.encode("`", add_special_tokens=False)
    bodies = [line[:-1] if line.endswith("`") else line for line in lines]
    for i in range(0, len(bodies), 10_000):
        for ids in tok(bodies[i:i + 10_000], add_special_tokens=False)["input_ids"]:
            index.add(ids + end, new_leaf=True)
    return index


def _leaves(index, prefix, state=None):
    if index is None:
        return 0
    try:
        nxt, _ = index.next_tokens(prefix, state=state)
    except Exception:
        return 0
    return sum(nxt.values())


class TickSpanGeneration(PatternConstrainedGeneration):
    keep_last_token = True

    def __init__(self, state, tokenizer, start_idx, index, label_index, qual_index=None,
                 max_items=12, max_lists=4, max_block_facts=6, exhausted_relations=True,
                 count=False, lists=True):
        super().__init__(state, tokenizer, start_idx)
        self.fact = FactGeneration(state, tokenizer, start_idx, index, eot=None, fact_format="tick",
                                   abbrev=True, max_block_facts=max_block_facts,
                                   exhausted_relations=exhausted_relations, qual_index=qual_index)
        self.index = index
        self.label_index = label_index
        self.qual_index = qual_index
        self.max_items = max_items
        self.max_lists = max_lists
        self.count_enabled = count
        self.lists_enabled = lists
        e = self._encode1
        self.CLOSE, self.PIPE, self.HASH, self.LINK = e("`"), e(" |"), e(" #"), e(" --")
        self.ARROWS = {e(" -->"), e(" <--")}
        self.mode = "fact"
        self.offered = set()
        self.emit = []
        self.pending_free = False
        self.kind = None  # "ref", "fact", "list", "count"
        # list mode
        self.items, self.item_start, self.name_prefix = [], None, None
        self.prev_exhausted, self.close_ok = set(), False

    def __deepcopy__(self, memo):
        from copy import deepcopy
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__ = dict(self.__dict__)
        clone.fact = deepcopy(self.fact, memo)
        clone.offered, clone.emit = set(self.offered), list(self.emit)
        clone.items, clone.prev_exhausted = list(self.items), set(self.prev_exhausted)
        return clone

    # ------------------------------------------------------------------ helpers
    def _tok(self):
        return getattr(self.tokenizer, "tokenizer", self.tokenizer)

    def _encode(self, text):
        return self._tok().encode(text, add_special_tokens=False)

    def _encode1(self, text):
        ids = self._encode(text)
        return ids[0] if len(ids) == 1 else None

    def _decode(self, ids):
        return self._tok().decode(ids)

    def _force(self, ids, mask, mask_idx):
        self.emit = list(ids)
        self._emit_one(mask, mask_idx)

    def _emit_one(self, mask, mask_idx):
        mask[mask_idx, :] = -math.inf
        mask[mask_idx, self.emit.pop(0)] = 0
        if not self.emit:
            self.pending_free = True

    def _free(self, mask, mask_idx):
        self.done = True
        mask[mask_idx, :] = 0

    def _ent_cache(self):
        cache = getattr(self.state, "ent_cache", None)
        if cache is None:
            cache = DictIndex()
            setattr(self.state, "ent_cache", cache)
        return cache

    # ------------------------------------------------------------------ main
    def constrain(self, sequence, mask, mask_idx):
        seq = list(sequence)
        if self.pending_free:  # the span is complete: this token is free text
            return self._free(mask, mask_idx)
        if self.emit:
            return self._emit_one(mask, mask_idx)
        if self.mode == "list":
            return self._constrain_list(seq, mask, mask_idx)
        if seq and seq[-1] in self.offered:
            tok = seq[-1]
            self.offered = set()
            if tok == self.CLOSE:  # `Title`
                self.kind = "ref"
                refs = getattr(self.state, "tick_refs", None)
                if refs is None:
                    refs = []
                    setattr(self.state, "tick_refs", refs)
                refs.append(self._decode(seq[:-1]))
                return self._free(mask, mask_idx)
            if tok == self.PIPE:
                return self._start_list(seq, mask, mask_idx)
            if tok == self.HASH:
                return self._count(seq, mask, mask_idx)
        self.offered = set()
        self.fact.constrain(seq, mask, mask_idx)
        if self.fact.done:
            self.kind = self.kind or "fact"
            if bool((mask[mask_idx] == 0).all()):
                self.done = True  # completed: the mask is already free
            else:
                self.pending_free = True  # the forced sentinel ends with this token
            return
        if self.state.sentinel_remaining or self.fact.eot_remaining or self.fact._seg:
            return
        if self.fact._sep_at is not None:
            return
        virtual = self.fact._base + seq[self.fact._seg:]
        if not virtual:
            return
        level = self.fact.fact_format.structure(self._decode(virtual))[0]
        extra = set()
        if level == 0 and self.LINK is not None and mask[mask_idx, self.LINK] == 0:
            # a complete title: reference, list (names with homonyms) or fact
            extra.add(self.CLOSE)
            title = self._decode(virtual)
            if (self.lists_enabled and self.PIPE is not None and QID_END.search(title)
                    and getattr(self.state, "ent_lists", 0) < self.max_lists):
                extra.add(self.PIPE)
        if (level == 0 and self.lists_enabled and self.PIPE is not None and not QID_END.search(
                self._decode(virtual)) and getattr(self.state, "ent_lists", 0) < self.max_lists
                and self._has_homonyms(self._decode(virtual))):
            # a bare name shared by several entities: "Name |" lists them
            extra.add(self.PIPE)
        elif (level == 2 and self.count_enabled and self.HASH is not None
              and virtual[-1] in self.ARROWS
              and self._decode(virtual).strip() not in {t for t, _ in getattr(self.state, "tick_counts", ())}):
            # a count is offered once per subject-relation (repeated counts looped in few-shot runs)
            extra.add(self.HASH)
        extra.discard(None)
        for t in extra:
            mask[mask_idx, t] = 0
        self.offered = extra

    def _has_homonyms(self, name):
        if not name or name != name.strip() or "(" in name:
            return False
        try:
            return bool(self.label_index.next_tokens(self._encode(" " + name + " ("))[0])
        except Exception:
            return False

    # ------------------------------------------------------------------ count
    def _count(self, seq, mask, mask_idx):
        self.kind = "count"
        prefix = seq[:-1]
        n = _leaves(self.index, prefix, self.state) - _leaves(self.qual_index, prefix)
        n = max(n, 0)
        self.state.tool_calls += 1
        text = self._decode(prefix).strip()
        if self.state.on_count_generated is not None:
            self.state.on_count_generated(text, n)
        counts = getattr(self.state, "tick_counts", None)
        if counts is None:
            counts = []
            setattr(self.state, "tick_counts", counts)
        counts.append((text, n))
        self._force(self._encode(f" {n}`"), mask, mask_idx)

    # ------------------------------------------------------------------ list mode
    def _start_list(self, seq, mask, mask_idx):
        self.kind, self.mode = "list", "list"
        setattr(self.state, "ent_lists", getattr(self.state, "ent_lists", 0) + 1)
        first = self._decode(seq[:-1]).strip()
        self.name_prefix = []
        if QID_END.search(first):  # "Title (Qid) |": the title is the first item
            ids = self._encode(" " + first + " |")
            self._register(ids)
            for j in range(1, len(ids) + 1):
                if self._decode(ids[:j]).endswith("("):
                    self.name_prefix = list(ids[:j])
                    break
        else:  # "Name |": every item is "Name (Qid)"
            self.name_prefix = self._encode(" " + first + " (")
        self.item_start = len(seq)
        return self._constrain_list(seq, mask, mask_idx)

    def _register(self, item):
        self._ent_cache().add(list(item), new_leaf=True)
        self.items.append(self._decode(item).strip().rstrip("|").strip())

    def _sentinel(self, item, mask, mask_idx):
        text = self._decode(item)
        words = "no further records)" if text.endswith("(") else " (no further records)"
        dead = getattr(self.state, "ent_dead", None)
        if dead is None:
            dead = set()
            setattr(self.state, "ent_dead", dead)
        dead.add(tuple(item))
        self.items.append((text.strip() + words).strip())
        self.state.tool_calls += 1
        self._force(self._encode(words + "`"), mask, mask_idx)

    def _constrain_list(self, seq, mask, mask_idx):
        item = seq[self.item_start:]
        if item and item[-1] == self.CLOSE and self.close_ok:
            # the model closed the span after a complete title
            self._register(item[:-1] + [self.PIPE])
            self.state.tool_calls += 1
            return self._free(mask, mask_idx)
        self.close_ok = False
        if item and item[-1] in self.prev_exhausted:
            return self._sentinel(item, mask, mask_idx)
        prefix = self.name_prefix
        if prefix and len(item) < len(prefix) and item == prefix[:len(item)] and item:
            mask[mask_idx, prefix[len(item)]] = 0
            return
        try:
            possible, _ = self.label_index.next_tokens(item)
        except Exception:
            possible = {}
        if item and not possible:  # a title is complete (it ends with " |")
            self._register(item)
            self.item_start, item = len(seq), []
            possible, _ = self.label_index.next_tokens([])
        cache = self._ent_cache()
        visited = {}
        if cache.tree[0]:
            try:
                visited, _ = cache.next_tokens(item)
            except Exception:
                visited = {}
        live = {t for t, n in possible.items() if n - visited.get(t, 0) > 0}
        exhausted_end = set()
        for t, n in possible.items():
            if n - visited.get(t, 0) == 0:
                try:
                    if not self.label_index.next_tokens(item + [t])[0]:
                        exhausted_end.add(t)
                except Exception:
                    pass
        if prefix and item == prefix and not live:
            return self._sentinel(item, mask, mask_idx)
        exhausted = {t for t, n in possible.items() if n - visited.get(t, 0) == 0} - exhausted_end
        in_suffix = "(" in self._decode(item)
        self.prev_exhausted = set() if in_suffix else exhausted
        offer = live | (set() if in_suffix else exhausted)
        if not item and prefix:
            offer = {prefix[0]}
            self.prev_exhausted = set()
        if self.PIPE in offer:
            # a title is complete here: the span may close instead of " |"
            self.close_ok = True
            offer.add(self.CLOSE)
            if len(self.items) + 1 >= self.max_items:
                offer.discard(self.PIPE)
        dead = getattr(self.state, "ent_dead", None) or ()
        offer = [t for t in offer if t is not None and 0 <= t < mask.shape[-1]
                 and tuple(item + [t]) not in dead]
        if not offer:
            if item:
                return self._sentinel(item, mask, mask_idx)
            self.state.tool_calls += 1
            return self._force([self.CLOSE], mask, mask_idx)
        mask[mask_idx, offer] = 0
