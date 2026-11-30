"""From a character-level constraint to the set of allowed *tokens*.

The vocabulary is decoded once and sorted, so every token that starts with a
given prefix lives in one contiguous range.  ``allowed`` walks the constraint
and the sorted vocabulary together (an implicit trie over token spellings):
a character that leaves the constraint prunes, in one step, every token that
starts with that prefix.  A token is allowed when its whole spelling is
consumed and the rule is still completable.

Almost all the masking time of a rule is in its first two tokens, where any
fresh relation name may be written (~1.5 s and ~0.65 s with a 250k-token
vocabulary).  Two exact shortcuts remove it:

* **mask cache with a validity check**: a mask is stored under
  ``(constraint.signature, automaton state)``.  The signature is the state of
  the KG as the constraint sees it (schema with the relations registered so
  far, constant tries, limits); the automaton state is what the prefix
  written so far leads to.  An entry is used only when both are equal, so a
  rule that registers a new relation invalidates it.  The first token of
  every rule hits the cache (its state is always the initial one), and its
  mask can be computed in a background thread (``prefetch_first``) while the
  model writes free text after a ``<result>``;
* **inside the head name** a token is allowed if it only continues the name
  (cheap: it depends on the name length), or if it closes the name with ``(``:
  then the name before ``(`` must be valid, and the part after ``(`` does not
  depend on the name, so it is checked once per constraint signature.
"""
from __future__ import annotations

import threading
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from refactx.rules.vadalog_constraint import NAME_CHARS, NameSpec

_CACHE = {}
_MAX_CACHED_IDS = 4_000_000      # total token ids kept in the mask cache


def raw_tokenizer(tokenizer):
    return getattr(tokenizer, "tokenizer", tokenizer)


class SortedVocab:
    def __init__(self, tokenizer):
        tok = raw_tokenizer(tokenizer)
        special = set(tok.all_special_ids)
        spellings = tok.batch_decode([[i] for i in range(len(tok))],
                                     clean_up_tokenization_spaces=False)
        pairs = sorted((s, i) for i, s in enumerate(spellings)
                       if s and i not in special and "�" not in s)
        self.strings = [s for s, _ in pairs]
        self.ids = [i for _, i in pairs]
        self.spelling = dict(enumerate(spellings))
        self._masks = OrderedDict()   # (signature, state) -> (allowed ids, tries kept alive); LRU
        self._cached_ids = 0
        self._pending = {}        # (signature, state) -> Future of a background computation
        self.hits = self.misses = 0
        self._paren_rest = {}     # signature -> {token id: part after "(" is fine}
        self._lock = threading.Lock()
        self._pool = None
        self._name_index = None

    # ------------------------------------------------------- name shortcut
    def _names(self):
        """Tokens made only of name characters (sorted by length), and the
        tokens ``part(rest`` whose ``part`` is made of name characters."""
        if self._name_index is None:
            name = sorted((len(s), i) for s, i in zip(self.strings, self.ids)
                          if all(ch in NAME_CHARS for ch in s))
            paren = []
            for s, i in zip(self.strings, self.ids):
                if "(" in s:
                    part, rest = s.split("(", 1)
                    if all(ch in NAME_CHARS for ch in part):
                        paren.append((i, part, rest))
            self._name_index = ([n for n, _ in name], [i for _, i in name], paren)
        return self._name_index

    @staticmethod
    def _name_state(subset):
        """The name being written, if ``subset`` is "inside the head name"."""
        if len(subset) != 1:
            return None
        ((frame, env, spec),) = subset
        if frame[0] == "hname" and not env and isinstance(spec, NameSpec) and spec.text:
            return spec.text
        return None

    def _paren_ok(self, c):
        """For each ``part(rest`` token: can a rule continue after ``(``?
        Checked once per signature from an arbitrary valid name."""
        table = self._paren_rest.get(c.signature)
        if table is None:
            probe = next(n for n in ("q", "qq", "rel", "r0") if c.valid_name(n))
            base = c.consume(c.initial, probe)                   # inside the name `probe`
            cc, table = {}, {}
            for tid, part, rest in self._names()[2]:
                sub = c.consume(base, "(" + rest)
                table[tid] = bool(sub) and c.can_complete(sub, cc)
            self._paren_rest[c.signature] = table
        return table

    def _allowed_in_name(self, c, text):
        lens, ids, paren = self._names()
        room = c.max_name_len - len(text)
        out = ids[:bisect_left(lens, room)]                     # still shorter than the limit
        out += [i for n, i in zip(lens[bisect_left(lens, room):bisect_right(lens, room)],
                                  ids[bisect_left(lens, room):bisect_right(lens, room)])
                if c.valid_name(text + self.spelling[i])]      # exactly at the limit
        rest_ok = self._paren_ok(c)
        out += [i for i, part, _ in paren
                if len(part) <= room and c.valid_name(text + part) and rest_ok[i]]
        return out

    # ------------------------------------------------------------ mask cache
    def _store(self, key, out, tries):
        with self._lock:
            if key in self._masks:
                return
            self._masks[key] = (out, tries)       # tries kept alive: their ids are in the key
            self._cached_ids += len(out)
            while self._cached_ids > _MAX_CACHED_IDS and len(self._masks) > 1:
                _k, (old, _t) = self._masks.popitem(last=False)
                self._cached_ids -= len(old)

    def _lookup(self, key):
        with self._lock:
            hit = self._masks.get(key)
            if hit is not None:
                self._masks.move_to_end(key)
                return hit[0], None
            return None, self._pending.get(key)

    def _compute(self, c, subset, cc=None):
        name = self._name_state(subset)
        if name is not None:
            return self._allowed_in_name(c, name)
        out = []
        self._walk(c, subset, 0, len(self.strings), "", out, {} if cc is None else cc)
        return out

    def _compute_and_store(self, c, subset):
        out = self._compute(c, subset)
        self._store((c.signature, subset), out, c.tries)
        with self._lock:
            self._pending.pop((c.signature, subset), None)
        return out

    def prefetch_first(self, constraint):
        """Compute the first-token mask of ``constraint`` in a background
        thread (no-op if cached or already running)."""
        key = (constraint.signature, constraint.initial)
        with self._lock:
            if key in self._masks or key in self._pending:
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rule-mask")
            self._pending[key] = self._pool.submit(self._compute_and_store, constraint, constraint.initial)

    @classmethod
    def for_tokenizer(cls, tokenizer):
        tok = raw_tokenizer(tokenizer)
        key = (getattr(tok, "name_or_path", None), len(tok), id(tok))
        if key not in _CACHE:
            _CACHE[key] = cls(tokenizer)
        return _CACHE[key]

    def allowed_slow(self, constraint, subset, cc_cache=None):
        """Reference implementation, without shortcuts (for tests)."""
        out = []
        self._walk(constraint, subset, 0, len(self.strings), "", out, {} if cc_cache is None else cc_cache)
        return out

    def allowed(self, constraint, subset, cc_cache=None, limit=None):
        """Token ids whose spelling keeps ``subset`` completable."""
        sig = getattr(constraint, "signature", None)
        if sig is None:                          # a constraint without a signature: no cache
            out = self._compute(constraint, subset, cc_cache)
        else:
            key = (sig, subset)
            out, fut = self._lookup(key)
            if out is not None:
                self.hits += 1
            elif fut is not None:                # being computed in the background
                out = fut.result()
                self.hits += 1
            else:
                self.misses += 1
                out = self._compute(constraint, subset, cc_cache)
                self._store(key, out, constraint.tries)
            out = list(out)
        if limit is not None:
            out = [i for i in out if i < limit]
        return out

    def _walk(self, c, subset, lo, hi, prefix, out, cc):
        strings, depth = self.strings, len(prefix)
        if depth:
            # tokens spelled exactly `prefix` sort first in [lo, hi)
            ok = None
            while lo < hi and len(strings[lo]) == depth:
                if ok is None:
                    ok = c.can_complete(subset, cc)
                if ok:
                    out.append(self.ids[lo])
                lo += 1
        if lo >= hi:
            return
        for ch in c.next_chars(subset):
            a = bisect_left(strings, prefix + ch, lo, hi)
            b = bisect_left(strings, prefix + chr(ord(ch) + 1), a, hi)
            if a >= b:
                continue
            nxt = c.step(subset, ch)
            if nxt:
                self._walk(c, nxt, a, b, prefix + ch, out, cc)
