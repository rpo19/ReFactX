"""Tokenizer-agnostic use of a prefix-tree index: walk a trie built with
tokenizer A using the tokens of tokenizer B.

Every token is a byte string, so a trie of A-token sequences is also a trie of
byte strings whose edges are A tokens.  For a model with tokenizer B:

* the bytes generated so far (B tokens) are walked along the A edges; the walk
  can stop in the middle of an A token, so a position is ``(A prefix, A token,
  offset)``;
* the B tokens allowed next are those whose bytes can be walked further from
  that position, found by a joint walk of the A trie and of a byte trie of the
  B vocabulary;
* the count of a B token (number of facts below it, used for deduplication,
  "no further records" and counts) is the sum of the A subtrees it reaches;
* facts already generated are matched on bytes too (``visited_counts``), so a
  fact cannot be generated again with another token split.

No re-tokenization of the KB is needed, so one index serves every model.  The
walk is exact on bytes: the result equals that of a trie built natively with
B, except that B tokens are allowed wherever their bytes fit, i.e. also in
non-canonical segmentations (as any constrained decoder over strings).
"""
from __future__ import annotations

from collections import OrderedDict

from refactx.index import TripleNotFoundException

_END = -1


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tokenizer):
    """``list[bytes]`` with the bytes of every token id (b"" for special tokens)."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    size = len(tok)
    special = set(getattr(tok, "all_special_ids", []) or [])
    pieces = tok.convert_ids_to_tokens(list(range(size)))
    byte_decoder = _bytes_to_unicode()
    byte_level = sum(1 for p in pieces[:5000] if p and all(c in byte_decoder for c in p)) > 4000
    out = []
    for i, p in enumerate(pieces):
        if p is None or i in special:
            out.append(b"")
        elif byte_level and all(c in byte_decoder for c in p):
            out.append(bytes(byte_decoder[c] for c in p))
        elif len(p) == 6 and p.startswith("<0x") and p.endswith(">"):  # sentencepiece byte fallback
            out.append(bytes([int(p[3:5], 16)]))
        else:
            out.append(p.replace("▁", " ").encode("utf-8"))
    return out


def _vocab_trie(table):
    root = {}
    for i, b in enumerate(table):
        if not b:
            continue
        node = root
        for byte in b:
            node = node.setdefault(byte, {})
        node.setdefault(_END, []).append(i)
    return root


class ByteWalkIndex:
    """``next_tokens`` in model (B) tokens over an index built with tokenizer A."""

    def __init__(self, base, base_tokenizer, model_tokenizer, cache_size=200_000):
        self.base = base
        self.A = token_bytes(base_tokenizer)
        self.B = token_bytes(model_tokenizer)
        self.btrie = _vocab_trie(self.B)
        self.tokenizer = model_tokenizer
        self._cache = OrderedDict()
        self._cache_size = cache_size
        for attr in ("switch_parameter", "rootkey", "end_of_triple", "inverse_relations"):
            if hasattr(base, attr):
                setattr(self, attr, getattr(base, attr))

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    # -------------------------------------------------------------- A trie access
    def _children(self, prefix, state=None):
        """{A token: count} below an A prefix; None if the prefix is not in the trie."""
        key = prefix
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        try:
            children, _ = self.base.next_tokens(list(prefix), state=state)
        except Exception:
            children = None
        if children is not None:
            self._cache[key] = children
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return children

    def _walk(self, prefix, tok, off, data, state, out):
        """All positions reached by walking ``data`` from (prefix, tok, off)."""
        if tok is None and not data:
            out.append((prefix, None, 0))
            return
        while True:
            if tok is not None:
                rem = self.A[tok][off:]
                n = min(len(rem), len(data))
                if rem[:n] != data[:n]:
                    return
                if len(data) < len(rem):
                    out.append((prefix, tok, off + len(data)))
                    return
                prefix, data, tok, off = prefix + (tok,), data[len(rem):], None, 0
                if not data:
                    out.append((prefix, None, 0))
                    return
            children = self._children(prefix, state)
            if not children:
                return
            first = data[0]
            cands = [c for c in children if self.A[c][:1] == bytes([first])]
            if not cands:
                return
            for c in cands[1:]:
                self._walk(prefix, c, 0, data, state, out)
            tok, off = cands[0], 0

    def positions(self, sequence, state=None):
        data = b"".join(self.B[t] for t in sequence)
        out = []
        self._walk((), None, 0, data, state, out)
        return out

    # -------------------------------------------------------------- next tokens
    def _expand(self, prefix, tok, off, node, count, state, result):
        """Joint walk of the A trie (from inside A token ``tok``) and the B byte trie."""
        rem = self.A[tok][off:]
        for byte in rem:
            node = node.get(byte)
            if node is None:
                return
            for b in node.get(_END, ()):
                result[b] = result.get(b, 0) + count
        if len(node) == (1 if _END in node else 0):
            return  # no longer B token continues past this A token
        prefix = prefix + (tok,)
        children = self._children(prefix, state)
        if not children:
            return
        for c, n in children.items():
            if self.A[c][:1] and self.A[c][0] in node:
                self._expand(prefix, c, 0, node, n, state, result)

    # -------------------------------------------------------------- visited facts
    @staticmethod
    def _leaves(level, prefix=()):
        """Token sequences stored in a DictIndex tree (``[count, items]``)."""
        seq = list(prefix)
        for item in level[1]:
            if isinstance(item, dict):
                for tok, sub in item.items():
                    yield from ByteWalkIndex._leaves(sub, seq + [tok])
                return
            seq.append(item)
        if level[0]:
            yield seq

    def visited_counts(self, cache_index, sequence, candidates):
        """{model token: number of facts already generated below it}, on bytes.

        The decoder records generated facts as model tokens, but the walk allows
        every token split of a text, so counting visits per token (as for a native
        index) misses the same fact generated with another split.  Like
        ``next_tokens``, a count here is the number of facts whose bytes start with
        those of ``sequence`` + the token.
        """
        tree = getattr(cache_index, "tree", None)
        if not tree or not tree[0]:
            return {}
        prefix = b"".join(self.B[t] for t in sequence)
        facts = {b"".join(self.B[t] for t in leaf) for leaf in self._leaves(tree)}
        facts = [f[len(prefix):] for f in facts if f.startswith(prefix)]
        if not facts:
            return {}
        out = {}
        for tok in candidates:
            tb = self.B[tok]
            if tb:
                n = sum(1 for f in facts if f.startswith(tb))
                if n:
                    out[tok] = n
        return out

    def next_tokens(self, sequence, state=None, **kwargs):
        positions = self.positions(sequence, state)
        if not positions:
            raise TripleNotFoundException(sequence)
        result = {}
        for prefix, tok, off in positions:
            if tok is None:
                children = self._children(prefix, state) or {}
                for c, n in children.items():
                    if self.A[c][:1] and self.A[c][0] in self.btrie:
                        self._expand(prefix, c, 0, self.btrie, n, state, result)
            else:
                count = (self._children(prefix, state) or {}).get(tok, 0)
                self._expand(prefix, tok, off, self.btrie, count, state, result)
        return result, {}
