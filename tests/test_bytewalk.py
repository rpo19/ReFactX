"""Byte walk: an index built with tokenizer A, walked with the tokens of tokenizer B."""
from refactx.bytewalk import ByteWalkIndex
from refactx.index import DictIndex


class _Tok:
    """Toy tokenizer: a fixed list of string pieces, greedy longest match."""

    all_special_ids = []

    def __init__(self, pieces):
        self.pieces = list(pieces)

    def __len__(self):
        return len(self.pieces)

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]

    def encode(self, text):
        out = []
        while text:
            i = max((i for i, p in enumerate(self.pieces) if text.startswith(p)),
                    key=lambda i: len(self.pieces[i]))
            out.append(i)
            text = text[len(self.pieces[i]):]
        return out


CHARS = list("abcdefghijklmnopqrstuvwxyz .")
A = _Tok(CHARS + ["ab", "cd", " ."])          # index tokenizer
B = _Tok(CHARS + ["abc", "abcd", "d ."])      # model tokenizer
FACTS = ["abcd .", "abce ."]


def _walker():
    base = DictIndex()
    for f in FACTS:
        base.add(A.encode(f), new_leaf=True)
    return ByteWalkIndex(base, A, B)


def _visited(*texts_as_b_tokens):
    cache = DictIndex()
    for ids in texts_as_b_tokens:
        cache.add(ids, new_leaf=True)
    return cache


def test_counts_are_facts_below_the_bytes():
    walker = _walker()
    counts, _ = walker.next_tokens([])
    assert counts[B.pieces.index("a")] == 2
    assert counts[B.pieces.index("abc")] == 2
    assert counts[B.pieces.index("abcd")] == 1


def test_visited_fact_matches_every_token_split():
    walker = _walker()
    # "abcd ." generated as ["abcd", " ", "."]
    cache = _visited([B.pieces.index("abcd"), B.pieces.index(" "), B.pieces.index(".")])
    possible, _ = walker.next_tokens([])
    visited = walker.visited_counts(cache, [], possible)
    # every token whose bytes lead into "abcd ." sees the visit, whatever the split
    for piece in ["a", "abc", "abcd"]:
        assert visited[B.pieces.index(piece)] == 1
    # so "abcd" is exhausted and "a" / "abc" keep only "abce ."
    remaining = {t: n - visited.get(t, 0) for t, n in possible.items()}
    assert remaining[B.pieces.index("abcd")] == 0
    assert remaining[B.pieces.index("a")] == 1
    # deeper: after "abc" (any split), "d" is exhausted, "e" is not
    seq = [B.pieces.index("a"), B.pieces.index("b"), B.pieces.index("c")]
    possible, _ = walker.next_tokens(seq)
    visited = walker.visited_counts(cache, seq, possible)
    assert possible[B.pieces.index("d")] - visited[B.pieces.index("d")] == 0
    assert possible[B.pieces.index("d .")] - visited[B.pieces.index("d .")] == 0
    assert B.pieces.index("e") not in visited


def test_same_fact_twice_counts_once():
    walker = _walker()
    two_splits = _visited([B.pieces.index("abcd"), B.pieces.index(" "), B.pieces.index(".")],
                          [B.pieces.index("abc"), B.pieces.index("d .")])
    visited = walker.visited_counts(two_splits, [], {B.pieces.index("a"): 2})
    assert visited == {B.pieces.index("a"): 1}


def test_no_visits():
    walker = _walker()
    assert walker.visited_counts(DictIndex(), [], {0: 2}) == {}
