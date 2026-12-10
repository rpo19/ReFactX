"""One-line code spans (fact_format: tick) with the real Qwen3 tokenizer."""
import math

import pytest
import torch

from refactx.fact_format import get_format
from refactx.index import DictIndex
from refactx.entities import build_name_index

transformers = pytest.importorskip("transformers")

LINES = [
    "Titanic (Q44578) -- instance of --> film`",
    "Titanic (Q44578) -- publication date --> 1997-11-01`",
    "Titanic (Q44578) -- director --> James Cameron (Q42574)`",
    "Titanic (Q1197729) -- instance of --> film`",
    "Titanic (Q1197729) -- publication date --> 1953-01-01`",
    "James Cameron (Q42574) -- spouse --> Gale Anne Hurd`",
    "James Cameron (Q42574) -- spouse --> Kathryn Bigelow`",
    "James Cameron (Q42574) -- spouse --> Kathryn Bigelow @ start time --> 1989-08-17`",
    "James Cameron (Q42574) -- spouse --> Gale Anne Hurd @ start time --> 1985`",
    "James Cameron (Q42574) -- director <-- Titanic (Q44578)`",
    "Dublin -- population --> 553165`",
    "Dublin -- population --> 553165 @ point in time --> 2016-04-24`",
    "Dublin -- population --> 527612`",
    "Dublin -- population --> 527612 @ point in time --> 2011-04-01`",
]
TITLES = ["Titanic (Q44578)", "Titanic (Q1197729)", "James Cameron (Q42574)", "Dublin"]


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    except Exception:
        pytest.skip("Qwen3 tokenizer not available")


class State:
    def __init__(self, tok):
        self.tokenizer = tok
        self.tool_calls = 0
        self.cache_index = DictIndex()
        self.subtree_cache = DictIndex()
        self.sentinel_remaining = []
        self.on_sentinel_generated = None
        self.on_count_generated = None
        self.ent_cache = DictIndex()
        self.fact_dead_prefixes = set()
        self.facts = []
        self.state = 1

    def cache_add(self, seq, start_idx=0):
        self.tool_calls += 1
        self.cache_index.add(seq, new_leaf=True)
        self.facts.append(self.tokenizer.decode(seq))

    def record_sentinel(self, seq, start_idx=0):
        self.tool_calls += 1
        self.fact_dead_prefixes.add(tuple(seq))
        self.facts.append(self.tokenizer.decode(seq))


def enc_line(tok, line):  # the closing backtick is always its own token
    return tok.encode(line[:-1], add_special_tokens=False) + tok.encode("`", add_special_tokens=False)


def make(tok, state):
    from refactx.tick import TickSpanGeneration
    index = DictIndex()
    for line in LINES:
        index.add(enc_line(tok, line))
    qual = DictIndex()
    for line in LINES:
        if " @ " in line:
            qual.add(enc_line(tok, line), new_leaf=True)
    labels = build_name_index(TITLES, tok, prefix=" ", terminator=" |")
    return TickSpanGeneration(state, tok, 0, index, labels, qual_index=qual, count=True)


def allowed(gen, seq, vocab):
    mask = torch.full((1, vocab), -math.inf)
    gen.constrain(seq, mask, 0)
    return {int(i) for i in (mask[0] == 0).nonzero()}


def run(gen, tok, text, seq=None):
    """Feed ``text`` token by token (checking each is allowed), then follow forced tokens.
    ``text`` may be a list of pieces tokenized separately (e.g. a closing backtick that
    the decoder writes as its own token instead of the merged ``)`` + backtick)."""
    vocab = len(tok)
    seq = list(seq or [])
    pieces = [text] if isinstance(text, str) else text
    ids = [t for p in pieces for t in tok.encode(p, add_special_tokens=False)]
    for t in ids:
        ok = allowed(gen, seq, vocab)
        assert t in ok, f"{tok.decode([t])!r} not allowed after {tok.decode(seq)!r}"
        seq.append(t)
    while not gen.done:
        ok = allowed(gen, seq, vocab)
        if gen.done:
            break
        assert len(ok) == 1, f"{len(ok)} tokens allowed after {tok.decode(seq)!r}"
        seq.append(ok.pop())
    return tok.decode(seq)


def test_format_roundtrip():
    fmt = get_format("tick")
    assert fmt.parse("`Titanic (Q44578) -- director --> James Cameron (Q42574)`")[:3] == (
        "Titanic (Q44578)", "director", "James Cameron (Q42574)")
    assert fmt.parse("James Cameron (Q42574) -- director <-- Titanic (Q44578)`")[3] is True
    s, q, v, _ = fmt.parse("Dublin -- population --> 553165 @ point in time --> 2016-04-24`")
    assert fmt.statement_parts(s) == ("Dublin", "population", "553165") and v == "2016-04-24"


def test_reference(tok):
    state = State(tok)
    assert run(make(tok, state), tok, ["Titanic (Q44578)", "`"]) == "Titanic (Q44578)`"
    assert state.facts == [] and state.tool_calls == 0


def test_fact_and_abbreviation(tok):
    state = State(tok)
    out = run(make(tok, state), tok, "Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01`")
    assert out.endswith("1997-11-01`")
    assert state.facts == ["Titanic (Q44578) -- instance of --> film`",
                           "Titanic (Q44578) -- publication date --> 1997-11-01`"]


def test_comma_and_sentinel(tok):
    state = State(tok)
    out = run(make(tok, state), tok, "James Cameron (Q42574) -- spouse --> Gale Anne Hurd , Kathryn Bigelow ,")
    assert out.endswith("no further records`"), out


def test_inverse(tok):
    state = State(tok)
    run(make(tok, state), tok, ["James Cameron (Q42574) -- director <-- Titanic (Q44578)", "`"])
    assert get_format("tick").parse(state.facts[0])[:3] == ("Titanic (Q44578)", "director", "James Cameron (Q42574)")


def test_qualifier(tok):
    state = State(tok)
    run(make(tok, state), tok, "Dublin -- population --> 553165 @ point in time --> 2016-04-24`")
    assert state.facts == ["Dublin -- population --> 553165 @ point in time --> 2016-04-24`"]


def test_count_excludes_qualifier_lines(tok):
    state = State(tok)
    assert run(make(tok, state), tok, "Dublin -- population --> #") == "Dublin -- population --> # 2`"
    state = State(tok)
    assert run(make(tok, state), tok, "James Cameron (Q42574) -- spouse --> #").endswith("# 2`")


def test_list_without_repetition(tok):
    state = State(tok)
    out = run(make(tok, state), tok, "Titanic (Q1197729) | Titanic (Q44578) |")
    assert out == "Titanic (Q1197729) | Titanic (Q44578) | Titanic (no further records)`", out
    # a later list in the same answer: everything is listed already
    out = run(make(tok, state), tok, "Titanic (Q44578) | Titanic")
    assert out.endswith("(no further records)`"), out


def test_list_closes_after_a_title(tok):
    state = State(tok)
    out = run(make(tok, state), tok, ["Titanic (Q1197729) | Titanic (Q44578)", "`"])
    assert out == "Titanic (Q1197729) | Titanic (Q44578)`"


def test_no_list_for_unique_titles(tok):
    from refactx.tick import TickSpanGeneration  # noqa: F401
    state = State(tok)
    gen = make(tok, state)
    seq = tok.encode("Dublin", add_special_tokens=False)
    for i in range(len(seq)):
        allowed(gen, seq[:i], len(tok))
    ok = allowed(gen, seq, len(tok))
    assert tok.encode(" |", add_special_tokens=False)[0] not in ok
    assert tok.encode("`", add_special_tokens=False)[0] in ok


def test_trigger_ids(tok):
    from refactx.tick import tick_trigger_ids
    ids = tick_trigger_ids(tok)
    assert tok.encode(" `", add_special_tokens=False)[0] in ids
    assert tok.encode("```", add_special_tokens=False)[0] not in ids


def test_abbreviation_after_an_id_object(tok):
    state = State(tok)
    out = run(make(tok, state), tok, ["Titanic (Q44578) -- director --> James Cameron (Q42574)", " ; instance of --> film", "`"])
    assert state.facts == ["Titanic (Q44578) -- director --> James Cameron (Q42574)`",
                           "Titanic (Q44578) -- instance of --> film`"], state.facts


def test_list_from_a_bare_name(tok):
    state = State(tok)
    out = run(make(tok, state), tok, "Titanic | Titanic (Q44578) | Titanic (Q1197729) |")
    assert out == "Titanic | Titanic (Q44578) | Titanic (Q1197729) | Titanic (no further records)`", out
