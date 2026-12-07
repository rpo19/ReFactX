import math

import torch

from refactx.entities import EntityLookupGeneration, build_name_index, format_candidate


class Tok:
    """Character-level tokenizer: id = ord(char)."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class State:
    tool_calls = 0


class Lookup:
    def answer(self, name):
        return {"Milan": "= <Milan (Q490)> city, 97 facts\n= <Milan (Q6850484)> film, 8 facts"}[name]


def run(gen, text):
    """Feed text char by char; check each char is allowed; then collect the forced output."""
    seq = []
    for ch in text:
        mask = torch.zeros(1, 0x3000)
        mask[:] = -math.inf
        gen.constrain(seq, mask, 0)
        assert mask[0, ord(ch)] == 0, f"{ch!r} not allowed after {seq!r}"
        seq.append(ord(ch))
    out = []
    while not gen.done:
        mask = torch.full((1, 0x3000), -math.inf)
        gen.constrain(seq, mask, 0)
        tok = int(mask[0].argmax())
        assert (mask[0] == 0).sum() == 1
        seq.append(tok)
        out.append(tok)
    return "".join(chr(t) for t in out)


def test_ent_lists_homonyms_and_constrains_names():
    tok = Tok()
    index = build_name_index(["Milan", "Milan Kundera", "Rome"], tok)
    state = State()
    gen = EntityLookupGeneration(state, tok, 0, index, Lookup())
    out = run(gen, " Milan\n")
    assert out == "= <Milan (Q490)> city, 97 facts\n= <Milan (Q6850484)> film, 8 facts\n</ent>\n"
    assert gen.calls == ["Milan"] and state.tool_calls == 1
    # names outside the trie are not allowed
    gen = EntityLookupGeneration(State(), tok, 0, index, Lookup())
    mask = torch.full((1, 0x3000), -math.inf)
    gen.constrain([ord(" ")], mask, 0)
    assert mask[0, ord("M")] == 0 and mask[0, ord("X")] == -math.inf


def test_format_candidate():
    assert format_candidate({"label": "Milan (Q6850484)", "types": ["film"], "year": "2003",
                             "degree": 8}) == "= <Milan (Q6850484)> film, 2003, 8 facts"


def test_ent_cannot_repeat_a_lookup():
    """As for <fact>, a name already looked up leaves the trie (per state)."""
    tok = Tok()
    index = build_name_index(["Milan", "Milan Kundera", "Rome"], tok)
    state = State()
    run(EntityLookupGeneration(state, tok, 0, index, Lookup()), " Milan\n")
    gen = EntityLookupGeneration(state, tok, 0, index, Lookup())
    seq = [ord(c) for c in " Milan"]
    mask = torch.full((1, 0x3000), -math.inf)
    gen.constrain(seq, mask, 0)
    assert mask[0, ord("\n")] == -math.inf and mask[0, ord(" ")] == 0  # only "Milan Kundera" left
    mask = torch.full((1, 0x3000), -math.inf)
    gen.constrain([ord(" ")], mask, 0)
    assert mask[0, ord("R")] == 0 and mask[0, ord("M")] == 0
    # a fresh state (next question) may look Milan up again
    gen = EntityLookupGeneration(State(), tok, 0, index, Lookup())
    mask = torch.full((1, 0x3000), -math.inf)
    gen.constrain(seq, mask, 0)
    assert mask[0, ord("\n")] == 0
