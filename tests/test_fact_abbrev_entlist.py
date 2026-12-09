"""<fact> with RDF abbreviations (`;` same subject, `,` same subject and relation)
and <ent> as a title enumeration without repetition."""
import math
import re

import torch

from refactx.entities import EntityListGeneration, build_name_index
from refactx.generate import FactGeneration
from refactx.index import DictIndex

V = 4096


class Tok:
    """Word-level toy tokenizer: ' <', ' .', ' ;', ' ,', ' word', '>', ... are single tokens."""
    PAT = re.compile(r" [<;,.(]|\)>|\);| [^\s<>;,.()]+|[<>;,.()]|[^\s<>;,.()]+|\s")

    def __init__(self):
        self.vocab, self.inv = {}, {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for piece in self.PAT.findall(text):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab) + 1
                self.inv[self.vocab[piece]] = piece
            out.append(self.vocab[piece])
        return out

    def decode(self, ids):
        return "".join(self.inv.get(i, "") for i in ids)


class State:
    def __init__(self, tok):
        self.tokenizer = tok
        self.tool_calls = 0
        self.cache_index = DictIndex()
        self.subtree_cache = DictIndex()
        self.sentinel_remaining = []
        self.on_sentinel_generated = None
        self.ent_cache = DictIndex()
        self.facts = []
        self.state = 1

    def cache_add(self, seq, start_idx=0):
        self.tool_calls += 1
        self.cache_index.add(seq, new_leaf=True)
        self.facts.append(self.tokenizer.decode(seq))

    def record_sentinel(self, seq, start_idx=0):
        self.tool_calls += 1
        self.fact_dead_prefixes = getattr(self, "fact_dead_prefixes", set()) | {tuple(seq)}
        self.facts.append(self.tokenizer.decode(seq))


def allowed(gen, seq):
    mask = torch.full((1, V), -math.inf)
    gen.constrain(seq, mask, 0)
    return {int(i) for i in (mask[0] == 0).nonzero()}


def feed(gen, tok, text, seq=None):
    seq = list(seq or [])
    for t in tok.encode(text):
        ok = allowed(gen, seq)
        assert t in ok, f"{tok.decode([t])!r} not allowed after {tok.decode(seq)!r}"
        seq.append(t)
    return seq


def finish(gen, seq):
    while not gen.done:
        ok = allowed(gen, seq)
        assert len(ok) == 1, ok
        seq.append(ok.pop())
    return seq


FACTS = [" <A (Q1)> <r> <x> .", " <A (Q1)> <r> <y> .", " <A (Q1)> <s> <z> .", " <B> <r> <x> ."]


def make_fact(tok, state):
    index = DictIndex()
    for f in FACTS:
        index.add(tok.encode(f))
    return FactGeneration(state, tok, 0, index, eot=" </fact>\n", abbrev=True)


def test_fact_abbreviations():
    tok = Tok()
    tok.encode(" </fact>\n ; ,")
    state = State(tok)
    gen = make_fact(tok, state)
    seq = feed(gen, tok, " <A (Q1)> <r> <x> , <y> ; <s> <z> .")
    seq = finish(gen, seq)
    assert tok.decode(seq).endswith(" </fact>\n")
    assert state.facts == [" <A (Q1)> <r> <x> .", " <A (Q1)> <r> <y> .", " <A (Q1)> <s> <z> ."]


def test_fact_abbreviation_no_repeat_and_sentinel():
    tok = Tok()
    tok.encode(" </fact>\n ; , no further records")
    state = State(tok)
    gen = make_fact(tok, state)
    seq = feed(gen, tok, " <A (Q1)> <r> <x> ,")
    # <x> is already listed: only <y> may follow
    seq = feed(gen, tok, " <", seq)
    ok = allowed(gen, seq)
    assert tok.encode("y")[0] in ok and tok.encode("x")[0] not in ok
    seq = feed(gen, tok, "y> ,", seq)
    seq = finish(gen, feed(gen, tok, " <", seq))  # every object listed -> no further records
    assert "no further records" in tok.decode(seq)
    assert state.facts[:2] == [" <A (Q1)> <r> <x> .", " <A (Q1)> <r> <y> ."]


def test_plain_fact_unchanged():
    tok = Tok()
    tok.encode(" </fact>\n")
    state = State(tok)
    index = DictIndex()
    for f in FACTS:
        index.add(tok.encode(f))
    gen = FactGeneration(state, tok, 0, index, eot=" </fact>\n")
    seq = finish(gen, feed(gen, tok, " <B> <r> <x> ."))
    assert state.facts == [" <B> <r> <x> ."]


def test_ent_lists_titles_without_repetition():
    tok = Tok()
    tok.encode(" </ent>\n no further records")
    index = build_name_index(["Wonder Woman (Q1)", "Wonder Woman (Q2)", "Wonder Woman Returns", "Rome"],
                             tok, terminator=";")
    state = State(tok)
    gen = EntityListGeneration(state, tok, 0, index)
    seq = feed(gen, tok, " Wonder Woman (Q1);")
    # one name per list: only "Wonder Woman (" or </ent> can follow
    assert allowed(gen, seq) == {tok.encode(" Wonder")[0], tok.encode(" </")[0]}
    seq = feed(gen, tok, " Wonder Woman (", seq)
    ok = allowed(gen, seq)
    assert ok == {tok.encode("Q2")[0]}  # Q1 is listed
    seq = feed(gen, tok, "Q2);", seq)
    # every homonym listed: starting the name again gives "(no further records);" and closes
    seq = feed(gen, tok, " Wonder Woman", seq)
    seq = finish(gen, feed(gen, tok, " (", seq))
    assert tok.decode(seq) == (" Wonder Woman (Q1); Wonder Woman (Q2); Wonder Woman (no further records);"
                               " </ent>\n")
    assert gen.items == ["Wonder Woman (Q1)", "Wonder Woman (Q2)", "Wonder Woman (no further records)"]
    assert state.tool_calls == 1
    # a later <ent> in the same answer: the other name is still there, the homonyms are done
    gen = EntityListGeneration(state, tok, 0, index)
    seq = feed(gen, tok, " Wonder Woman")
    assert tok.encode(" Returns")[0] in allowed(gen, seq)
    seq = finish(gen, feed(gen, tok, " (", seq))
    assert tok.decode(seq).endswith("(no further records); </ent>\n")


def test_ent_unique_title_closes_the_list():
    tok = Tok()
    tok.encode(" </ent>\n")
    index = build_name_index(["Rome", "Milan (Q1)", "Milan (Q2)"], tok, terminator=";")
    gen = EntityListGeneration(State(tok), tok, 0, index)
    seq = finish(gen, feed(gen, tok, " Rome;"))
    assert tok.decode(seq) == " Rome; </ent>\n"


def test_ent_needs_one_item_before_closing():
    tok = Tok()
    tok.encode(" </ent>\n")
    index = build_name_index(["Rome"], tok, terminator=";")
    gen = EntityListGeneration(State(tok), tok, 0, index)
    assert tok.encode(" </")[0] not in allowed(gen, [])


def test_ent_relisting_a_unique_title_says_no_further_records():
    tok = Tok()
    tok.encode(" </ent>\n no further records")
    index = build_name_index(["Rome", "Romeo"], tok, terminator=";")
    state = State(tok)
    finish(EntityListGeneration(state, tok, 0, index), feed(EntityListGeneration(state, tok, 0, index), tok, " Rome;"))
    gen = EntityListGeneration(state, tok, 0, index)
    seq = finish(gen, feed(gen, tok, " Rome"))
    assert tok.decode(seq) == " Rome (no further records); </ent>\n"


def test_ent_list_cap():
    tok = Tok()
    tok.encode(" </ent>\n")
    index = build_name_index(["Rome", "Milan"], tok, terminator=";")
    state = State(tok)
    for _ in range(2):
        EntityListGeneration(state, tok, 0, index, max_lists=2).constrain([], torch.zeros(1, V), 0)
    gen = EntityListGeneration(state, tok, 0, index, max_lists=2)
    assert tok.decode(finish(gen, [])) == " </ent>\n"


def test_dead_subject_does_not_reoffer_exhausted_relations():
    tok = Tok()
    tok.encode(" </fact>\n ; , no further records")
    state = State(tok)
    gen = make_fact(tok, state)
    finish(gen, feed(gen, tok, " <A (Q1)> <r> <x> , <y> ."))
    assert getattr(state, "sentinel_streak", 0) == 0
    # <r> is exhausted: choosing it gives the relation-level sentinel
    gen = make_fact(tok, state)
    seq = finish(gen, feed(gen, tok, " <A (Q1)> <r"))
    assert "no further records" in tok.decode(seq)
    assert state.sentinel_streak == 1
    # the same subject again: the exhausted <r> is no longer offered, <s> is
    gen = make_fact(tok, state)
    ok = allowed(gen, feed(gen, tok, " <A (Q1)> <"))
    assert tok.encode("s")[0] in ok and tok.encode("r")[0] not in ok


def test_sentinel_does_not_exhaust_live_siblings():
    """A dead end recorded with no further records must not make the rest of
    the subject look visited (the partial sequence is not a fact)."""
    tok = Tok()
    tok.encode(" </fact>\n ; , no further records")
    state = State(tok)
    gen = make_fact(tok, state)
    finish(gen, feed(gen, tok, " <A (Q1)> <r> <x> , <y> ."))
    for _ in range(2):  # the same dead end twice: the second time it is not offered
        gen = make_fact(tok, state)
        seq = feed(gen, tok, " <A (Q1)> <")
        if tok.encode("r")[0] in allowed(gen, seq):
            finish(gen, feed(gen, tok, "r", seq))
    gen = make_fact(tok, state)
    seq = finish(gen, feed(gen, tok, " <A (Q1)> <s> <z> ."))
    assert state.facts[-1] == " <A (Q1)> <s> <z> ."
    assert state.sentinel_streak == 0


def test_exhausted_relations_not_offered():
    tok = Tok()
    tok.encode(" </fact>\n ; , no further records")
    state = State(tok)
    index = DictIndex()
    for f in FACTS:
        index.add(tok.encode(f))
    mk = lambda: FactGeneration(state, tok, 0, index, eot=" </fact>\n", abbrev=True, exhausted_relations=False)
    gen = mk()
    finish(gen, feed(gen, tok, " <A (Q1)> <r> <x> , <y> ."))
    gen = mk()
    ok = allowed(gen, feed(gen, tok, " <A (Q1)> <"))
    assert tok.encode("s")[0] in ok and tok.encode("r")[0] not in ok
    gen = mk()
    finish(gen, feed(gen, tok, " <A (Q1)> <s> <z> ."))
    # nothing left on the subject: the sentinel right after it
    gen = mk()
    seq = finish(gen, feed(gen, tok, " <A"))
    assert "no further records" in tok.decode(seq)
