"""dash fact format: ``S - r -> O .`` / inverse ``O - r <- S .``"""
import math

import pytest

from refactx.fact_format import get_format

D = get_format("dash")


def test_render_parse_roundtrip():
    assert D.render("James Cameron", "spouse", "Kathryn Bigelow") == "James Cameron - spouse -> Kathryn Bigelow ."
    assert D.render_inverse("James Cameron", "spouse", "Kathryn Bigelow") == "Kathryn Bigelow - spouse <- James Cameron ."
    assert D.parse("Kathryn Bigelow - spouse <- James Cameron .") == ("James Cameron", "spouse", "Kathryn Bigelow", True)
    st = D.statement("Titanic", "director", "James Cameron")
    assert D.is_statement(st)
    assert D.parse(f"{st} - point in time -> 1997 .") == (st, "point in time", "1997", False)
    assert D.escape_name("Star Wars - Episode IV") == "Star Wars – Episode IV"


def test_structure_counts_link_then_direction():
    assert D.structure(" Titanic")[0] == 0
    assert D.structure(" Titanic -")[0] == 1
    assert D.structure(" Titanic - director")[0] == 1
    assert D.structure(" Titanic - director <-")[0] == 2
    assert D.structure(" (A - r -> B) - q")[0] == 1


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    except Exception:
        pytest.skip("Qwen tokenizer not available")


def _index(tok, lines):
    from refactx.index import DictIndex
    index = DictIndex()
    for line in lines:
        index.add(tok.encode(" " + line, add_special_tokens=False))
    return index


def test_count_dash_takes_direction(tok):
    torch = pytest.importorskip("torch")
    from refactx.generate import CountBranchesGeneration, PatternConstrainedState
    from refactx.index import DictIndex
    lines = [D.render("James Cameron", "spouse", o) for o in ("Kathryn Bigelow", "Gale Anne Hurd")]
    lines += [D.render_inverse("Suzy Amis", "spouse", "James Cameron")]
    index = _index(tok, lines)
    for direction, expected in ((" ->", 2), (" <-", 1)):
        state = PatternConstrainedState(tokenizer=tok, cache_index=DictIndex(), subtree_cache=DictIndex())
        counts = []
        state.on_count_generated = lambda prefix, n: counts.append((prefix, n))
        gen = CountBranchesGeneration(state=state, tokenizer=tok, start_idx=0, kb_index=index,
                                      fact_format="dash")
        seq = []
        for t in tok.encode(f" James Cameron - spouse{direction}", add_special_tokens=False):
            mask = torch.full((1, len(tok)), -math.inf)
            gen.constrain(seq, mask, 0)
            assert mask[0, t] == 0, tok.decode(seq + [t])
            seq.append(t)
        mask = torch.full((1, len(tok)), -math.inf)
        gen.constrain(seq, mask, 0)  # after the arrow only the newline is allowed
        assert (mask[0] == 0).sum() == 1 and mask[0, gen.delimiter_token] == 0
        seq.append(gen.delimiter_token)
        gen.constrain(seq, torch.full((1, len(tok)), -math.inf), 0)
        assert counts == [(f"James Cameron - spouse{direction}", expected)]


def test_fact_dash_walk(tok):
    torch = pytest.importorskip("torch")
    from refactx.generate import FactGeneration, PatternConstrainedState
    from refactx.index import DictIndex
    lines = [D.render("James Cameron", "spouse", "Kathryn Bigelow"),
             D.render_inverse("Suzy Amis", "spouse", "James Cameron")]
    index = _index(tok, lines)
    state = PatternConstrainedState(tokenizer=tok, cache_index=DictIndex(), subtree_cache=DictIndex())
    gen = FactGeneration(state=state, tokenizer=tok, start_idx=0, index=index,
                         sentinel=True, eot=" </fact>\n", fact_format="dash")
    seq = []
    for t in tok.encode(" James Cameron - spouse <- Suzy Amis .", add_special_tokens=False):
        mask = torch.full((1, len(tok)), -math.inf)
        gen.constrain(seq, mask, 0)
        assert mask[0, t] == 0, tok.decode(seq + [t])
        if tok.decode(seq).endswith(" spouse"):
            # both directions are open after the relation
            assert mask[0, tok.encode(" ->", add_special_tokens=False)[0]] == 0
        seq.append(t)
