"""Graph-backed spans (refactx.graph_span) with the real Qwen3 tokenizer and an
in-memory graph; an optional check against the KQA Pro graph in Neo4j."""
import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from refactx.fact_format import get_format  # noqa: E402
from refactx.graph_span import GraphSpanGeneration, SpanResources, span_trigger_ids  # noqa: E402
from refactx.kg_backend import InMemoryKG  # noqa: E402

LINES = [
    "<Titanic (Q44578)> <instance of> <film> .",
    "<Titanic (Q44578)> <publication date> <1997-11-01> .",
    "<Titanic (Q44578)> <director> <James Cameron (Q42574)> .",
    "<Titanic (Q44578)> <title> <Titanic> .",
    "<Titanic (Q1197729)> <instance of> <film> .",
    "<Titanic (Q1197729)> <publication date> <1953-01-01> .",
    "<Titanic (Q1197729)> <title> <Titanic> .",
    "<James Cameron (Q42574)> <spouse> <Gale Anne Hurd> .",
    "<James Cameron (Q42574)> <spouse> <Kathryn Bigelow> .",
    "<James Cameron (Q42574) | spouse | Kathryn Bigelow> <start time> <1989-08-17> .",
    "<Dublin> <population> <553165> .",
    "<Dublin> <population> <527612> .",
    "<Dublin | population | 553165> <point in time> <2016-04-24> .",
    "<Dublin | population | 527612> <point in time> <2011-04-01> .",
    "<Aberystwyth University> <official website> <http://www.aber.ac.uk/en/> .",
    "<Aberystwyth University> <instance of> <university> .",
    "<(500) Days of Summer> <instance of> <film> .",
]
INVERSE = {"director", "official website", "title"}


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    except Exception:
        pytest.skip("Qwen3 tokenizer not available")


@pytest.fixture(scope="module")
def res(tok):
    return SpanResources(InMemoryKG(LINES, INVERSE), tok)


class State:
    def __init__(self, last=None):
        self.tool_calls = 0
        self.generated_triples, self.generated_triples_str = [], []
        self.input_ids = [last] if last is not None else []
        self.kg = {}
        self.on_count_generated = None


def allowed(gen, seq, vocab):
    mask = torch.full((1, vocab), -math.inf)
    gen.constrain(seq, mask, 0)
    return {int(i) for i in (mask[0] == 0).nonzero()}


def run(res, tok, text, state=None, opener="`"):
    """Generate ``text`` (natural tokenization) inside a span, then follow forced tokens.
    Returns (decoded span, state)."""
    vocab = len(tok)
    opener_id = tok.encode(opener, add_special_tokens=False)[-1]
    state = state or State()
    state.input_ids = [opener_id]
    gen = GraphSpanGeneration(state, tok, 0, res, count=True)
    seq = []
    for t in tok.encode(text, add_special_tokens=False):
        ok = allowed(gen, seq, vocab)
        assert t in ok, f"{tok.decode([t])!r} not allowed after {tok.decode(seq)!r}"
        seq.append(t)
        if gen.done:
            break
    while not gen.done:
        ok = allowed(gen, seq, vocab)
        if gen.done:
            break
        assert len(ok) == 1, f"{len(ok)} tokens allowed after {tok.decode(seq)!r}"
        seq.append(ok.pop())
    return tok.decode(seq), state


def facts(state):
    fmt = get_format("tick")
    return [fmt.parse(t)[:3] for t in state.generated_triples_str]


def test_reference_closes_with_a_bridge_token(tok, res):
    # ")`" is one Qwen token: the span closes inside it, the comma after it is free text
    out, st = run(res, tok, "Titanic (Q44578)`, which")
    assert out.startswith("Titanic (Q44578)`")
    assert st.kg["refs"] == ["Titanic (Q44578)"] and st.generated_triples == []


def test_fact_and_abbreviations(tok, res):
    out, st = run(res, tok, "Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01`")
    assert facts(st) == [("Titanic (Q44578)", "instance of", "film"),
                         ("Titanic (Q44578)", "publication date", "1997-11-01")]


def test_enumeration_ends_with_no_further_records(tok, res):
    out, st = run(res, tok, "James Cameron (Q42574) -- spouse --> Gale Anne Hurd , Kathryn Bigelow ,")
    assert out.endswith(", no further records`"), out
    assert len(facts(st)) == 2


def test_visited_object_not_offered_again(tok, res):
    st = State()
    run(res, tok, "James Cameron (Q42574) -- spouse --> Gale Anne Hurd`", st)
    st.input_ids = [tok.encode("`", add_special_tokens=False)[0]]
    gen = GraphSpanGeneration(st, tok, 0, res, count=True)
    seq = tok.encode("James Cameron (Q42574) -- spouse -->", add_special_tokens=False)
    for i in range(len(seq)):
        allowed(gen, seq[:i], len(tok))
    ok = allowed(gen, seq, len(tok))
    enc = lambda s: tok.encode(s, add_special_tokens=False)[0]
    assert enc(" Kathryn") in ok and enc(" Gale") not in ok and enc(" #") in ok


def test_exhausted_relation_is_not_offered(tok, res):
    # as in the trie: a relation whose facts were all read is hidden
    st = State()
    run(res, tok, "Titanic (Q44578) -- instance of --> film`", st)
    with pytest.raises(AssertionError):
        run(res, tok, "Titanic (Q44578) -- instance of -->", st)
    st.input_ids = [tok.encode("`", add_special_tokens=False)[0]]
    gen = GraphSpanGeneration(st, tok, 0, res, count=True)
    seq = tok.encode("Titanic (Q44578) -- publication date --> 1997-11-01 ;", add_special_tokens=False)
    for i in range(len(seq)):
        allowed(gen, seq[:i], len(tok))
    ok = allowed(gen, seq, len(tok))
    enc = lambda x: tok.encode(x, add_special_tokens=False)[0]
    assert enc(" instance") not in ok and enc(" director") in ok


def test_subject_with_nothing_left_gives_no_further_records(tok, res):
    st = State()
    run(res, tok, "Aberystwyth University -- official website --> http://www.aber.ac.uk/en/ ; instance of --> university`", st)
    out, st = run(res, tok, "Aberystwyth University --", st)
    assert out.endswith("-- no further records`"), out


def test_inverse_reading_marks_the_forward_fact(tok, res):
    out, st = run(res, tok, "James Cameron (Q42574) -- director <-- Titanic (Q44578)`")
    assert facts(st) == [("Titanic (Q44578)", "director", "James Cameron (Q42574)")]
    with pytest.raises(AssertionError):  # read already (backwards): hidden
        run(res, tok, "Titanic (Q44578) -- director -->", st)


def test_value_as_subject(tok, res):
    out, st = run(res, tok, "http://www.aber.ac.uk/en/ -- official website <-- Aberystwyth University`")
    assert facts(st) == [("Aberystwyth University", "official website", "http://www.aber.ac.uk/en/")]


def test_qualifier(tok, res):
    out, st = run(res, tok, "Dublin -- population --> 553165 @ point in time --> 2016-04-24`")
    assert st.generated_triples_str[-1] == "Dublin -- population --> 553165 @ point in time --> 2016-04-24`"
    assert ("Dublin", "population", "553165") in {f for f in facts(st)}


def test_count(tok, res):
    out, st = run(res, tok, "Dublin -- population --> #")
    assert out == "Dublin -- population --> # 2`"
    assert st.kg["counts"] == [("Dublin", "population", "-->", 2)]


def test_homonym_list_from_a_bare_name(tok, res):
    out, st = run(res, tok, "Titanic | Titanic (Q44578) | Titanic (Q1197729) |")
    assert out == "Titanic | Titanic (Q44578) | Titanic (Q1197729) | Titanic (no further records)`", out
    assert st.kg["listed"] == {"Titanic (Q44578)", "Titanic (Q1197729)"}


def test_homonym_list_closes_after_a_title(tok, res):
    out, st = run(res, tok, "Titanic | Titanic (Q1197729)`")
    assert out == "Titanic | Titanic (Q1197729)`"


def test_bare_name_is_also_a_value(tok, res):
    # "Titanic" is a title value too: the inverse reading is still possible
    out, st = run(res, tok, "Titanic -- title <-- Titanic (Q44578)`")
    assert facts(st) == [("Titanic (Q44578)", "title", "Titanic")]


def test_non_canonical_segmentation_is_allowed(tok, res):
    vocab = len(tok)
    st = State()
    st.input_ids = [tok.encode("`", add_special_tokens=False)[0]]
    gen = GraphSpanGeneration(st, tok, 0, res, count=True)
    ok = allowed(gen, [], vocab)
    # "Titanic" can start with the natural "Titan" and also with "T" or "Ti"
    for piece in ("Titan", "T", "Ti"):
        ids = tok.encode(piece, add_special_tokens=False)
        assert len(ids) == 1 and ids[0] in ok, piece


def test_unknown_names_are_rejected(tok, res):
    with pytest.raises(AssertionError):
        run(res, tok, "Titanix`")
    with pytest.raises(AssertionError):
        run(res, tok, "Dublin -- director -->")


def test_opening_bridge_tokens(tok, res):
    triggers, blocked = span_trigger_ids(res)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert enc(" `")[0] in triggers and enc("`")[0] in triggers
    assert enc("```")[0] in blocked
    bridge = enc("`(")
    if len(bridge) == 1:  # "`(" opens a span on "(500) Days of Summer"
        assert bridge[0] in triggers
        out, st = run(res, tok, "500) Days of Summer -- instance of --> film`", opener="`(")
        assert facts(st) == [("(500) Days of Summer", "instance of", "film")]


def test_block_cap(tok, res):
    st = State()
    res_small = res
    gen_text = "Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01 ; director --> James Cameron (Q42574)`"
    out, st = run(res_small, tok, gen_text, st)
    assert len(facts(st)) == 3


@pytest.fixture(scope="module")
def neo4j_kqa():
    try:
        from refactx.kg_backend import Neo4jKQA
        kg = Neo4jKQA(inverse_relations={"director", "official website"})
        kg.relations("Dublin")
        return kg
    except Exception:
        pytest.skip("Neo4j KQA2 graph not available")


def test_neo4j_matches_the_trie_facts(neo4j_kqa):
    kg = neo4j_kqa
    assert ("population", "-->") in kg.relations("Dublin")
    assert "553165" in kg.objects("Dublin", "population", "-->")
    assert kg.qualifiers("Dublin", "population", "553165") == {"point in time": ["2016-04-24"]}
    assert "Titanic (Q44578)" in kg.objects("James Cameron (Q42574)", "director", "<--")
    assert set(kg.homonyms("Titanic")) >= {"Titanic (Q44578)", "Titanic (Q1197729)"}


def test_count_offered_once_per_relation(tok, res):
    st = State()
    run(res, tok, "Dublin -- population --> #", st)
    st.input_ids = [tok.encode("`", add_special_tokens=False)[0]]
    gen = GraphSpanGeneration(st, tok, 0, res, count=True)
    seq = tok.encode("Dublin -- population -->", add_special_tokens=False)
    for i in range(len(seq)):
        allowed(gen, seq[:i], len(tok))
    assert tok.encode(" #", add_special_tokens=False)[0] not in allowed(gen, seq, len(tok))


def test_count_is_off_by_default(tok, res):
    st = State()
    st.input_ids = [tok.encode("`", add_special_tokens=False)[0]]
    gen = GraphSpanGeneration(st, tok, 0, res)
    seq = tok.encode("Dublin -- population -->", add_special_tokens=False)
    for i in range(len(seq)):
        allowed(gen, seq[:i], len(tok))
    assert tok.encode(" #", add_special_tokens=False)[0] not in allowed(gen, seq, len(tok))


# ----------------------------------------------------------------------------- tag spans
def run_tag(res, tok, text, close="</fact>", state=None):
    """Like run(), for spans opened by a tag (<fact>...</fact>) instead of a backtick."""
    vocab = len(tok)
    r = res.with_close(close, lead_space=True)
    state = state or State()
    state.input_ids = tok.encode("<fact>", add_special_tokens=False)
    gen = GraphSpanGeneration(state, tok, 0, r)
    seq = []
    for t in tok.encode(text, add_special_tokens=False):
        ok = allowed(gen, seq, vocab)
        assert t in ok, f"{tok.decode([t])!r} not allowed after {tok.decode(seq)!r}"
        seq.append(t)
        if gen.done:
            break
    while not gen.done:
        ok = allowed(gen, seq, vocab)
        if gen.done:
            break
        assert len(ok) == 1, f"{len(ok)} tokens allowed after {tok.decode(seq)!r}"
        seq.append(ok.pop())
    return tok.decode(seq), state


def test_tag_fact_with_and_without_leading_space(tok, res):
    for lead in ("", " "):
        out, st = run_tag(res, tok, lead + "Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01</fact>\n")
        assert out.startswith(lead + "Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01</fact>"), out
        assert facts(st) == [("Titanic (Q44578)", "instance of", "film"),
                             ("Titanic (Q44578)", "publication date", "1997-11-01")]


def test_tag_sentinels_close_with_the_tag(tok, res):
    out, st = run_tag(res, tok, "James Cameron (Q42574) -- spouse --> Gale Anne Hurd , Kathryn Bigelow ,")
    assert out.endswith(", no further records</fact>"), out
    out, st = run_tag(res, tok, "Titanic | Titanic (Q44578) | Titanic (Q1197729) |", close="</ent>")
    assert out.endswith("| Titanic (no further records)</ent>"), out


def test_tag_span_rejects_a_backtick_closer(tok, res):
    with pytest.raises(AssertionError):
        run_tag(res, tok, "Titanic (Q44578)`")


def test_tag_opened_by_a_bridge_token(tok, res):
    # Qwen writes "<ent" + ">Ti": the span starts with the bytes after ">"
    st = State()
    st.bridge_tail = "Ti"
    vocab = len(tok)
    r = res.with_close("</ent>", lead_space=True)
    st.input_ids = tok.encode("<ent>", add_special_tokens=False)
    gen = GraphSpanGeneration(st, tok, 0, r)
    seq = []
    for t in tok.encode("tanic (Q44578)</ent>", add_special_tokens=False):
        assert t in allowed(gen, seq, vocab), tok.decode(seq)
        seq.append(t)
    allowed(gen, seq, vocab)
    assert gen.done
    assert st.kg["refs"] == ["Titanic (Q44578)"] and st.bridge_tail == ""


def test_bridge_open_detection_is_case_insensitive(tok):
    from refactx.generate import PatternConstrainedState
    st = PatternConstrainedState.__new__(PatternConstrainedState)
    st.tokenizer, st.ignore_case = tok, True
    st.token_ids = tok.encode("records)</ent>  \n<ent>Atonement", add_special_tokens=False)[:-2]
    assert tok.decode(st.token_ids[-1:]) == ">A"
    assert st._bridge_open(tok.decode(st.token_ids).lower(), "<ent>") and st.bridge_tail == "A"


def test_qualifier_of_a_fact_read_before(tok, res):
    # as in the trie (qualifier lines are leaves of their own): after a plain read,
    # the fact can be reached again only to read a qualifier not read yet
    st = State()
    run(res, tok, "Dublin -- population --> 553165`", st)
    out, st = run(res, tok, "Dublin -- population --> 553165 @ point in time --> 2016-04-24`", st)
    assert st.generated_triples_str[-1].endswith("@ point in time --> 2016-04-24`")
    with pytest.raises(AssertionError):  # a plain re-read is not allowed
        run(res, tok, "Dublin -- population --> 553165`", st)
    with pytest.raises(AssertionError):  # nor the same qualifier twice
        run(res, tok, "Dublin -- population --> 553165 @", st)
