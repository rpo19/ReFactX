"""Tests for the Vadalog <rule> mode and the full mode (refactx.rules)."""
import math
import os

import pytest

from refactx.rules.vadalog_constraint import VadalogRuleConstraint

SCHEMA = {"own": ("entity", "entity", "number"), "role": ("entity", "entity", "role"),
          "control": ("entity", "entity")}
CONSTS = {"entity": ["Acme", "Beta SPA", 'Q "x"'], "role": ["ceo", "director"]}


@pytest.fixture(scope="module")
def c():
    return VadalogRuleConstraint(SCHEMA, CONSTS)


GOOD = [
    'owner_count(Y, N) :- own(X, Y, P), N = count(X).',
    ' top(Y, M) :- own(X, Y, P), M = max(P).',
    'owner_of_owner(X, Z) :- own(X, Y, P), own(Y, Z, Q).',
    'maj(X, Y) :- own(X, Y, P), P > 50.',
    'q(X) :- control(X, "Acme").',
    'q(X) :- own(X, "Q \\"x\\"", _).',
    'ind(X, Y) :- control(X, Y), not own(X, Y, _).',
    'ceo_of(X, Y) :- role(X, Y, "ceo").',
    'tot(X, S) :- own(X, Y, P), S = sum(P).',
    'n(N) :- control("Acme", Y), N = count(Y).',
]

BAD = {  # rule -> the prefix at which it is blocked
    'q(X) :- owns(X, Y, P).': 'q(X) :- owns',                      # unknown predicate
    'q(X) :- own(X, Y).': 'q(X) :- own(X, Y)',                      # arity
    'q(X, Z) :- own(X, Y, P).': 'q(X, Z) :- own(X, Y, P).',         # unbound head var
    'q(X) :- own(X, Y, P), Y > 3.': 'q(X) :- own(X, Y, P), Y >',    # order on entities
    'q(X) :- own(X, Y, P), control(P, Y).': 'q(X) :- own(X, Y, P), control(P',  # type clash
    'q(X) :- control(X, "Nope").': 'q(X) :- control(X, "N',         # unknown entity
    'q(X) :- role(X, Y, "cfo").': 'q(X) :- role(X, Y, "cf',         # unknown role
    'own(X, Y) :- control(X, Y).': 'own(',                          # existing predicate
    'q(X) :- control(X, Y), not own(Z, Y, _).': 'q(X) :- control(X, Y), not own(Z',  # unsafe
    # sum needs a bound number: with only entities bound, `sum(` itself is refused
    'q(X, N) :- control(X, Y), N = sum(Y).': 'q(X, N) :- control(X, Y), N = s',
    'q(X) :- control(X, Y), N = count(Y).': 'q(X) :- control(X, Y), N',  # agg not in head
}


GOOD.append('is_owned(Y) :- own(X, Y, P).')     # is_* is a plain name: <kg> uses arrows


@pytest.mark.parametrize("rule", GOOD)
def test_accepts_valid_rules(c, rule):
    assert c.accepts(rule)
    # every prefix of a valid rule must be completable
    subset = c.initial
    for ch in rule[:-1]:
        subset = c.step(subset, ch)
        assert c.can_complete(subset)


@pytest.mark.parametrize("rule,blocked_at", BAD.items())
def test_rejects_invalid_rules_at_the_right_char(c, rule, blocked_at):
    assert not c.accepts(rule)
    assert rule[:c.first_error(rule) + 1] == blocked_at


def test_body_offers_only_schema_and_bound_vars(c):
    s = c.consume(c.initial, "q(X, Y) :- own(X, Y, P), ")
    chars = c.next_chars(s)
    assert {"o", "r", "c", "n", "X", "Y", "P"} <= chars
    assert "Z" not in chars and "Q" not in chars


def test_fixed_head():
    c = VadalogRuleConstraint(SCHEMA, CONSTS, head="owner_count", head_arity=2,
                              variables="XYNP", max_body_literals=2)
    assert c.accepts("owner_count(Y, N) :- own(X, Y, P), N = count(X).")
    assert not c.accepts("other(Y, N) :- own(X, Y, P), N = count(X).")
    assert not c.accepts("owner_count(Y) :- own(X, Y, P).")
    assert c.generate(limit=3)


# ------------------------------------------------------------------ VadalogKG
vadalog = pytest.importorskip("vadalog")


@pytest.fixture()
def kg():
    from refactx.rules.vadalog_kg import VadalogKG
    program = """
    ctl(X, X) :- own(X, Y, P).
    ctl(X, Y) :- ctl(X, Z), own(Z, Y, P), S = msum(P, <Z>), S > 50.
    control(X, Y) :- ctl(X, Y), X != Y.
    """
    base = {"own": [("a", "b", 60.0), ("b", "c", 30.0), ("a", "c", 25.0), ("d", "c", 45.0)],
            "role": [("p", "a", "ceo")]}
    return VadalogKG(program, base, SCHEMA, ["control"], ["a", "b", "c", "d", "p"],
                     constants={"role": ["ceo"]}, verbose=False)


def test_kg_derives_recursive_control(kg):
    assert sorted(kg.rows("control")) == [("a", "b"), ("a", "c")]   # 25 + 30 > 50
    assert kg.properties("a") == ["control", "is_role", "own"]
    assert kg.properties("c") == ["is_control", "is_own"]
    assert kg.get("c", "is_control") == ["a"]


def test_add_rule_registers_a_new_relation(kg):
    res = kg.add_rule("n_owners(Y, N) :- own(X, Y, P), N = count(X).")
    assert res.ok and res.registered and res.types == ("entity", "number")
    assert "n_owners" in kg.properties("c") and kg.get("c", "n_owners") == ["3"]
    assert "n_owners" in kg.schema()
    # a later rule may use it
    assert kg.add_rule("crowded(Y) :- n_owners(Y, N), N > 2.").rows == [("c",)]
    kg.reset_rules()
    assert "n_owners" not in kg.schema() and "n_owners" not in kg.properties("c")


@pytest.mark.parametrize("rule,error", [
    ("q(X) :- nope(X).", "unknown predicate"),
    ("q(X, Z) :- own(X, Y, P).", "not bound"),
    ("own(X, Y) :- control(X, Y).", "already a predicate"),
])
def test_add_rule_errors(kg, rule, error):
    res = kg.add_rule(rule)
    assert not res.ok and error in res.error and not res.registered


# ------------------------------------------------------- token-level <rule>
def _tokenizer():
    from transformers import AutoTokenizer
    name = os.environ.get("REFACTX_TEST_TOKENIZER", "gpt2")
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # pragma: no cover - offline
        pytest.skip("tokenizer unavailable: %s" % exc)


def test_token_mask_allows_gold_tokenization(kg):
    from refactx.rules.token_mask import SortedVocab
    tok = _tokenizer()
    vocab = SortedVocab(tok)
    c = kg.rule_constraint()
    rule = ' n(N) :- control("a", Y), N = count(Y).'
    subset, cc = c.initial, {}
    for tid in tok.encode(rule):
        allowed = set(vocab.allowed(c, subset, cc))
        assert tid in allowed, (tok.decode([tid]), rule)
        for other in list(allowed)[:50]:           # soundness on a sample
            assert c.can_complete(c.consume(subset, vocab.spelling[other]))
        subset = c.consume(subset, vocab.spelling[tid])
    assert c.accepting(subset)


def test_rule_generation_runs_vadalog_and_forces_result(kg):
    torch = pytest.importorskip("torch")
    from refactx.generate import PatternConstrainedState
    from refactx.index import DictIndex
    from refactx.rules.generation import RuleGeneration
    tok = _tokenizer()
    state = PatternConstrainedState(tok, DictIndex(), DictIndex())
    gen = RuleGeneration(state, tok, 0, kg=kg)
    seq = tok.encode(' big(X) :- own(X, "c", P), P > 40.')
    vocab = len(tok)
    for i in range(len(seq)):                       # every gold token is allowed
        mask = torch.full((1, vocab), -math.inf)
        gen.constrain(seq[:i], mask, 0)
        assert mask[0, seq[i]] == 0
    forced = []
    while not gen.done:                             # then the tail is forced
        mask = torch.full((1, vocab), -math.inf)
        gen.constrain(seq + forced, mask, 0)
        allowed = (mask[0] == 0).nonzero().flatten().tolist()
        assert len(allowed) == 1
        forced.append(allowed[0])
    tail = tok.decode(forced)
    assert tail.startswith(" </rule>") and 'big("d")' in tail and "<result>" in tail
    assert gen.result.ok and "big" in kg.schema()



def test_rule_generation_refuses_a_renamed_repeat(kg):
    """A rule equal to an earlier one of the same answer up to the head name
    cannot be completed; changing the body still can."""
    torch = pytest.importorskip("torch")
    from refactx.generate import PatternConstrainedState
    from refactx.index import DictIndex
    from refactx.rules.generation import RuleGeneration
    tok = _tokenizer()
    state = PatternConstrainedState(tok, DictIndex(), DictIndex())
    first = RuleGeneration(state, tok, 0, kg=kg)
    first._finish(' big(X) :- own(X, "c", P), P > 40.')
    key = RuleGeneration.rule_key
    assert key(" big(X) :- a(X).") == key("big2(X) :- a(X).")
    assert key('q(X) :- a(X, "u, v (w)"), b(X).') == key('r(X) :- b(X), a(X, "u, v (w)"), b(X).')
    assert key("q(X) :- a(X).") != key("q(X, Y) :- a(X), b(Y).")
    gen = RuleGeneration(state, tok, 0, kg=kg)
    dot = tok.encode(".")[0]
    mask = torch.full((1, len(tok)), -math.inf)
    gen.constrain(tok.encode(' big2(X) :- own(X, "c", P), P > 40'), mask, 0)
    assert mask[0, dot] == -math.inf and gen.blocked >= 1
    assert (mask[0] == 0).sum() > 0                  # e.g. more digits, ", "
    mask = torch.full((1, len(tok)), -math.inf)
    gen.constrain(tok.encode(' big2(X) :- own(X, "c", P), P > 41'), mask, 0)
    assert mask[0, dot] == 0
    # repeating a literal does not make it a new rule; when finishing is the
    # only option left, the block is closed without running the rule
    RuleGeneration(state, tok, 0, kg=kg)._finish(' t(X) :- own(X, "c", P), P > 1000.')
    gen = RuleGeneration(state, tok, 0, kg=kg, constraint_kwargs=dict(max_body_literals=3, max_number_digits=4))
    mask = torch.full((1, len(tok)), -math.inf)       # 4 digits, 3 literals: only "." is left
    gen.constrain(tok.encode(' t2(X) :- own(X, "c", P), P > 1000, P > 1000'), mask, 0)
    assert gen.error == "repeat" and (mask[0] == 0).sum() == 1


def test_rule_generation_interrupts_a_too_long_rule(kg):
    """No limits in the constraint: a rule past ``max_rule_tokens`` is closed
    with an error the model can read."""
    torch = pytest.importorskip("torch")
    from refactx.generate import PatternConstrainedState
    from refactx.index import DictIndex
    from refactx.rules.generation import RuleGeneration
    tok = _tokenizer()
    state = PatternConstrainedState(tok, DictIndex(), DictIndex())
    seq = tok.encode(" q(X) :- " + ", ".join(["own(X, Y, P)"] * 10))
    gen = RuleGeneration(state, tok, 0, kg=kg, max_rule_tokens=len(seq))
    mask = torch.full((1, len(tok)), -math.inf)
    gen.constrain(seq[:-1], mask, 0)                 # still within the budget
    assert gen.error is None and (mask[0] == 0).sum() > 1
    mask = torch.full((1, len(tok)), -math.inf)
    gen.constrain(seq, mask, 0)
    assert gen.error == "too long" and (mask[0] == 0).sum() == 1
    forced = [(mask[0] == 0).nonzero().item()]
    while not gen.done:
        mask = torch.full((1, len(tok)), -math.inf)
        gen.constrain(seq + forced, mask, 0)
        forced.append((mask[0] == 0).nonzero().item())
    assert "interrupted" in tok.decode(forced)


def test_rule_generation_reads_only_new_characters(kg):
    """The automaton state is carried from token to token, and matches a
    full re-read of the rule."""
    from refactx.generate import PatternConstrainedState
    from refactx.index import DictIndex
    from refactx.rules.generation import RuleGeneration
    tok = _tokenizer()
    gen = RuleGeneration(PatternConstrainedState(tok, DictIndex(), DictIndex()), tok, 0, kg=kg)
    c = gen.constraint
    text = ""
    for piece in [" big(X)", " :- own(X,", ' "c", P', "), P > 4", "0."]:
        text += piece
        assert gen._state_of(text) == c.consume(c.initial, text)
    assert gen._state_of(" q(") == c.consume(c.initial, " q(")     # not a continuation


def test_no_equality_on_aggregate_result(kg):
    """Vadalog rejects `N == x` after `N = agg(...)` ("assigned twice")."""
    c = kg.rule_constraint()
    assert not c.accepts(' q(X, N) :- own(X, Y, P), N = count(Y), N == 2.')
    assert c.accepts(' q(X, N) :- own(X, Y, P), N = count(Y), N != 2.')
    assert c.accepts(' q(X, N) :- own(X, Y, P), N = count(Y), N > 2.')
    assert c.accepts(' q(X, N) :- own(X, Y, P), P == 2, N = count(Y).')
    for r in [' q(X, N) :- own(X, Y, P), N = count(Y), N != 2.',
              ' q(X, N) :- own(X, Y, P), N = sum(P), N > P.']:
        assert kg.evaluate(r).ok



def test_token_mask_cache_and_name_shortcut_are_exact(kg):
    """The cached first-token mask and the head-name shortcut give the same
    tokens as the full walk; registering a rule changes the signature."""
    from refactx.rules.token_mask import SortedVocab
    vocab = SortedVocab(_tokenizer())
    c = kg.rule_constraint()
    assert set(vocab.allowed(c, c.initial)) == set(vocab.allowed_slow(c, c.initial))
    c2 = kg.rule_constraint()
    assert c2.signature == c.signature
    vocab.allowed(c2, c2.initial)
    assert vocab.hits >= 1                                   # same KG state: cache hit
    for prefix in [" n", " ow", " own", " is_", " count", " " + "a" * 31, " q1_"]:
        sub = c.consume(c.initial, prefix)
        assert set(vocab.allowed(c, sub)) == set(vocab.allowed_slow(c, sub)), prefix
    kg.add_rule('cache_probe(X) :- own(X, "b", P).')
    try:
        c3 = kg.rule_constraint()
        assert c3.signature != c.signature                   # new relation: new KG state
        assert set(vocab.allowed(c3, c3.initial)) == set(vocab.allowed_slow(c3, c3.initial))
    finally:
        kg.reset_rules()


def test_segments():
    from refactx.rules.full_mode import segments
    text = ("I check. <kg> <a> <own> <b> . </kg>\nthen <rule> q(X) :- own(X, \"b\", _). </rule>\n"
            "<result> 1 fact: q(\"a\") </result>\n<answer>\n[\"a\"]\n</answer>")
    kinds = [k for k, _ in segments(text)]
    assert kinds == ["free", "kg", "free", "rule", "free", "result", "free", "answer"]


def test_aggregates_count_distinct_values():
    """count/sum range over distinct values, not over body matches."""
    from refactx.rules.vadalog_kg import VadalogKG
    base = {"own": [("a", "b", 60.0), ("a", "c", 10.0), ("d", "b", 10.0)],
            "role": [("p", "a", "ceo"), ("p", "a", "director"), ("q", "a", "ceo")]}
    kg = VadalogKG("", base, SCHEMA, [], ["a", "b", "c", "d", "p", "q"],
                   constants={"role": ["ceo", "director"]}, verbose=False)
    assert kg.evaluate('n(N) :- role(X, "a", _), N = count(X).').rows == [(2,)]
    assert kg.evaluate('n(N) :- role(X, "a", R), N = count(X).').rows == [(2,)]
    # a join that repeats X: still 2 distinct owners of something owned by a
    assert kg.evaluate('n(N) :- own(X, Y, P), own("a", Y, Q), N = count(X).').rows == [(2,)]
    # sum keeps one value per distinct contribution (Y), even if P repeats
    assert kg.evaluate('s(S) :- own("a", Y, P), S = sum(P).').rows == [(70,)]
    assert kg.evaluate('s(S) :- own(X, Y, P), S = sum(P).').rows == [(80,)]
    res = kg.add_rule('k(N) :- role(X, "a", _), N = count(X).')
    assert res.executed == 'k(N) :- role(X, "a", _), N = count(X, <X>).'
    assert dict(kg.session_rules)["k"] == res.executed          # exported as executed
    # `_` must not become a contributor (it is parsed as a variable `_<n>`)
    assert kg.evaluate('s(X, S) :- own(X, Y, P), role(_, X, _), S = sum(P).').rows == [("a", 70)]
    assert kg.evaluate('v(A) :- own(X, "b", P), role(_, X, _), A = avg(P).').rows == [(60,)]


# ------------------------------------------------------- several aggregates
MULTI_SCHEMA = {"own": ("entity", "entity", "number"), "role": ("entity", "entity", "string")}
MULTI_BASE = {"own": [("a", "b", 30.0), ("a", "c", 30.0), ("d", "b", 40.0)],
              "role": [("a", "b", "ceo"), ("a", "b", "auditor"), ("a", "c", "ceo")]}


@pytest.mark.parametrize("rule", [
    'q(X, N, T) :- own(X, Y, P), N = count(Y), T = sum(P).',
    'q(X, N, T, M) :- own(X, Y, P), N = count(Y), T = sum(P), M = max(P).',
    'q(X, N, M) :- role(X, Y, R), N = count(Y), M = count(R), N > 1.',
])
def test_several_aggregates_are_accepted(rule):
    c = VadalogRuleConstraint(MULTI_SCHEMA, {"entity": ["a", "b", "c", "d"], "string": ["ceo"]})
    assert c.first_error(" " + rule) is None and c.accepts(" " + rule)


@pytest.mark.parametrize("rule,blocked_at", [
    # an aggregate result is not a join variable, nor the argument of another aggregate
    ('q(X, N) :- own(X, Y, P), N = count(Y), own(X, Y, N).', 'q(X, N) :- own(X, Y, P), N = count(Y), own(X, Y, N'),
    ('q(X, N, M) :- own(X, Y, P), N = count(Y), M = max(N).', 'q(X, N, M) :- own(X, Y, P), N = count(Y), M = max(N'),
])
def test_aggregate_results_are_not_reused(rule, blocked_at):
    c = VadalogRuleConstraint(MULTI_SCHEMA, {"entity": ["a", "b", "c", "d"]})
    assert c.first_error(" " + rule) == len(" " + blocked_at) - 1


def test_several_aggregates_have_set_semantics():
    """Two equal stakes both count in the sum; two roles in one company count once."""
    pytest.importorskip("vadalog")
    from refactx.rules.vadalog_kg import VadalogKG
    kg = VadalogKG("", MULTI_BASE, MULTI_SCHEMA, [], ["a", "b", "c", "d"],
                   constants={"string": ["ceo", "auditor"]}, verbose=False)
    res = kg.evaluate("q(X, N, T, M) :- own(X, Y, P), N = count(Y), T = sum(P), M = max(P).")
    assert res.ok and sorted(res.rows) == [("a", 2, 60.0, 30.0), ("d", 1, 40.0, 40.0)]
    res = kg.evaluate("r(X, N, M) :- role(X, Y, R), N = count(Y), M = count(R).")
    assert res.ok and sorted(res.rows) == [("a", 2, 2)]


# ------------------------------------------------------------ <kg>: arrow facts
def test_kg_relations_have_a_direction(kg):
    assert kg.relations_of("a") == [("control", "-->"), ("own", "-->"), ("role", "<--")]
    assert kg.relations_of("c") == [("control", "<--"), ("own", "<--")]
    assert kg.objects("c", "control", "<--") == ["a"]
    assert sorted(kg.objects("a", "own", "-->")) == ["b", "c"]


def test_a_relation_named_is_x_wins_over_the_inverse(kg):
    res = kg.add_rule("is_own(X, Y) :- own(Y, X, P).")
    assert res.ok and res.registered
    assert kg.get("b", "is_own") == ["a"]            # the rule, i.e. what owns b
    assert "is_own" in kg.properties("b")
    kg.reset_rules()


def _walk_kg(kg, text, **kw):
    """Feed ``text`` token by token to a <kg> block; every token must be allowed."""
    torch = pytest.importorskip("torch")
    from refactx.generate import KnowledgeGraphGeneration, PatternConstrainedState
    from refactx.index import DictIndex
    from refactx.rules.full_mode import KG_CLOSE, build_entity_index, kg_callbacks
    tok = _tokenizer()
    state = PatternConstrainedState(tok, DictIndex(), DictIndex())
    get_relations, get_objects = kg_callbacks(kg)
    gen = KnowledgeGraphGeneration(state, tok, 0, build_entity_index(tok, kg.entities()),
                                   get_relations, get_objects, eot=KG_CLOSE, sentinel=True,
                                   fact_format="arrow", **kw)
    seq = tok.encode(text)
    for i in range(len(seq)):
        mask = torch.full((1, len(tok)), -math.inf)
        gen.constrain(seq[:i], mask, 0)
        assert mask[0, seq[i]] == 0, (tok.decode(seq[:i]), tok.decode([seq[i]]))
    return gen, seq


@pytest.mark.parametrize("text,hop", [
    (" a -- own --> b </kg>\n", ("a", "own -->", "b")),
    (" c -- control <-- a </kg>\n", ("c", "control <--", "a")),        # read backwards
    (" a -- control --> c </kg>\n", ("a", "control -->", "c")),        # derived, not stored
])
def test_kg_block_writes_arrow_facts(kg, text, hop):
    import torch
    gen, seq = _walk_kg(kg, text)
    mask = torch.full((1, 100000), -math.inf)
    gen.constrain(seq, mask, 0)
    assert gen.done
    path = gen.generated_path_metadata[-1][0]
    assert (path["entity"], path["relation"], path["object"]) == hop


def test_kg_block_refuses_a_fact_that_does_not_exist(kg):
    torch = pytest.importorskip("torch")
    tok = _tokenizer()
    with pytest.raises(AssertionError):
        _walk_kg(kg, " b -- own --> a </kg>\n")                         # b owns only c


def _cap_run(cap, tok, prompt, text, max_steps=60):
    """Feed ``text`` token by token (as generation does), then follow the forced
    tokens; returns (forced text, last scores row)."""
    import torch
    ids, row = list(prompt), None
    for t in tok.encode(text, add_special_tokens=False):
        row = cap(torch.tensor([ids]), torch.zeros(1, len(tok)))[0]
        ids.append(t)
    forced = []
    for _ in range(max_steps):
        row = cap(torch.tensor([ids + forced]), torch.zeros(1, len(tok)))[0]
        allowed = (row > -float("inf")).nonzero().flatten().tolist()
        if len(allowed) != 1:
            break
        forced.append(allowed[0])
    return tok.decode(forced), row


def test_tool_call_cap_forces_answer():
    from refactx.rules.full_mode import ToolCallCap, KG_CLOSE
    tok = _tokenizer()
    prompt = tok.encode("Q?", add_special_tokens=False)
    kg = "<kg> a -- r --> b" + KG_CLOSE
    rule = "<rule> n(X) :- r(X, _). </rule>\n<result> 3 facts </result>\n"
    cap = lambda: ToolCallCap(tok, len(prompt), max_calls=3)
    c = cap()
    forced, _ = _cap_run(c, tok, prompt, kg)
    assert forced == "" and not c.fired and c.calls[0] == 1
    c = cap()
    forced, _ = _cap_run(c, tok, prompt, kg + "ok\n" + kg + "x")
    assert forced == "" and c.calls[0] == 2                   # not right after a close
    c = cap()
    forced, row = _cap_run(c, tok, prompt, kg + rule + "ok\n" + kg)   # 2 <kg> + 1 <rule>
    assert forced == "\n<answer>\n" and c.fired[0] and c.calls[0] == 3
    # inside the answer: new tool openings are blocked, "</" (to close it) is not
    for t in ("<", " <"):
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            assert row[ids[0]] == -float("inf")
    close = tok.encode("</answer>", add_special_tokens=False)[0]
    if close not in c.block_ids:
        assert row[close] == 0


def test_tool_call_cap_warning_and_self_answer():
    from refactx.rules.full_mode import ToolCallCap, KG_CLOSE
    tok = _tokenizer()
    prompt = tok.encode("Q?", add_special_tokens=False)
    kg = "<kg> a -- r --> b" + KG_CLOSE
    cap = ToolCallCap(tok, len(prompt), max_calls=4, warn_at=2)
    forced, _ = _cap_run(cap, tok, prompt, kg + kg)           # 2 left -> warning
    assert forced.startswith("[2 tool calls left") and "<" not in forced and cap.warned[0]
    cap = ToolCallCap(tok, len(prompt), max_calls=4, warn_at=2)
    forced, _ = _cap_run(cap, tok, prompt, kg + kg + forced + kg)   # warned once only
    assert forced == "" and cap.calls[0] == 3 and not cap.fired
    # an answer the model opens itself also blocks new tools
    cap = ToolCallCap(tok, len(prompt), max_calls=4)
    _, row = _cap_run(cap, tok, prompt, kg + "<answer>\n")
    assert all(row[i] == -float("inf") for i in cap.block_ids) and not cap.fired




def test_count_only_result_for_every_head():
    from refactx.rules.vadalog_kg import RuleResult
    binary = RuleResult("r", head="n", arity=2, rows=[("a", 1), ("b", 2)], ok=True)
    unary = RuleResult("r", head="ans", arity=1, rows=[("x",), ("y",)], ok=True)
    assert binary.summary(0) == "2 facts" and unary.summary(0) == "2 facts"


FORCED = object()


def _drive(processor, tok, script, extra=()):
    """Run a full-mode answer through ``processor`` (and ``extra`` processors)
    without a model.  ``script`` alternates model text (every token must be
    allowed) and ``FORCED`` (follow the forced tokens until generation is free).
    Returns (text, forced pieces)."""
    import torch
    ids = tok.encode("Q?", add_special_tokens=False)
    forced_pieces, vocab = [], len(tok)

    memo = {}

    def step():                     # the processors see each length once, as in generate()
        if len(ids) not in memo:
            scores = processor(torch.tensor([ids]), torch.zeros(1, vocab))
            for p in extra:
                scores = p(torch.tensor([ids]), scores)
            memo[len(ids)] = (scores[0] > -float("inf")).nonzero().flatten().tolist()
        return memo[len(ids)]

    for piece in script:
        if piece is FORCED:
            got = []
            while True:
                allowed = step()
                if len(allowed) != 1:
                    break
                got.append(allowed[0])
                ids.append(allowed[0])
            forced_pieces.append(tok.decode(got))
            continue
        for t in tok.encode(piece, add_special_tokens=False):
            allowed = step()
            assert t in allowed, (tok.decode(ids[-8:]), tok.decode([t]))
            ids.append(t)
    return tok.decode(ids), forced_pieces


def _show_processor(kg, tok):
    from refactx.rules.full_mode import build_full_mode_processor
    return build_full_mode_processor(tok, kg, kg_mode=False, rule_kwargs=dict(show_results=0))


RULE = ' big(X) :- own(X, "c", P), P > 20.'          # a, b, d: 3 facts


def test_show_lists_rows_of_a_registered_head(kg):
    tok = _tokenizer()
    _, forced = _drive(_show_processor(kg, tok), tok,
                       ["Rule.\n<rule>", RULE, FORCED, "<show>", " big[:2]", FORCED])
    assert forced[0].strip().startswith("</rule>") and "<result> 3 facts </result>" in forced[0]
    assert forced[1].startswith(" </show>") and "3 facts, 1-2: " in forced[1]
    assert "and 1 more" in forced[1]
    kg.reset_rules()
    _, forced = _drive(_show_processor(kg, tok), tok,
                       ["<rule>", RULE, FORCED, "<show>", " big[1:3]", FORCED])
    assert "3 facts, 2-3: " in forced[1] and "more" not in forced[1]


def test_show_and_answer_refuse_unregistered_heads(kg):
    tok = _tokenizer()
    for opener, name in (("<show>", " own[:2]"), ("<show>", " control[:2]"),
                         ("<show>", " bigg[:2]"), ("\n<answer> @", "own </answer>")):
        kg.reset_rules()                                  # stored / derived / not a head
        with pytest.raises(AssertionError):
            _drive(_show_processor(kg, tok), tok, ["<rule>", RULE, FORCED, opener, name])
    kg.reset_rules()
    _drive(_show_processor(kg, tok), tok, ["<rule>", RULE, FORCED, "<show>", " big[:2]"])
    # with no rule yet, <show> is closed with an error
    kg.reset_rules()
    _, forced = _drive(_show_processor(kg, tok), tok, ["<show>", FORCED])
    assert "error: no relation defined by a rule yet" in forced[0]


def test_answer_by_reference_is_composed_by_the_system(kg):
    from refactx.rules.full_mode import Trace
    tok = _tokenizer()
    proc = _show_processor(kg, tok)
    text, _ = _drive(proc, tok, ["<rule>", RULE, FORCED, "\n<answer> @", "big", " </answer>"])
    state = proc.states[0, 0]
    rules = [g for g in state.generation_history if g.__class__.__name__ == "RuleGeneration"]
    t = Trace("q", text[len("Q?"):], rules=rules, kg=kg)
    assert t.answer_head == "big" and sorted(t.answer_values) == ["a", "b", "d"]
    assert Trace("q", '<answer>\n["x"]\n</answer>').answer_values is None
    # a binary head cannot be the answer (its rows are not the answers)
    kg.reset_rules()
    with pytest.raises(AssertionError):
        _drive(_show_processor(kg, tok), tok,
               ["<rule>", ' own2(X, Y) :- own(X, Y, P).', FORCED, "\n<answer> @", "own2 </answer>"])


def test_show_counts_in_the_budget(kg):
    from refactx.rules.full_mode import ToolCallCap
    tok = _tokenizer()
    proc = _show_processor(kg, tok)
    cap = ToolCallCap(tok, len(tok.encode("Q?", add_special_tokens=False)), max_calls=2)
    _, forced = _drive(proc, tok, ["<rule>", RULE, FORCED, "<show>", " big[:1]", FORCED],
                       extra=[cap])
    assert forced[1].endswith("</result>\n\n<answer>\n") and cap.fired[0] and cap.calls[0] == 2


def test_dead_end_guard_ends_the_answer_instead_of_crashing():
    import torch
    from refactx.rules.full_mode import DeadEndGuard
    tok = _tokenizer()
    ids = torch.tensor([tok.encode("Q? <kg> a", add_special_tokens=False)])
    guard = DeadEndGuard(tok, 2)
    scores = torch.full((1, len(tok)), -float("inf"))
    out = guard(ids, scores)
    assert torch.isfinite(out).sum() == 1 and out[0, guard.end_id] == 0
    assert guard.events and guard.events[0]["tail"].endswith("a")
    ok = torch.zeros(1, len(tok))
    assert torch.equal(guard(ids, ok.clone()), ok) and len(guard.events) == 1


def test_turn_ends_after_the_answer_and_forced_tokens_survive_the_block():
    import torch
    from refactx.rules.full_mode import DeadEndGuard, ToolCallCap
    tok = _tokenizer()
    ids = tok.encode('Q? <answer>\n["x"]\n</answer>', add_special_tokens=False)
    guard = DeadEndGuard(tok, 2)
    out = guard(torch.tensor([ids]), torch.zeros(1, len(tok)))
    assert torch.isfinite(out).sum() == 1 and out[0, guard.end_id] == 0 and not guard.events
    # after <answer> the cap blocks "<", but not a "<" that a constraint forces
    cap = ToolCallCap(tok, 2, max_calls=5)
    ids = tok.encode("Q? <answer> x", add_special_tokens=False)
    forced = torch.full((1, len(tok)), -float("inf"))
    forced[0, cap.block_ids[0]] = 0
    out = cap(torch.tensor([ids]), forced.clone())
    assert out[0, cap.block_ids[0]] == 0
    out = cap(torch.tensor([ids + [5]]), torch.zeros(1, len(tok)))
    assert all(out[0, i] == -float("inf") for i in cap.block_ids)


def test_kg_abbreviations():
    import torch
    from refactx.rules.vadalog_kg import VadalogKG
    base = {"own": [("a", "b", 60.0), ("a", "c", 25.0), ("a", "d", 5.0), ("e", "c", 1.0)],
            "role": [("a", "p", "ceo")]}
    kg = VadalogKG("control(X, Y) :- own(X, Y, P), P > 20.", base, SCHEMA, ["control"],
                   ["a", "b", "c", "d", "e", "p"], constants={"role": ["ceo"]}, verbose=False)
    tok = _tokenizer()

    def facts(walk):
        gen, seq = walk
        if not gen.done:                                                # the step after </kg>
            gen.constrain(seq, torch.full((1, len(tok)), -math.inf), 0)
        assert gen.done
        return [(p[0]["entity"], p[0]["relation"], p[0]["object"]) for p in gen.generated_path_metadata]

    # " ," : the same subject and relation, until "no further records"
    assert facts(_walk_kg(kg, " a -- own --> b , d , c , no further records </kg>\n", abbrev=True)) == [("a", "own -->", "b"), ("a", "own -->", "d"), ("a", "own -->", "c")]
    # " ;" : the same subject, a new relation
    # stop before the end of the list
    assert facts(_walk_kg(kg, " a -- own --> d </kg>\n", abbrev=True)) == [("a", "own -->", "d")]
    # " ;" only with abbrev_semicolon
    with pytest.raises(AssertionError):
        _walk_kg(kg, " c -- own <-- a , e ;", abbrev=True)
    assert facts(_walk_kg(kg, " c -- own <-- a , e ; control <-- a </kg>\n", abbrev=True,
                          abbrev_semicolon=True)) == [("c", "own <--", "a"), ("c", "own <--", "e"), ("c", "control <--", "a")]
    # no object twice, nothing that does not exist; a single fact closes as before
    for bad in (" a -- own --> b , b", " a -- own --> b , e"):
        with pytest.raises(AssertionError):
            _walk_kg(kg, bad, abbrev=True)
    _walk_kg(kg, " e -- own --> c </kg>\n", abbrev=True)
    # at most max_block_facts facts: the second object must close the block
    with pytest.raises(AssertionError):
        _walk_kg(kg, " a -- own --> b , d ,", abbrev=True, max_block_facts=2)


# ------------------------------------------------- position-aware constants
def test_position_constants_block_constants_that_never_occur_there():
    pos = {("control", 0): ["Acme"], ("control", 1): ["Beta SPA"], ("own", 0): []}
    c = VadalogRuleConstraint(SCHEMA, CONSTS, position_constants=pos)
    assert c.accepts('q(X) :- control("Acme", X).')
    assert c.accepts('q(X) :- control(X, "Beta SPA").')
    assert not c.accepts('q(X) :- control(X, "Acme").')            # wrong direction
    assert not c.accepts('q(X) :- control("Beta SPA", X).')
    assert not c.accepts('q(Y) :- own("Acme", Y, P).')             # no constants at all
    assert c.accepts('q(X) :- own(X, "Acme", P).')                 # no entry: type trie
    assert c.accepts('q(X) :- own(X, Y, P), not control(X, "Acme").')   # negation: type trie
    assert c.accepts('q(X) :- control(X, Y), Y != "Acme".')        # comparison: type trie
    assert c.accepts('ceo_of(X, Y) :- role(X, Y, "ceo").')
    plain = VadalogRuleConstraint(SCHEMA, CONSTS)
    assert plain.accepts('q(X) :- control(X, "Acme").')
    assert plain.signature != c.signature


def test_kg_position_tries_follow_the_data_and_registered_rules(kg):
    kg.constraint_kwargs["position_constants"] = True
    c = kg.rule_constraint()
    assert c.accepts('q(Y) :- control("a", Y).')
    assert not c.accepts('q(Y) :- control("c", Y).')               # c is never a controller
    assert c.accepts('q(X) :- control(X, "c").')
    assert not c.accepts('q(X) :- own(X, "a", P).')                # nobody owns a
    assert kg.add_rule('owned(Y) :- own(X, Y, P).').ok
    c = kg.rule_constraint()
    assert c.accepts('q(Y) :- owned("b"), own("b", Y, P).')
    assert not c.accepts('q(Y) :- owned("a"), own("a", Y, P).')
    kg.reset_rules()
    assert ("owned", 0) not in kg.position_tries()
    del kg.constraint_kwargs["position_constants"]
    assert kg.rule_constraint().accepts('q(X) :- own(X, "a", P).')


def test_position_feedback_explains_an_empty_rule(kg):
    kg.constraint_kwargs["position_feedback"] = True
    res = kg.evaluate('q(Y) :- control("c", Y).')
    assert res.ok and not res.rows
    assert res.summary(0) == '0 facts: "c" never occurs as argument 1 of control (it occurs as argument 2)'
    res = kg.evaluate('q(X) :- control(X, "p").')
    assert res.summary(0) == '0 facts: "p" never occurs as argument 2 of control (it does not occur in control)'
    res = kg.evaluate('q(Y) :- control("a", Y), control(Y, "c"), Y != "c", Y != "b".')
    assert res.summary(0) == "0 facts"                              # an empty join: no hint
    assert kg.evaluate('q(X) :- control(X, Y), not control(Y, "a").').summary(0) == "1 fact"
    assert kg.rule_constraint().accepts('q(Y) :- control("c", Y).')   # nothing is blocked
    del kg.constraint_kwargs["position_feedback"]
    assert kg.evaluate('q(Y) :- control("c", Y).').summary(0) == "0 facts"
