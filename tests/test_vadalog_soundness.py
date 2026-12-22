"""Soundness against Vadalog: every rule the constraint lets the model write
is accepted and executed by Vadalog, without errors.

Two checks, on a small KG with every feature of the fragment (several types,
string and entity constants, a derived relation, negation, comparisons,
aggregates):

* **random**: rules sampled by random walks on the automaton (each walk
  picks one of the allowed characters at every step), as a model would
  write them, only without preferences;
* **exhaustive**: every rule up to a bounded size, enumerated breadth-first
  on a reduced alphabet (two variables, one constant per type), so all the
  shapes the grammar allows at that size are covered, not a sample.

A rule may derive no facts (that is not an error); it must never be rejected
by Vadalog's parser or checks, nor by our closed-world checks before it.
"""
import random

import pytest

pytest.importorskip("vadalog")

from refactx.rules.vadalog_kg import VadalogKG  # noqa: E402

SCHEMA = {"own": ("entity", "entity", "number"), "role": ("entity", "entity", "string"),
          "born": ("entity", "date"), "control": ("entity", "entity")}
PROGRAM = "control(X, Y) :- own(X, Y, P), P > 50.\n"
BASE = {"own": [("a", "b", 60.0), ("b", "c", 30.0), ("a", "c", 30.0), ("d", "c", 45.0)],
        "role": [("p", "a", "ceo"), ("p", "b", "director"), ("q", "a", "ceo")],
        "born": [("p", "1970-05-01"), ("q", "1981-02-11")]}
ENTITIES = ["a", "b", "c", "d", "p", "q"]


@pytest.fixture(scope="module")
def kg():
    return VadalogKG(PROGRAM, BASE, SCHEMA, ["control"], ENTITIES,
                     constants={"string": ["ceo", "director"], "date": ["1970-05-01"]},
                     constraint_kwargs=dict(ordered_types=("number", "date")),
                     verbose=False)


def _sample(c, rnd, max_len=140):
    """One random walk to an accepted rule (None if it gets too long)."""
    sub, text = c.initial, ""
    while not c.accepting(sub):
        chars = sorted(c.next_chars(c._eps(sub)))
        assert chars, "dead end after %r" % text
        # end soon once possible, and do not write endless names or numbers
        if "." in chars and rnd.random() < 0.35:
            ch = "."
        elif "(" in chars and rnd.random() < 0.5:
            ch = "("
        elif '"' in chars and text.count('"') % 2 and rnd.random() < 0.5:
            ch = '"'
        else:
            ch = rnd.choice(chars)
        sub = c.step(sub, ch)
        text += ch
        assert sub, "offered a dead character after %r" % text
        if len(text) > max_len:
            return None
    return text


def _run(kg, rule):
    res = kg.evaluate(rule.strip(), register=False)
    assert res.ok, "Vadalog refused an accepted rule: %r -> %s" % (rule, res.error)
    return res


@pytest.mark.parametrize("seed", range(10))
def test_random_accepted_rules_run_in_vadalog(kg, seed):
    rnd = random.Random(seed)
    c = kg.rule_constraint(variables="XYZPNM")
    done = 0
    while done < 30:
        rule = _sample(c, rnd)
        if rule is None:
            continue
        _run(kg, rule)
        done += 1


def _choices(c, sub):
    """The grammar tokens that may come next, one representative per class:
    every predicate and fixed token, the number 50, the first constant of each type."""
    from refactx.rules.vadalog_constraint import ConstSpec, FixedSpec, NumSpec, PredSpec
    out = set()
    for frame, env, spec in c._eps(sub):
        if spec is not None:
            continue
        for s in c.next_tokens(frame, env):
            if isinstance(s, FixedSpec):
                out.add(s.token)
            elif isinstance(s, PredSpec):
                out.update(p + "(" for p in c.schema)
            elif isinstance(s, NumSpec):
                out.add("50")
            elif isinstance(s, ConstSpec) and s.ctype in c.tries:
                node, name = c.tries[s.ctype], ""
                while node["end"] is None:                    # the first value of the trie
                    ch = sorted(node["next"])[0]
                    name, node = name + ch, node["next"][ch]
                out.add('"%s"' % name)
    return sorted(out)


def _enumerate(c):
    """Every accepted rule within the constraint's bounds (depth first: little memory)."""
    rules = set()

    def walk(sub, text):
        if c.accepting(sub):
            rules.add(text)
        for tok in _choices(c, sub):
            nxt = c.consume(sub, tok)
            if nxt:
                walk(nxt, text + tok)
    walk(c.initial, "")
    return rules


@pytest.mark.parametrize("variables,arity,max_literals", [("XY", 1, 2), ("XY", 2, 2), ("XYZ", 1, 2)])
def test_all_small_rules_run_in_vadalog(kg, variables, arity, max_literals):
    """Every accepted rule up to the bound, on a reduced alphabet (two or three
    variables, every predicate, one number and one constant per type): all the
    shapes the grammar allows at that size, about 10^4-10^5 rules."""
    c = kg.rule_constraint(variables=variables, head="q", head_arity=arity, leading_space=False,
                           max_body_literals=max_literals)
    rules = _enumerate(c)
    assert len(rules) > 10000
    kinds = {k: any(k in r for r in rules) for k in ("not ", "count(", "sum(", " > ", '"', "50")}
    assert all(kinds.values()), kinds             # every construct is exercised
    for rule in rules:
        _run(kg, rule)
