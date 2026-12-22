"""Without limits the constraint has no dead ends: every non-empty state is
completable, so ``can_complete`` needs no search.

Oracle: the search-based ``can_complete`` of the same constraint with a finite
but generous body limit.  A completion never needs more than one literal per
unbound head variable plus one, so if the oracle finds none with five literals
to spare, the state is a genuine dead end.
"""
import random

import pytest

from refactx.rules.vadalog_constraint import VadalogRuleConstraint

SCHEMA = {
    "own": ("entity", "entity", "number"),
    "role": ("entity", "entity", "string"),     # strings without a trie: no constants
    "born": ("entity", "date"),
    "flag": ("entity",),
    "control": ("entity", "entity"),
    "loose": ("entity", "any"),
}
CONSTS = {"entity": ["Acme", "Beta SPA", "Al"], "date": ["1970-05-01"]}
VARS = "XYZPN"


def _pair():
    new = VadalogRuleConstraint(SCHEMA, CONSTS, variables=VARS, ordered_types=("number", "date"))
    old = VadalogRuleConstraint(SCHEMA, CONSTS, variables=VARS, ordered_types=("number", "date"),
                                max_body_literals=9, max_name_len=10**6)
    return new, old


def test_unbounded_flag():
    new, old = _pair()
    assert new.unbounded and not old.unbounded


@pytest.mark.parametrize("seed", range(40))
def test_every_reachable_state_is_completable(seed):
    rnd = random.Random(seed)
    new, old = _pair()
    for _walk in range(15):
        sub_new, sub_old, text = new.initial, old.initial, ""
        while len(text) < 90 and not new.accepting(sub_new):
            chars = sorted(new.next_chars(new._eps(sub_new)))
            # bias towards closing so walks reach the body and finish
            ch = rnd.choice(chars)
            sub_new, sub_old = new.step(sub_new, ch), old.step(sub_old, ch)
            text += ch
            assert sub_new, text                        # next_chars never offers a dead char
            if text.count(", ") > 4:                    # past the oracle's room
                break
            assert old.can_complete(sub_old), "dead end after %r" % text


def test_sum_needs_a_bound_number():
    new, _ = _pair()
    sub = new.consume(new.initial, " q(X, N) :- control(X, Y), N = ")
    assert "s" not in new.next_chars(new._eps(sub))           # no sum/avg: no number bound
    assert "c" in new.next_chars(new._eps(sub))               # count is fine
    sub = new.consume(new.initial, " q(X, N) :- own(X, Y, P), N = ")
    assert "s" in new.next_chars(new._eps(sub))


def test_no_aggregate_when_nothing_is_bound():
    new, _ = _pair()
    sub = new.consume(new.initial, ' q(N) :- flag("Acme"), ')
    assert "N" not in new.next_chars(new._eps(sub))           # N = count(?) would be stuck


def test_no_comparison_without_a_right_hand_side():
    new, _ = _pair()
    # P is a string, the only one, and strings have no constants here
    sub = new.consume(new.initial, ' q(X) :- role(X, Y, P), ')
    chars = new.next_chars(new._eps(sub))
    assert "P" not in chars and "X" in chars


def test_long_rules_and_numbers_are_allowed():
    new, _ = _pair()
    body = ", ".join("own(X, Y, P)" for _ in range(12))
    assert new.accepts(" q(X) :- %s, P > 123456789012345." % body)
    assert new.accepts(" a_very_long_relation_name_written_by_the_model_x(X) :- flag(X).")
