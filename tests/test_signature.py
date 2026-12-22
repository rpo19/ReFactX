"""The KG signature is derived from the values and the rules, not annotated."""
import pytest

from refactx.rules.signature import column_type, kg_signature, stored_signature

pytest.importorskip("vadalog")

ENTITIES = {"a", "b", "c", "p"}
BASE = {
    "own": [("a", "b", 60.0), ("b", "c", 30)],
    "role": [("p", "b", "ceo")],
    "born": [("p", "1970-05-01")],
    "mixed": [("a", 3), ("b", "x")],
}
PROGRAM = """
ctl(X, X) :- own(X, Y, P).
ctl(X, Y) :- ctl(X, Z), own(Z, Y, P), S = msum(P, <Z>), S > 50.
control(X, Y) :- ctl(X, Y), X != Y.
is_controlled(Y) :- control(X, Y).
owners(Y, N) :- own(X, Y, P), N = count(X).
top(Y, M) :- own(X, Y, P), M = max(P).
"""


def test_column_types():
    assert column_type(["a", "b"], ENTITIES) == "entity"
    assert column_type([1, 2.5], ENTITIES) == "number"
    assert column_type(["1970-05-01"], ENTITIES) == "date"
    assert column_type(["ceo"], ENTITIES) == "string"
    assert column_type([3, "x"], ENTITIES) == "string"        # mixed -> string


def test_stored_signature():
    sig = stored_signature(BASE, ENTITIES)
    assert sig == {"own": ("entity", "entity", "number"), "role": ("entity", "entity", "string"),
                   "born": ("entity", "date"), "mixed": ("entity", "string")}


def test_derived_signature_fixpoint_and_aggregates():
    sig = kg_signature(BASE, PROGRAM, ENTITIES)
    assert sig["ctl"] == ("entity", "entity")                  # recursive
    assert sig["control"] == ("entity", "entity")
    assert sig["is_controlled"] == ("entity",)
    assert sig["owners"] == ("entity", "number")               # count -> number
    assert sig["top"] == ("entity", "number")                  # max keeps the type


def test_expose_hides_helpers():
    sig = kg_signature(BASE, PROGRAM, ENTITIES, expose=["own", "control"])
    assert set(sig) == {"own", "control"}
