"""The KG signature the rule constraint needs, derived from the KG itself.

A signature maps every predicate to the *datatype* of each argument position:
``{"own": ("entity", "entity", "number"), ...}``.  Nothing is annotated by
hand:

* a **stored** relation gets, for each column, the datatype of the values that
  occur in it: an entity of the entity index -> ``entity``; a number ->
  ``number``; an ISO date -> ``date``; anything else (or a mix) -> ``string``.
  A KG that declares datatypes (RDF ``xsd:`` literals, Wikidata property
  datatypes, KQA Pro value types) can pass them instead of letting the values
  speak: the result has the same shape;
* a **derived** relation gets its signature by inference from the rules that
  define it, the same way a rule written by the model does at run time: a head
  variable takes the datatype of the body position that binds it, ``count``
  and ``sum`` give ``number``, ``min``/``max`` keep their argument's datatype.
  Recursive definitions are resolved by iterating to a fixpoint.

These are datatypes, not classes: the signature forbids joining a stake with
a company, not using a person where a company is expected.
"""
from __future__ import annotations

import re

from refactx.rules.vadalog_constraint import ANY, NUMBER

ENTITY, DATE, STRING = "entity", "date", "string"
_DATE_RE = re.compile(r"^-?\d{1,4}-\d{2}-\d{2}$")


def value_type(value, entities):
    """The datatype of one stored value."""
    if isinstance(value, bool):
        return STRING
    if isinstance(value, (int, float)):
        return NUMBER
    if value in entities:
        return ENTITY
    if isinstance(value, str) and _DATE_RE.match(value):
        return DATE
    return STRING


def column_type(values, entities):
    """The datatype of a column: the one all its values share, else ``string``."""
    kinds = {value_type(v, entities) for v in values}
    return kinds.pop() if len(kinds) == 1 else STRING


def stored_signature(base, entities):
    """{predicate: (datatype, ...)} for the stored relations, from their values."""
    entities = set(entities)
    sig = {}
    for pred, rows in base.items():
        rows = [tuple(r) for r in rows]
        arity = len(rows[0]) if rows else 0
        sig[pred] = tuple(column_type([r[i] for r in rows], entities) for i in range(arity))
    return sig


def head_types(rule, signature):
    """Datatypes of the head of ``rule`` (a parsed Vadalog rule), by inference
    from the body positions binding each head variable; ``any`` if unknown."""
    types = {}
    for lit in rule.body:
        if lit.negated:
            continue
        sig = signature.get(lit.atom.name, ())
        for i, term in enumerate(lit.atom.terms):
            name = getattr(term, "name", None)
            if name and i < len(sig) and sig[i] != ANY and name not in types:
                types[name] = sig[i]
    for cond in rule.conditions:                       # aggregates: N = count(X) ...
        expr = cond.expr
        if cond.op == "=" and cond.var not in types and hasattr(expr, "operand"):
            operand = getattr(expr.operand, "name", None)
            types[cond.var] = (types.get(operand, NUMBER)
                               if expr.op in ("min", "max") else NUMBER)
    return tuple(types.get(getattr(t, "name", None), ANY) for t in rule.head[0].terms)


def _merge(a, b):
    """Two inferred datatypes of the same position (``any`` = not known yet)."""
    if a == ANY:
        return b
    if b == ANY or a == b:
        return a
    return ANY                                         # genuinely mixed


def derived_signature(program, stored):
    """Signatures of the relations the rules of ``program`` derive (fixpoint)."""
    from vadalog import load_text                      # vadalog-portable
    rules = load_text(program).rules
    sig = dict(stored)
    for _ in range(len(rules) + 1):
        changed = False
        for rule in rules:
            head = rule.head[0].name
            if head in stored:
                continue
            new = head_types(rule, sig)
            old = sig.get(head)
            merged = new if old is None else tuple(_merge(a, b) for a, b in zip(old, new))
            if merged != old:
                sig[head], changed = merged, True
        if not changed:
            break
    return {p: t for p, t in sig.items() if p not in stored}


def kg_signature(base, program, entities, expose=None):
    """The full signature: stored relations from their values, derived ones by
    inference.  ``expose`` keeps only the predicates the model may use (helper
    predicates of the program stay hidden)."""
    stored = stored_signature(base, entities)
    sig = dict(stored, **derived_signature(program, stored))
    if expose is not None:
        sig = {p: sig[p] for p in expose}
    return sig
