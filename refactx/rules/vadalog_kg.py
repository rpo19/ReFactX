"""A knowledge graph backed by the open-source Vadalog engine (vadalog-portable).

The KG is a Vadalog program plus its stored (base) relations.  Derived
relations are never stored in the fact index: Vadalog computes them by
reasoning (the chase) when the KG is built, and every rule registered later
is evaluated by Vadalog on demand.

The object offers the three interaction levels used by ReFactX:

1. ``entities()``         the entity index (what the prefix tree constrains);
2. ``properties(e)``      the property strings that have answers for ``e``:
                          stored relations, derived relations and session
                          rules alike (``own`` binds ``e`` as subject,
                          ``is_own`` as object);
3. ``get/count/ask``      the answers.

plus the hooks the ``<rule>`` mode needs:

* ``schema()``            {predicate: (type, ...)} for the rule constraint;
* ``rule_constraint()``   a :class:`VadalogRuleConstraint` over the current schema;
* ``add_rule(text)``      validate + evaluate a rule with Vadalog and register
                          its head as a new relation (visible to ``<kg>`` too).

A relation is exposed as a property through its first two columns.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from threading import RLock

from refactx.rules.vadalog_constraint import (ANY, NUMBER, VadalogRuleConstraint,
                                              build_trie, escape)

try:  # vadalog-portable: pip install git+https://github.com/joint-kg-labs/vadalog-portable
    from vadalog import Options, Runner, load_text
    from vadalog.errors import VadalogError
except ImportError:  # pragma: no cover - checked at construction time
    Options = Runner = load_text = None
    VadalogError = Exception


def _require_vadalog():
    if load_text is None:
        raise ImportError(
            "vadalog-portable is not installed: "
            "pip install git+https://github.com/joint-kg-labs/vadalog-portable")


FORWARD, BACKWARD = "-->", "<--"


def fmt_value(value):
    """How a value is shown to the model: 79.0 -> '79', strings unchanged."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def fmt_fact(pred, row):
    def term(v):
        return '"%s"' % escape(v) if isinstance(v, str) else fmt_value(v)
    return "%s(%s)" % (pred, ", ".join(term(v) for v in row))


class _Runner(Runner if Runner is not None else object):
    """A vadalog Runner whose input facts come from Python, not from files."""

    def __init__(self, program, facts, **kw):
        super().__init__(program, **kw)
        self._extra = facts

    def _load_facts(self):
        super()._load_facts()
        load = self.chase.load_fact
        for pred, rows in self._extra.items():
            for row in rows:
                load(pred, tuple(row))


@dataclass
class RuleResult:
    """Outcome of one rule sent to Vadalog."""
    rule: str                     # as written by the model
    executed: str | None = None   # as run by Vadalog (distinct aggregates, see _distinct_aggregates)
    head: str | None = None
    arity: int = 0
    types: tuple = ()
    rows: list = field(default_factory=list)
    ok: bool = False
    error: str | None = None
    registered: bool = False
    seconds: float = 0.0
    hint: str | None = None       # why the rule is empty (position feedback), see VadalogKG.empty_hint

    def summary(self, k=5):
        """``k`` facts listed; ``k=0`` is count-only, for every head: the facts
        are read with ``<kg>``, ``<show>`` or ``<answer> @head``."""
        if not self.ok:
            return "error: %s" % self.error
        n = len(self.rows)
        if n == 0 and self.hint:
            return "0 facts: %s" % self.hint
        if k == 0:
            return "%d fact%s" % (n, "" if n == 1 else "s")
        shown = "; ".join(fmt_fact(self.head, r) for r in self.rows[:k])
        more = " ... and %d more not shown" % (n - k) if n > k else ""
        return "%d fact%s%s%s" % (n, "" if n == 1 else "s",
                                  ": " + shown if n else "", more)


class VadalogKG:
    """Reason over ``base`` relations with the Vadalog ``program``.

    Parameters
    ----------
    program:   Vadalog rules (no facts, no ``@input``: base relations are
               passed in ``base``; ``@output`` is added for ``derived``).
    base:      {predicate: rows} -- the stored relations.
    schema:    {predicate: (type, ...)} for every base and derived predicate.
    derived:   predicates computed by the program and exposed to the model.
    entities:  the entity index (names of type ``entity``).
    constants: {type: values} for other quoted-constant types (e.g. roles).
    symmetric: predicates whose inverse equals themselves (no ``is_`` form).
    views:     {property: relation} -- e.g. expose ``reachable`` through its
               symmetric closure ``reach`` while rules still see the stored one.
    cache:     optional path to a pickle of the reasoning result.
    constraint_kwargs: defaults for :meth:`rule_constraint` (e.g.
               ``ordered_types``, ``max_body_literals``) for this KG.
    """

    def __init__(self, program, base, schema, derived, entities, constants=None,
                 symmetric=(), views=None, cache=None, options=None, verbose=True,
                 constraint_kwargs=None):
        _require_vadalog()
        self.program = program.strip() + "\n"
        self.base = {p: [tuple(r) for r in rows] for p, rows in base.items()}
        self._schema = {p: tuple(t) for p, t in schema.items()}
        self.derived = list(derived)
        self._entities = sorted(set(entities))
        self.constants = {t: sorted(set(v)) for t, v in (constants or {}).items()}
        self.symmetric = set(symmetric)
        self.views = dict(views or {})
        self.constraint_kwargs = dict(constraint_kwargs or {})
        self.options = options or Options()
        self.verbose = verbose
        self.session_rules = []           # [(head, rule text)]
        self._lock = RLock()
        self._tries = None
        self._pos_tries = {}              # (pred, pos) -> trie, see position_tries()
        t0 = time.perf_counter()
        self.relations = self._load_cache(cache)
        self.from_cache = self.relations is not None
        if self.relations is None:
            self.relations = self._reason_program()
            self._save_cache(cache)
        self.reason_seconds = time.perf_counter() - t0
        self.relations.update({p: rows for p, rows in self.base.items()})
        self._out, self._inv = {}, {}
        for p in list(self.relations):
            self._index(p)
        if verbose:
            n_der = sum(len(self.relations[p]) for p in self.derived)
            n_base = sum(len(r) for r in self.base.values())
            print("VadalogKG: %d stored facts, %d derived facts (%s in %.1fs)"
                  % (n_base, n_der, "cache" if self.from_cache else "Vadalog chase",
                     self.reason_seconds))

    # ------------------------------------------------------------- reasoning
    def full_program(self, outputs=True):
        out = "".join('@output("%s").\n' % p for p in self.derived) if outputs else ""
        return self.program + out

    def _reason_program(self):
        prog = load_text(self.full_program())
        runner = _Runner(prog, self.base, options=self.options)
        result = runner.run()
        self.stats = dict(result.stats)
        return {p: [tuple(r) for r in rows] for p, rows in result.relations.items()}

    def _cache_key(self):
        h = hashlib.sha1(self.full_program().encode())
        for p in sorted(self.base):
            h.update(p.encode())
            h.update(str(len(self.base[p])).encode())
            h.update(repr(self.base[p][:50]).encode())
        return h.hexdigest()

    def _load_cache(self, path):
        if not path or not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            key, rels = pickle.load(f)
        return rels if key == self._cache_key() else None

    def _save_cache(self, path):
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "wb") as f:
                derived = {p: r for p, r in self.relations.items() if p not in self.base}
                pickle.dump((self._cache_key(), derived), f)

    def _index(self, pred):
        out, inv = defaultdict(list), defaultdict(list)
        for row in self.relations[pred]:
            if len(row) >= 2:
                s, o = fmt_value(row[0]), fmt_value(row[1])
                out[s].append(o)
                inv[o].append(s)
            elif len(row) == 1:
                out[fmt_value(row[0])].append("true")
        self._out[pred] = {k: sorted(set(v)) for k, v in out.items()}
        self._inv[pred] = {k: sorted(set(v)) for k, v in inv.items()}

    # ----------------------------------------------------------------- schema
    def schema(self):
        return dict(self._schema)

    def entities(self):
        return list(self._entities)

    def constant_tries(self):
        """Tries for quoted constants (built once; ~100k entities)."""
        if self._tries is None:
            self._tries = {"entity": build_trie(self._entities)}
            for t, values in self.constants.items():
                self._tries[t] = build_trie(values)
        return self._tries

    def position_tries(self):
        """{(pred, pos): trie of the quoted constants that occur at that
        position} for every predicate (stored, derived and registered by a
        rule) and every position whose type has quoted constants.  Built once
        per predicate; a re-registered head is rebuilt."""
        domains = {"entity": set(self._entities)}
        domains.update({t: set(v) for t, v in self.constants.items()})
        out = {}
        for pred, types in self._schema.items():
            rows = self.relations.get(self._view(pred))
            if rows is None:
                continue
            for pos, t in enumerate(types):
                key = (pred, pos)
                if key not in self._pos_tries:
                    dom = set().union(*domains.values()) if t == ANY else domains.get(t)
                    if dom is None:
                        continue
                    vals = {r[pos] for r in rows if len(r) > pos and isinstance(r[pos], str)}
                    self._pos_tries[key] = build_trie(sorted(vals & dom))
                out[key] = self._pos_tries[key]
        return out

    def rule_constraint(self, **kw):
        kw = dict(self.constraint_kwargs, **kw)
        kw.pop("position_feedback", None)     # read by evaluate(), not the constraint
        if kw.get("position_constants") is True:
            kw["position_constants"] = self.position_tries()
        elif not kw.get("position_constants"):
            kw.pop("position_constants", None)
        return VadalogRuleConstraint(self.schema(), self.constant_tries(), **kw)

    # ------------------------------------------------------------ level 2 / 3
    def _view(self, pred):
        return self.views.get(pred, pred)

    def _object_is_entity(self, pred):
        types = self._schema.get(pred, ())
        return len(types) >= 2 and types[1] in ("entity", ANY)

    def relations_of(self, entity):
        """``(predicate, direction)`` pairs with at least one fact for
        ``entity``: ``-->`` when it is the subject (``S -- own --> O``),
        ``<--`` when it is the object (``O -- own <-- S``).  This is what the
        ``<kg>`` block offers; a symmetric relation has no backward form."""
        entity = str(entity)
        out = []
        for pred in self._schema:
            rel = self._view(pred)
            if rel not in self._out:
                continue
            if self._out[rel].get(entity):
                out.append((pred, FORWARD))
            if (pred not in self.symmetric and self._object_is_entity(pred)
                    and self._inv[rel].get(entity)):
                out.append((pred, BACKWARD))
        return sorted(out)

    def objects(self, entity, pred, direction=FORWARD):
        """The other ends of ``pred`` from ``entity`` in that direction."""
        if pred not in self._schema:
            raise KeyError("unknown relation %r" % pred)
        index = self._out if direction == FORWARD else self._inv
        return list(index[self._view(pred)].get(str(entity), ()))

    def properties(self, entity):
        """Property strings with at least one answer for ``entity``, in the
        interface of the older reasoners: ``own``, and ``is_own`` for the
        inverse (unless a relation is itself called ``is_own``)."""
        names = set()
        for pred, direction in self.relations_of(entity):
            if direction == FORWARD:
                names.add(pred)
            elif "is_" + pred not in self._schema:
                names.add("is_" + pred)
        return sorted(names)

    def _resolve(self, prop):
        prop = str(prop).lower()
        # a relation named is_x (a rule head may be) wins over the inverse of x
        inverse = (prop not in self._schema and prop.startswith("is_")
                   and prop[3:] in self._schema)
        pred = prop[3:] if inverse else prop
        if pred not in self._schema:
            raise KeyError("unknown property %r" % prop)
        return self._view(pred), inverse

    def get(self, entity, prop):
        rel, inverse = self._resolve(prop)
        return list((self._inv if inverse else self._out)[rel].get(str(entity), ()))

    def count(self, entity, prop):
        return len(self.get(entity, prop))

    def ask(self, subject, prop, obj):
        return str(obj) in self.get(subject, prop)

    def rows(self, pred):
        return list(self.relations.get(pred, ()))

    # ------------------------------------------------------------ rule mode
    def _infer_types(self, rule):
        """Head types from the body positions binding each head variable."""
        types = {}
        for lit in rule.body:
            if lit.negated:
                continue
            sig = self._schema.get(lit.atom.name, ())
            for i, term in enumerate(lit.atom.terms):
                name = getattr(term, "name", None)
                if name and i < len(sig) and name not in types:
                    types[name] = sig[i]
        for cond in rule.conditions:          # aggregates: N = count(X) ...
            expr = cond.expr
            if cond.op == "=" and cond.var not in types and hasattr(expr, "operand"):
                operand = getattr(expr.operand, "name", None)
                types[cond.var] = (types.get(operand, NUMBER)
                                   if expr.op in ("min", "max") else NUMBER)
        head = rule.head[0]
        return tuple(types.get(getattr(t, "name", None), ANY) for t in head.terms)

    @staticmethod
    def _distinct_aggregates(text, rule):
        """Give aggregates set semantics by adding Vadalog contributors.

        A stratified aggregate folds one value per body *match*, so
        ``population(X, P), N = count(X)`` counts X once per population value
        and ``role(X, "c", _), N = count(X)`` once per role.  The questions mean
        "how many distinct X", so ``count(V)`` becomes ``count(V, <V>)``, and
        ``sum/avg(P)`` get the named body variables outside the group-by as
        contributors (duplicates that differ only in ``_`` count once).
        ``min``/``max`` do not depend on duplicates."""
        head_vars = {t.name for t in rule.head[0].terms if hasattr(t, "name")}
        body_vars = []
        for lit in rule.body:
            if not lit.negated:
                for t in lit.atom.terms:
                    name = getattr(t, "name", None)
                    # `_` is parsed as a fresh variable named `_<n>`: not a contributor
                    if name and not name.startswith("_") and name not in body_vars:
                        body_vars.append(name)

        def sub(m):
            op, var = m.group(1), m.group(2)
            if op == "count":
                return "count(%s, <%s>)" % (var, var)
            contrib = [v for v in body_vars if v not in head_vars]
            if op in ("sum", "avg") and contrib:
                return "%s(%s, <%s>)" % (op, var, ", ".join(contrib))
            return m.group(0)
        return re.sub(r"\b(count|sum|avg|min|max)\(([A-Z])\)", sub, text)

    def evaluate(self, text, register=False):
        """Run one rule with Vadalog over the relations it uses.

        Checks the closed-world semantics Vadalog does not (known predicates,
        no existential head), then evaluates only the rule: the body
        relations are injected as facts, so this takes ~1s instead of
        re-running the whole program."""
        res = RuleResult(rule=text.strip())
        t0 = time.perf_counter()
        try:
            prog = load_text(res.rule)
            if len(prog.rules) != 1 or prog.facts:
                raise ValueError("expected exactly one rule")
            rule = prog.rules[0]
            if len(rule.head) != 1:
                raise ValueError("expected a single head atom")
            res.head = rule.head[0].name
            res.arity = len(rule.head[0].terms)
            body = {lit.atom.name for lit in rule.body}
            unknown = sorted(body - set(self._schema))
            if unknown:
                raise ValueError("unknown predicate(s): %s" % ", ".join(unknown))
            bound = {t.name for lit in rule.body if not lit.negated
                     for t in lit.atom.terms if hasattr(t, "name")}
            bound |= {c.var for c in rule.conditions if c.op == "="}
            free = sorted({t.name for t in rule.head[0].terms if hasattr(t, "name")} - bound)
            if free:  # Vadalog would invent marked nulls (an existential)
                raise ValueError("head variable(s) not bound in the body: %s" % ", ".join(free))
            if res.head in body:
                raise ValueError("recursive rules are not supported here")
            if register and (res.head in self._schema
                             and res.head not in dict(self.session_rules)):
                raise ValueError("%s is already a predicate of the KG" % res.head)
            res.types = self._infer_types(rule)
            res.executed = self._distinct_aggregates(res.rule, rule)
            prog = load_text(res.executed + '\n@output("%s").' % res.head)
            # a rule sees a relation the way <kg> shows it (e.g. reachable as
            # its symmetric closure), so both modes agree
            facts = {p: self.relations[self._view(p)] for p in body}
            out = _Runner(prog, facts, options=self.options).run()
            res.rows = sorted((tuple(r) for r in out.relations.get(res.head, [])),
                              key=lambda r: tuple(map(str, r)))
            res.ok = True
            if not res.rows and self.constraint_kwargs.get("position_feedback"):
                res.hint = self.empty_hint(rule)
        except (VadalogError, ValueError) as err:
            res.error = str(err)
        res.seconds = time.perf_counter() - t0
        if res.ok and register:
            self._register(res)
        return res

    def empty_hint(self, rule, max_hints=2):
        """Why an empty rule is empty, when a positive atom has a quoted
        constant at a position where it never occurs: 'Usher never occurs as
        argument 1 of recording_artist (it occurs as argument 2)'.  None when
        every such constant occurs where it is written (an empty join)."""
        ordinal = lambda i: "argument %d" % (i + 1)
        hints = []
        for lit in rule.body:
            if lit.negated:
                continue
            pred = lit.atom.name
            rows = self.relations.get(self._view(pred), [])
            for pos, term in enumerate(lit.atom.terms):
                value = getattr(term, "value", None)
                if type(term).__name__ != "Const" or not isinstance(value, str):
                    continue
                if any(len(r) > pos and r[pos] == value for r in rows):
                    continue
                where = sorted({i for r in rows for i, v in enumerate(r) if v == value})
                hint = '"%s" never occurs as %s of %s' % (value, ordinal(pos), pred)
                hint += (" (it occurs as %s)" % " and ".join(ordinal(i) for i in where)
                         if where else " (it does not occur in %s)" % pred)
                if hint not in hints:
                    hints.append(hint)
        return "; ".join(hints[:max_hints]) or None

    def add_rule(self, text):
        """Evaluate a rule and register its head as a new relation."""
        return self.evaluate(text, register=True)

    def _register(self, res):
        with self._lock:
            self.session_rules = [(h, r) for h, r in self.session_rules if h != res.head]
            # keep the executed text, so an exported program derives the same facts
            self.session_rules.append((res.head, res.executed or res.rule))
            self._schema[res.head] = res.types
            self.relations[res.head] = res.rows
            self._index(res.head)
            for key in [k for k in self._pos_tries if k[0] == res.head]:
                del self._pos_tries[key]
            res.registered = True

    def reset_rules(self):
        """Forget every rule registered with ``add_rule``."""
        with self._lock:
            for head, _ in self.session_rules:
                self._schema.pop(head, None)
                self.relations.pop(head, None)
                self._out.pop(head, None)
                for key in [k for k in self._pos_tries if k[0] == head]:
                    del self._pos_tries[key]
                self._inv.pop(head, None)
            self.session_rules = []

    # -------------------------------------------------------------- export
    def export(self, directory, name="kg.vada"):
        """Write a standalone program (+ one CSV per stored relation) that the
        vadalog CLI and web UI can run: ``vadalog run DIR/kg.vada``."""
        import csv
        os.makedirs(directory, exist_ok=True)
        lines = []
        for pred, rows in self.base.items():
            with open(os.path.join(directory, pred + ".csv"), "w", newline="") as f:
                csv.writer(f).writerows(rows)
            lines.append('@input("%s").' % pred)
            lines.append('@bind("%s", "csv", ".", "%s.csv").' % (pred, pred))
            for i, t in enumerate(self._schema.get(pred, ())):
                lines.append('@mapping("%s", %d, "c%d", "%s").'
                             % (pred, i, i, "double" if t == NUMBER else "string"))
        body = "\n".join(lines) + "\n\n" + self.program
        body += "".join("%s\n" % r for _, r in self.session_rules)
        body += "".join('@output("%s").\n' % p for p in self.derived)
        path = os.path.join(directory, name)
        with open(path, "w") as f:
            f.write(body)
        return path
