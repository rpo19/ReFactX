"""``<rule>`` mode: constrained generation of one Vadalog rule.

Registered on the ReFactX pattern processor next to ``<kg>``::

    processor.add_pattern('<rule>', RuleGeneration, kg=kg)

When the model writes ``<rule>`` the processor activates this class.  Every
following token is masked by a :class:`VadalogRuleConstraint` built from the
*current* KG schema (stored relations + derived relations + rules added
earlier in the same answer), so the rule is syntactically valid Vadalog and
only uses existing predicates, arities, types and constants.  As soon as the
rule is complete the class

1. sends it to Vadalog (``kg.add_rule``): evaluated on the spot and, if it
   succeeds, registered so ``<kg>`` and later ``<rule>`` blocks can use the
   new relation;
2. forces the closing tag and a ``<result> ... </result>`` block with what
   Vadalog derived -- the model reads it like a tool answer and goes on in
   free generation.

The constraint itself has no length limits (any number of literals, head
arguments, digits).  A rule longer than ``max_rule_tokens`` tokens is
interrupted instead: the block is closed and the model reads an error in the
``<result>`` block, so a runaway rule cannot eat the generation budget.
"""
from __future__ import annotations

import math
import re
import time

from refactx.generate import PatternConstrainedGeneration
from refactx.rules.token_mask import SortedVocab, raw_tokenizer


class RuleGeneration(PatternConstrainedGeneration):
    def __init__(self, state, tokenizer, start_idx, kg, close_text=" </rule>\n",
                 result_open="<result> ", result_close=" </result>\n",
                 show_results=20, register=True, execute=True, vocab=None,
                 constraint_kwargs=None, forbid_repeats=True, max_rule_tokens=256):
        super().__init__(state, tokenizer, start_idx)
        self.kg = kg
        self.close_text = close_text
        self.result_open, self.result_close = result_open, result_close
        self.show_results = show_results
        self.register = register
        self.execute = execute
        self.constraint_kwargs = constraint_kwargs or {}
        self.constraint = kg.rule_constraint(**self.constraint_kwargs)
        self.vocab = vocab or SortedVocab.for_tokenizer(tokenizer)
        self.vocab.prefetch_first(self.constraint)      # cached, or computed now
        self._cc = {}
        self._forced = []
        self.rule_text = None
        self.result = None
        self.steps = []            # per generated token: (#allowed, seconds)
        self.mask_seconds = 0.0
        self.error = None
        self.max_rule_tokens = max_rule_tokens
        # the automaton state of the text read so far: each step only reads
        # the new characters instead of the whole rule again
        self._text, self._subset = "", self.constraint.initial
        # refuse a rule that only renames an earlier rule of the same answer
        self.forbid_repeats = forbid_repeats
        self.blocked = 0           # tokens removed for that reason
        if not hasattr(state, "rule_blocks"):
            state.rule_blocks = []

    def __deepcopy__(self, memo):  # beams share the heavy, read-only parts
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone._forced = list(self._forced)
        clone.steps = list(self.steps)
        return clone

    # ------------------------------------------------------------ helpers
    def _encode(self, text):
        return list(raw_tokenizer(self.tokenizer).encode(text, add_special_tokens=False))

    def _decode(self, ids):
        return raw_tokenizer(self.tokenizer).decode(ids, clean_up_tokenization_spaces=False)

    def _emit_forced(self, mask, mask_idx):
        token = self._forced.pop(0)
        mask[mask_idx, :] = -math.inf
        if 0 <= token < mask.shape[-1]:
            mask[mask_idx, token] = 0
        if not self._forced:
            self.done = True

    def _finish(self, rule_text):
        """Run the rule in Vadalog and queue the forced tail."""
        self.rule_text = rule_text.strip()
        tail = self.close_text
        if self.execute:
            self.result = self.kg.evaluate(self.rule_text, register=self.register)
            if self.result.ok and self.result.registered:
                # the schema changed: prepare the first-token mask of the next
                # rule in the background while the model writes free text
                self.vocab.prefetch_first(self.kg.rule_constraint(**self.constraint_kwargs))
            tail += self.result_open + self.result.summary(self.show_results) + self.result_close
        self.state.rule_blocks.append(self)
        self._forced = self._encode(tail)

    @staticmethod
    def _literals(body):
        """Split a rule body on the top-level ``", "`` (outside quotes/parens)."""
        out, cur, depth, quoted = [], [], 0, False
        i = 0
        while i < len(body):
            ch = body[i]
            if ch == '"':
                quoted = not quoted
            elif not quoted and ch == "(":
                depth += 1
            elif not quoted and ch == ")":
                depth -= 1
            if not quoted and depth == 0 and body.startswith(", ", i):
                out.append("".join(cur))
                cur = []
                i += 2
                continue
            cur.append(ch)
            i += 1
        out.append("".join(cur))
        return out

    @classmethod
    def rule_key(cls, text):
        """A rule up to its head name and to the order/duplication of its
        literals: two rules with the same key derive the same facts."""
        text = text.strip().rstrip(".")
        head, sep, body = text.partition(" :- ")
        args = head[head.find("("):] if sep else head
        return args, frozenset(lit.strip() for lit in cls._literals(body))

    def _close_with_error(self, error, message, text, mask, mask_idx):
        """Close the block without running the rule; the model reads ``message``."""
        self.error = error
        self.rule_text = text.strip()
        self.state.rule_blocks.append(self)
        self._forced = self._encode(self.close_text + self.result_open
                                    + message + self.result_close)
        self._emit_forced(mask, mask_idx)

    def _state_of(self, text):
        """Automaton state after ``text``, reading only what was added."""
        if text.startswith(self._text):
            subset = self.constraint.consume(self._subset, text[len(self._text):])
        else:                                   # decoding changed earlier characters
            subset = self.constraint.consume(self.constraint.initial, text)
        self._text, self._subset = text, subset
        return subset

    def _seen(self):
        return {self.rule_key(b.rule_text): b.rule_text for b in self.state.rule_blocks
                if b.rule_text and b.error is None}

    def _no_repeats(self, text, subset, allowed, seen):
        """Drop the tokens that would complete a rule already run in this
        answer.  Returns ``None`` when every allowed token would."""
        spell = self.vocab.spelling
        kept = []
        for tid in allowed:
            sp = spell[tid]
            if ("." in sp and self.rule_key(text + sp) in seen
                    and self.constraint.accepting(self.constraint.consume(subset, sp))):
                continue
            kept.append(tid)
        self.blocked += len(allowed) - len(kept)
        return kept or None

    # ------------------------------------------------------------ main hook
    def constrain(self, sequence, mask, mask_idx):
        if self._forced:
            self._emit_forced(mask, mask_idx)
            return
        t0 = time.perf_counter()
        text = self._decode(sequence)
        subset = self._state_of(text)
        if subset and self.constraint.accepting(subset):
            self._finish(text)
            self._emit_forced(mask, mask_idx)
            return
        if len(sequence) >= self.max_rule_tokens:
            self._close_with_error(
                "too long", "error: rule interrupted after %d tokens without being "
                "completed; write a shorter rule" % self.max_rule_tokens,
                text, mask, mask_idx)
            return
        allowed = self.vocab.allowed(self.constraint, subset, self._cc,
                                     limit=mask.shape[-1]) if subset else []
        if not allowed:
            # Should not happen (every reachable prefix is completable); close
            # the block instead of letting the model run away.
            self._close_with_error("dead prefix: %r" % text, "error: incomplete rule",
                                   text, mask, mask_idx)
            return
        seen = self._seen() if self.forbid_repeats else None
        if seen:
            kept = self._no_repeats(text, subset, allowed, seen)
            if kept is None:
                # the only way to finish is an earlier rule again: close the
                # block without running it, and say so
                self._close_with_error(
                    "repeat", "error: this is the same rule as an earlier one, not run "
                    "again; try a different predicate", text, mask, mask_idx)
                return
            allowed = kept
        mask[mask_idx, allowed] = 0
        dt = time.perf_counter() - t0
        self.mask_seconds += dt
        self.steps.append((len(allowed), dt))
