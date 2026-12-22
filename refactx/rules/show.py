"""``<show>`` and ``<answer> @head``: refer to a relation defined by a rule.

A ``<rule>`` block only reports how many facts it derived (count-only
``<result>``).  Its variables do not exist after the evaluation, so the facts
are reached through the *registered head* of the rule:

``<show> ans[:10] </show>``
    lists rows of ``ans`` (``[a:b]`` to page through them); the system forces
    ``<result> 22 facts, 1-10: "x"; "y"; ... </result>``.  It is a tool call
    and counts in the budget of :class:`refactx.rules.full_mode.ToolCallCap`.
``<answer> @ans </answer>``
    the final answer is composed by the system from the rows of ``ans``: the
    model neither copies nor sees them (no lost or invented entities in long
    lists).  Only a *unary* head can be the answer: its rows are exactly the
    answers (a binary head such as ``actor(F, X)`` holds the rows of every
    film of the graph, not only of the one asked about).  See :func:`answer_rows`.

In both cases the name after the trigger can only be a head registered in
this answer (the rules of ``state.rule_blocks`` that Vadalog accepted).
"""
from __future__ import annotations

import math

import regex

from refactx.generate import PatternConstrainedGeneration
from refactx.rules.token_mask import SortedVocab, raw_tokenizer
from refactx.rules.vadalog_kg import fmt_value

SHOW_OPEN, SHOW_CLOSE = "<show>", " </show>\n"
ANSWER_REF_PATTERNS = ("<answer> @", "<answer>\n@")
ANSWER_CLOSE = " </answer>"
MAX_DIGITS = 4                 # slice bounds up to 9999
MAX_SHOWN = 50                 # rows listed by one <show>


def registered_heads(state):
    """``{head: RuleResult}`` of the rules accepted so far (latest wins)."""
    out = {}
    for block in getattr(state, "rule_blocks", []):
        res = getattr(block, "result", None)
        if res is not None and res.ok and res.registered and res.head:
            out[res.head] = res
    return out


def fmt_row(row):
    """One row as shown to the model: ``"x"`` or ``("x", 3)``."""
    vals = ['"%s"' % fmt_value(v) if isinstance(v, str) else fmt_value(v) for v in row]
    return vals[0] if len(vals) == 1 else "(%s)" % ", ".join(str(v) for v in vals)


def show_text(result, start, stop):
    """The ``<result>`` text of ``<show> head[start:stop]``."""
    n = len(result.rows)
    stop = min(stop, start + MAX_SHOWN)
    rows = result.rows[start:stop]
    head = "%d fact%s" % (n, "" if n == 1 else "s")
    if not rows:
        return "%s, none in %d-%d" % (head, start + 1, stop)
    more = "" if start + len(rows) >= n else " ... and %d more" % (n - start - len(rows))
    return "%s, %d-%d: %s%s" % (head, start + 1, start + len(rows),
                               "; ".join(fmt_row(r) for r in rows), more)


def answer_rows(result):
    """The answer composed from a (unary) head: its distinct values, in order."""
    seen, out = set(), []
    for row in result.rows:
        v = str(fmt_value(row[-1]))
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


class HeadRefGeneration(PatternConstrainedGeneration):
    """The constrained name after ``<show>`` (``mode='show'``) or after
    ``<answer> @`` (``mode='answer'``)."""

    def __init__(self, state, tokenizer, start_idx, mode="show", vocab=None,
                 result_open="<result> ", result_close=" </result>\n"):
        super().__init__(state, tokenizer, start_idx)
        if mode not in ("show", "answer"):
            raise ValueError("mode must be show or answer")
        self.mode = mode
        self.vocab = vocab or SortedVocab.for_tokenizer(tokenizer)
        self.result_open, self.result_close = result_open, result_close
        self.heads = registered_heads(state)
        if mode == "answer":                      # only a unary head is an answer
            self.heads = {h: r for h, r in self.heads.items() if r.arity == 1}
        names = "|".join(regex.escape(h) for h in sorted(self.heads, key=len, reverse=True))
        if mode == "show":
            body = r" (?P<head>%s)\[(?P<a>\d{0,%d}):(?P<b>\d{1,%d})\]" % (names, MAX_DIGITS, MAX_DIGITS)
        else:
            body = r"(?P<head>%s)%s" % (names, regex.escape(ANSWER_CLOSE))
        self.pattern = regex.compile(body) if self.heads else None
        self._forced = []
        self.head = None           # the head referred to
        self.span = None           # (start, stop) of a <show>
        self.error = None
        self.text = ""
        if not hasattr(state, "show_blocks"):
            state.show_blocks = []

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone._forced = list(self._forced)
        return clone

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

    def _prefix_ok(self, text):
        return self.pattern.fullmatch(text, partial=True) is not None

    def _allowed(self, text, limit):
        """Vocabulary tokens that keep ``text`` a prefix of the language."""
        strings, ids = self.vocab.strings, self.vocab.ids
        out = []
        first = {c for c in set("".join(self.heads)) | set(" []:0123456789</>answer")
                 if self._prefix_ok(text + c)}
        from bisect import bisect_left
        for c in first:
            lo, hi = bisect_left(strings, c), bisect_left(strings, c + "\U0010ffff")
            for s, tid in zip(strings[lo:hi], ids[lo:hi]):
                if tid < limit and self._prefix_ok(text + s):
                    out.append(tid)
        return out

    def _close(self, tail):
        self._forced = self._encode(tail)
        self.state.show_blocks.append(self)

    def _finish(self, match):
        self.head = match.group("head")
        if self.mode == "answer":
            self.done = True                      # the answer closes itself
            self.state.show_blocks.append(self)
            return False
        a = int(match.group("a") or 0)
        b = int(match.group("b"))
        self.span = (a, b)
        self._close(SHOW_CLOSE + self.result_open + show_text(self.heads[self.head], a, b)
                    + self.result_close)
        return True

    def constrain(self, sequence, mask, mask_idx):
        if self._forced:
            self._emit_forced(mask, mask_idx)
            return
        text = self._decode(sequence)
        self.text = text
        if self.pattern is None:
            # nothing to refer to yet: close the block and say so
            self.error = "no head"
            if self.mode == "show":
                self._close(" none" + SHOW_CLOSE + self.result_open
                            + "error: no relation defined by a rule yet" + self.result_close)
            else:
                self._close("none" + ANSWER_CLOSE)
            self._emit_forced(mask, mask_idx)
            return
        m = self.pattern.fullmatch(text)
        if m is not None:
            if self._finish(m):
                self._emit_forced(mask, mask_idx)
            else:
                mask[mask_idx, :] = 0             # free again
            return
        allowed = self._allowed(text, mask.shape[-1])
        if not allowed:
            self.error = "dead prefix: %r" % text
            self._close(SHOW_CLOSE if self.mode == "show" else ANSWER_CLOSE)
            self._emit_forced(mask, mask_idx)
            return
        mask[mask_idx, allowed] = 0
