"""Full mode: free generation that can switch into ``<kg>`` or ``<rule>``.

The model writes free text.  Two trigger strings switch the logits processor
into a constrained mode for one block, after which generation is free again:

``<kg>``    one fact, ``Subject -- relation --> Object`` (or
            ``Object -- relation <-- Subject`` to read a relation backwards).
            The subject comes from the entity index; the relations offered
            for it are ``kg.relations_of(subject)``: stored relations, relations
            derived by the Vadalog program (never stored: *unmaterialized*
            facts) and rules written earlier in the answer, each with its
            direction.  Objects come from ``kg.objects``.
``<rule>``  one Vadalog rule, syntactically valid and grounded in the schema
            (see :mod:`refactx.rules.vadalog_constraint`); Vadalog evaluates
            it and the answer continues after a forced ``<result>`` block.

Everything is driven by one ``model.generate()`` call.
"""
from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass, field

from refactx.generate import (ConstrainedLogitsProcessor, ConstrainedStateList,
                              KnowledgeGraphGeneration, arrow_escape)
from refactx.index import DictIndex
from refactx.rules.generation import RuleGeneration
from refactx.rules.show import (ANSWER_REF_PATTERNS, SHOW_OPEN, HeadRefGeneration,
                                answer_rows)
from refactx.rules.token_mask import SortedVocab, raw_tokenizer

KG_OPEN, KG_CLOSE = "<kg>", " </kg>\n"
RULE_OPEN, RULE_CLOSE = "<rule>", " </rule>\n"


def fill_schema(messages, descriptions, placeholder="{SCHEMA}"):
    """Replace ``{SCHEMA}`` in the prompt with one line per predicate."""
    block = "\n".join("- " + d for d in descriptions)
    return [dict(m, content=m["content"].replace(placeholder, block)) for m in messages]


def budget_text(max_calls, warn_at=0):
    """The prompt line stating the tool-call budget enforced by :class:`ToolCallCap`."""
    if not max_calls:
        return ""
    text = ("You can make at most %d tool calls (`<kg>`, `<rule>` and `<show>` together); then "
            "you must answer." % max_calls)
    if warn_at:
        text += " When %d are left you will be told." % warn_at
    return text


def fill_budget(messages, max_calls, warn_at=0, placeholder="{BUDGET}"):
    """Replace ``{BUDGET}`` with :func:`budget_text` (the line is dropped with no budget)."""
    text = budget_text(max_calls, warn_at)
    out = []
    for m in messages:
        c = m["content"]
        if not text:
            c = "\n".join(l for l in c.split("\n") if l.strip() != placeholder)
        out.append(dict(m, content=c.replace(placeholder, text)))
    return out


def build_entity_index(tokenizer, entities):
    """The ``<kg>`` subject index: ' name --' for every entity (the link
    ends the name, so ``Acme`` and ``Acme SPA`` are told apart)."""
    tok = raw_tokenizer(tokenizer)
    index = DictIndex()
    index.set_tokenizer(tokenizer)
    for e in entities:
        index.add(tok.encode(" %s --" % arrow_escape(e), add_special_tokens=False))
    return index


def kg_callbacks(kg):
    """``get_relations`` / ``get_objects`` for the arrow format: a relation
    is offered as ``"r -->"`` or ``"r <--"``."""
    def get_relations(entity):
        return ["%s %s" % (pred, d) for pred, d in kg.relations_of(entity)]

    def get_objects(entity, relation):
        pred, d = relation.rsplit(" ", 1)
        return kg.objects(entity, pred, d)
    return get_relations, get_objects


def build_full_mode_processor(tokenizer, kg, entity_index=None, kg_mode=True,
                              rule_mode=True, num_beams=1, num_batches=1,
                              kg_kwargs=None, rule_kwargs=None, show_mode=True,
                              answer_ref=True):
    """A ConstrainedLogitsProcessor with the ``<kg>`` and ``<rule>`` patterns."""
    states = ConstrainedStateList('auto', num_beams=num_beams, num_batches=num_batches,
                                  debug_tokenizer=tokenizer)
    processor = ConstrainedLogitsProcessor(states=states, tokenizer=tokenizer)
    if kg_mode:
        if entity_index is None:
            entity_index = build_entity_index(tokenizer, kg.entities())
        cfg = dict(long_chains=False, eot=KG_CLOSE, avoid_duplicates=True,
                   forbid_revisits=True, sentinel=True, fact_format="arrow",
                   unescape={arrow_escape(e): e for e in kg.entities()
                             if arrow_escape(e) != e})
        cfg.update(kg_kwargs or {})
        get_relations, get_objects = kg_callbacks(kg)
        processor.add_pattern(KG_OPEN, KnowledgeGraphGeneration, index=entity_index,
                              get_relations=get_relations, get_objects=get_objects, **cfg)
    if rule_mode:
        cfg = dict(close_text=RULE_CLOSE, vocab=SortedVocab.for_tokenizer(tokenizer))
        cfg.update(rule_kwargs or {})
        processor.add_pattern(RULE_OPEN, RuleGeneration, kg=kg, **cfg)
        # the rows of a rule head: listed on request, or used as the answer
        if show_mode:
            processor.add_pattern(SHOW_OPEN, HeadRefGeneration, mode="show", vocab=cfg["vocab"])
        if answer_ref:
            for pattern in ANSWER_REF_PATTERNS:
                processor.add_pattern(pattern, HeadRefGeneration, mode="answer",
                                      vocab=cfg["vocab"])
    return processor


# --------------------------------------------------------------------- trace
_BLOCK = re.compile(r"(<kg>.*?</kg>|<rule>.*?</rule>|<show>.*?</show>|<result>.*?</result>|"
                    r"<answer>.*?</answer>)",
                    re.DOTALL)
COLORS = {"free": "#00000000", "kg": "#cfe8ff", "rule": "#ffe3b3", "show": "#f3e0e0",
          "result": "#d9f2d0", "answer": "#eadcff"}
LABELS = {"kg": "KG mode", "rule": "RULE mode", "show": "SHOW", "result": "Vadalog result",
          "answer": "answer"}


def segments(text):
    """Split generated text into (mode, text) pieces."""
    out = []
    for piece in _BLOCK.split(text):
        if not piece:
            continue
        for mode in ("kg", "rule", "show", "result", "answer"):
            if piece.startswith("<%s>" % mode):
                out.append((mode, piece))
                break
        else:
            out.append(("free", piece))
    return out


@dataclass
class Trace:
    question: str
    text: str
    kg_paths: list = field(default_factory=list)
    rules: list = field(default_factory=list)       # RuleGeneration objects
    seconds: float = 0.0
    n_tokens: int = 0
    kg: object = None
    capped: bool = False                            # answer forced by ToolCallCap
    warned: bool = False                            # ToolCallCap warning shown
    shows: list = field(default_factory=list)       # HeadRefGeneration objects (<show>)
    dead_end: list = field(default_factory=list)    # DeadEndGuard events (no allowed token)

    @property
    def segments(self):
        return segments(self.text)

    @property
    def answer(self):
        m = re.search(r"<answer>\s*(.*?)\s*</answer>", self.text, re.DOTALL)
        return m.group(1) if m else None

    @property
    def answer_head(self):
        """The head of ``<answer> @head </answer>``, or None."""
        m = re.fullmatch(r"@([A-Za-z_][A-Za-z0-9_]*)", (self.answer or "").strip())
        return m.group(1) if m else None

    @property
    def answer_values(self):
        """The answer composed by the system from the rows of ``answer_head``
        (see :func:`refactx.rules.show.answer_rows`); None without a reference."""
        head = self.answer_head
        if head is None:
            return None
        for r in reversed(self.rules):
            res = r.result
            if res is not None and res.ok and res.registered and res.head == head:
                return answer_rows(res)
        return []

    def relation_kind(self, relation):
        """'stored', 'derived' (Vadalog program) or 'rule' (written in this answer)."""
        kg = self.kg
        rel = relation.split(" ")[0]                    # "own -->" / "own <--"
        if rel in kg.base:
            return "stored"
        if rel in dict(kg.session_rules):
            return "rule"
        return "derived"

    def summary(self):
        lines = ["question: %s" % self.question,
                 "%d tokens in %.1fs" % (self.n_tokens, self.seconds)]
        for path in self.kg_paths:
            for hop in path:
                lines.append("  <kg>   %s -- %s %s   [%s]" % (
                    hop.get("entity"), hop.get("relation"), hop.get("object"),
                    self.relation_kind(hop.get("relation", ""))))
        for r in self.rules:
            res = r.result
            lines.append("  <rule> %s" % r.rule_text)
            if res is not None:
                lines.append("         -> %s (%.2fs Vadalog, %.2fs masking, %d tokens)"
                             % (res.summary(3), res.seconds, r.mask_seconds, len(r.steps)))
        lines.append("answer: %s" % self.answer)
        return "\n".join(lines)

    def _repr_html_(self):
        parts = []
        for mode, piece in self.segments:
            body = html.escape(piece)
            if mode == "free":
                parts.append(body)
            else:
                parts.append('<span title="%s" style="background:%s;border-radius:4px;'
                             'padding:1px 2px">%s</span>' % (LABELS[mode], COLORS[mode], body))
        legend = " ".join('<span style="background:%s;padding:1px 6px;border-radius:4px">%s</span>'
                          % (COLORS[m], LABELS[m]) for m in ("kg", "rule", "result", "answer"))
        rows = []
        for path in self.kg_paths:
            for hop in path:
                rel = str(hop.get("relation", ""))
                cells = (hop.get("entity"), rel, self.relation_kind(rel), hop.get("object"))
                rows.append("<tr><td>&lt;kg&gt;</td><td>%s</td><td><b>%s</b> <i>(%s)</i></td>"
                            "<td>%s</td></tr>" % tuple(html.escape(str(c)) for c in cells))
        for r in self.rules:
            res = r.result
            rows.append("<tr><td>&lt;rule&gt;</td><td colspan=2><code>%s</code></td><td>%s</td></tr>"
                        % (html.escape(r.rule_text or ""), html.escape(res.summary(3) if res else r.error or "")))
        table = ("<table style='font-size:90%%'><tr><th>mode</th><th>subject / rule</th>"
                 "<th>relation</th><th>object / Vadalog result</th></tr>%s</table>" % "".join(rows)
                 if rows else "")
        return ("<div style='font-family:monospace;white-space:pre-wrap;border:1px solid #ccc;"
                "padding:8px;border-radius:6px'><b>Q:</b> %s\n\n%s</div><div style='margin:4px 0'>%s"
                " &nbsp; %d tokens, %.1fs</div>%s"
                % (html.escape(self.question), "".join(parts), legend, self.n_tokens,
                   self.seconds, table))


class PresencePenalty:
    """``presence_penalty`` as in the OpenAI / vLLM API (transformers only has
    the multiplicative ``repetition_penalty``): subtract ``penalty`` from the
    logit of every token already present in the *generated* text (the prompt
    is not counted).  Qwen3.5 recommends 1.5 in non-thinking mode."""

    def __init__(self, penalty, prompt_len):
        self.penalty = penalty
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores):
        import torch
        gen = input_ids[:, self.prompt_len:]
        if gen.shape[1] == 0 or not self.penalty:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, gen, True)
        return scores - self.penalty * seen.to(scores.dtype)


class DeadEndGuard:
    """Last logits processor.  (1) The turn ends right after ``</answer>``
    (otherwise the model may go on, open new tools, and contradict itself).
    (2) A row with no allowed token (every score -inf) would make sampling
    fail with a CUDA assert and kill the run: end that answer with the
    end-of-turn token instead, and keep what led there."""

    ANSWER_END = "</answer>"

    def __init__(self, tokenizer, prompt_len, processor=None, tail=40):
        tok = raw_tokenizer(tokenizer)
        end = tok.convert_tokens_to_ids("<|im_end|>")
        self.end_id = end if isinstance(end, int) and end != tok.unk_token_id else tok.eos_token_id
        self.tok, self.prompt_len, self.processor, self.tail = tok, prompt_len, processor, tail
        self.events = []
        self.ended = {}

    def __call__(self, input_ids, scores):
        import torch
        for b in range(input_ids.shape[0]):
            gen = input_ids[b, self.prompt_len:]
            if gen.shape[0] and self.tok.decode(gen[-6:]).rstrip().endswith(self.ANSWER_END):
                self.ended[b] = True
            if self.ended.get(b):
                scores[b, :] = -float("inf")
                scores[b, self.end_id] = 0.0
        dead = (~torch.isfinite(scores) | (scores == -float("inf"))).all(dim=-1)
        for b in dead.nonzero().flatten().tolist():
            gen = input_ids[b, self.prompt_len:]
            active = None
            try:
                g = self.processor.states[b, 0].active_generation
                active = None if g is None else dict(
                    cls=type(g).__name__, text=getattr(g, "text", None),
                    error=getattr(g, "error", None))
            except Exception:
                pass
            self.events.append(dict(step=int(gen.shape[0]), active=active,
                                    tail=self.tok.decode(gen[-self.tail:])))
            scores[b, :] = -float("inf")
            scores[b, self.end_id] = 0.0
        return scores


class ToolCallCap:
    """A hard budget on tool calls, shared by ``<kg>`` and ``<rule>``.

    A call is counted when its block closes (``</kg>``, or the ``</result>``
    that follows every ``<rule>``).  After ``max_calls`` calls ``force_text``
    (the ``<answer>`` opening) is forced right after the last block; from the
    moment ``<answer>`` is written, by the model or forced, no new tool call
    can start (the first tokens of ``<kg>`` / ``<rule>`` are blocked, ``</``
    stays allowed).  With ``warn_at`` = k > 0, ``warn_text`` is forced once,
    right after the call that leaves k calls.  Applied after the constraint
    processor, so it only acts at the free positions between blocks.
    ``fired[b]`` / ``warned[b]`` / ``calls[b]`` record what happened in row b.
    Same behaviour as ``max_tool_calls`` in feat/sentinel-count-branches."""

    # no tag inside: forced tokens are generated text, a "<rule>" here would open a block
    WARN_TEXT = ("[{left} tool calls left: for several answers define ans(X), show it and "
                 "answer with @ans; otherwise answer now.]\n")

    def __init__(self, tokenizer, prompt_len, max_calls=15, warn_at=0,
                 force_text="\n<answer>\n", warn_text=None,
                 closes=(KG_CLOSE, " </result>\n"), block_texts=("<", " <")):
        self.tok = raw_tokenizer(tokenizer)
        self.prompt_len, self.max_calls, self.warn_at = prompt_len, max_calls, warn_at
        self.closes = closes
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)
        self.force_ids = enc(force_text)
        self.warn_ids = enc((warn_text or self.WARN_TEXT).format(left=warn_at)) if warn_at else []
        self.block_ids = sorted({enc(t)[0] for t in block_texts if len(enc(t)) == 1})
        self.queue, self.kind, self.answered = {}, {}, {}
        self.fired, self.warned, self.calls, self.seen = {}, {}, {}, {}

    def _start(self, scores, b, ids, kind):
        self.queue[b], self.kind[b] = list(ids), kind
        self._step(scores, b)

    def _step(self, scores, b):
        """Force the next queued token; the answer opening ends with ``answered``."""
        token = self.queue[b].pop(0)
        keep = scores[b, token].clone()
        scores[b, :] = -float("inf")
        scores[b, token] = keep if keep > -float("inf") else 0.0
        if not self.queue[b] and self.kind[b] == "answer":
            self.answered[b] = True

    TAIL = 16          # tokens decoded per step: enough for "<answer>" and the closes

    def _block(self, scores, b):
        """No new tool after the answer, unless a constrained generation forces
        "<" (e.g. the tail of a rule): an empty row cannot be sampled."""
        import torch
        keep = scores[b, self.block_ids].clone()
        scores[b, self.block_ids] = -float("inf")
        if not torch.isfinite(scores[b]).any():
            scores[b, self.block_ids] = keep

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            if self.queue.get(b):
                self._step(scores, b)
                continue
            if self.answered.get(b):
                self._block(scores, b)
                continue
            gen = input_ids[b, self.prompt_len:]
            n = gen.shape[0]
            if n == 0 or self.seen.get(b) == n:
                continue
            self.seen[b] = n
            # incremental: only the last tokens are decoded; each close is counted
            # once, at the step where the text ends with it
            tail = self.tok.decode(gen[-self.TAIL:], skip_special_tokens=True)
            if "<answer>" in tail:
                self.answered[b] = True
                self._block(scores, b)
                continue
            if not tail.endswith(self.closes):
                continue
            calls = self.calls[b] = self.calls.get(b, 0) + 1
            if calls >= self.max_calls:
                self.fired[b] = True
                self._start(scores, b, self.force_ids, "answer")
            elif self.warn_ids and not self.warned.get(b) and self.max_calls - calls <= self.warn_at:
                self.warned[b] = True
                self._start(scores, b, self.warn_ids, "warn")
        return scores


# Qwen3.5 model card, instruct (non-thinking) mode, general tasks
QWEN35_NOTHINK_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                               presence_penalty=1.5)


class FullModeSession:
    """Model + tokenizer + KG + prompt: ``session.ask(question)`` -> Trace."""

    def __init__(self, model, tokenizer, kg, prompt_messages, entity_index=None,
                 kg_mode=True, rule_mode=True, rule_kwargs=None, kg_kwargs=None,
                 show_mode=True, answer_ref=True):
        self.model, self.tokenizer, self.kg = model, tokenizer, kg
        self.prompt_messages = prompt_messages
        self.processor = build_full_mode_processor(
            tokenizer, kg, entity_index=entity_index, kg_mode=kg_mode,
            rule_mode=rule_mode, rule_kwargs=rule_kwargs, kg_kwargs=kg_kwargs,
            show_mode=show_mode, answer_ref=answer_ref)

    def prompt(self, question, thinking=False):
        messages = list(self.prompt_messages) + [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)

    def ask(self, question, max_new_tokens=768, do_sample=False, thinking=False,
            keep_rules=False, streamer=None, constrained=True, presence_penalty=0.0,
            max_calls=0, warn_at=0, warn_text=None, prefix="", **gen_kwargs):
        """``max_calls`` > 0: a hard budget on ``<kg>`` + ``<rule>`` calls, with an
        optional warning ``warn_at`` calls before the end (see :class:`ToolCallCap`);
        ``Trace.capped`` / ``warned`` / ``n_calls`` record it."""
        import torch
        if not keep_rules:
            self.kg.reset_rules()
        self.processor.reset_states()
        tok = raw_tokenizer(self.tokenizer)
        # ``prefix``: text already generated for this turn (e.g. a closed
        # <think> block), part of the prompt: no pattern fires inside it
        inputs = tok(self.prompt(question, thinking) + prefix,
                     return_tensors="pt").to(self.model.device)
        if do_sample:
            gen_kwargs = dict(dict(temperature=0.7, top_p=0.8, top_k=20), **gen_kwargs)
        procs = [self.processor] if constrained else []
        if presence_penalty:
            # before the constraint mask, so a forced token stays the only option
            procs.insert(0, PresencePenalty(presence_penalty, inputs.input_ids.shape[1]))
        cap = None
        if max_calls:
            cap = ToolCallCap(self.tokenizer, inputs.input_ids.shape[1], max_calls=max_calls,
                              warn_at=warn_at, warn_text=warn_text)
            procs.append(cap)
        guard = DeadEndGuard(self.tokenizer, inputs.input_ids.shape[1], self.processor)
        procs.append(guard)
        # the guard's end-of-turn token must also stop generate(), or the forced
        # token is repeated until max_new_tokens
        eos = gen_kwargs.pop("eos_token_id", None) or getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None) or []
        eos = [eos] if isinstance(eos, int) else list(eos)
        if guard.end_id is not None and guard.end_id not in eos:
            eos.append(guard.end_id)
        if eos:
            gen_kwargs["eos_token_id"] = eos
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs, logits_processor=procs,
                max_new_tokens=max_new_tokens, do_sample=do_sample, num_beams=1,
                streamer=streamer, **gen_kwargs)
        gen = out[0][inputs.input_ids.shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        state = self.processor.states[0, 0]
        history = list(state.generation_history)
        if state.active_generation is not None:
            history.append(state.active_generation)
        paths, rules, shows = [], [], []
        for g in history:
            if isinstance(g, KnowledgeGraphGeneration):
                paths.extend(g.generated_path_metadata)
            elif isinstance(g, RuleGeneration):
                rules.append(g)
            elif isinstance(g, HeadRefGeneration) and g.mode == "show":
                shows.append(g)
        trace = Trace(question, text, paths, rules, time.time() - t0, len(gen), self.kg,
                      shows=shows)
        if cap is not None:
            trace.capped, trace.warned = bool(cap.fired.get(0)), bool(cap.warned.get(0))
        trace.dead_end = guard.events
        return trace
