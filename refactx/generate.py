from transformers import LogitsProcessorList
from refactx.index import DictIndex, Index
from refactx.fact_format import get_format
from transformers.generation.logits_process import LogitsProcessor
from transformers import ProcessorMixin
import torch
from copy import deepcopy
import math
import types
from dataclasses import dataclass, field
from typing import Callable, Type
from concurrent.futures import ThreadPoolExecutor

from refactx.index import EmptyIndexException, TripleNotFoundException


def patch_model(model, verbose=True):
    _get_running_beams_for_next_iteration_original = model.__class__._get_running_beams_for_next_iteration

    def _get_running_beams_for_next_iteration_patch(self,*args, **kwargs):
        global CONSTRAINED_STATES
        running_sequences, running_beam_scores, running_beam_indices = _get_running_beams_for_next_iteration_original(self, *args, **kwargs)
        CONSTRAINED_STATES.beam_idx = running_beam_indices
        return running_sequences, running_beam_scores, running_beam_indices

    model._get_running_beams_for_next_iteration = types.MethodType(_get_running_beams_for_next_iteration_patch, model)

    if verbose:
        print('WARNING: this patching method relies on shared mutable global state to support constrained generation with beam search. It is not thread-safe and may produce incorrect results in concurrent or multi-process setups (e.g. multiple workers).')


# ---------------------------------------------------------------------------
# PatternConfig — registers a pattern with its generation class
# ---------------------------------------------------------------------------

@dataclass
class PatternConfig:
    pattern: str
    generation_class: Type
    config: dict = field(default_factory=dict)
    # if set, the pattern fires when the last token is one of these ids (e.g. the
    # tokens that are an opening backtick), instead of on the decoded text
    trigger_ids: frozenset | None = None
    # if set, the pattern also fires when its last characters are merged with
    # the following text in one token (Qwen: "<ent" + ">A"); the text after the
    # pattern is left in ``state.bridge_tail`` for the generation to consume
    bridge: bool = False


# ---------------------------------------------------------------------------
# PatternConstrainedGeneration — base class for all constrained generation
# ---------------------------------------------------------------------------

class PatternConstrainedGeneration:
    """Base class for constrained generation logic.

    Subclasses implement ``constrain()`` which is called on every token
    while the generation is active.  Set ``self.done = True`` when the
    generation is complete; the state will move it to ``generation_history``.
    """

    def __init__(self, state, tokenizer, start_idx):
        self.state = state
        self.tokenizer = tokenizer
        self.start_idx = start_idx
        self.done = False

    def constrain(self, sequence, mask, mask_idx):
        raise NotImplementedError

    def on_complete(self):
        pass


# ---------------------------------------------------------------------------
# FactGeneration — trie-guided triple generation (was constrained_generation)
# ---------------------------------------------------------------------------

class FactGeneration(PatternConstrainedGeneration):
    """Generates facts guided by a KB trie, in the ``fact_format`` surface form
    (``<S> <r> <O> .`` or ``S -> r -> O .``, see :mod:`refactx.fact_format`)."""

    def __init__(self, state, tokenizer, start_idx,
                 index, sentinel=True, sentinel_text=None,
                 avoid_duplicates=True, eot='\n', fact_format='angle',
                 abbrev=False, max_block_facts=10, exhausted_relations=True, qual_index=None):
        super().__init__(state, tokenizer, start_idx)
        self.index = index
        # tick format: qualifier lines (``S -- r --> O @ q --> v``) share the
        # prefix of their fact.  While objects are enumerated with ``,`` they are
        # not counted, so an object whose fact is listed is exhausted and the
        # enumeration ends in "no further records".
        self.qual_index = qual_index
        self._enumerating = False
        # False: at relation level only relations with unseen facts are offered
        # (as for objects); the relation-level sentinel then fires only when the
        # subject has nothing left.
        self.exhausted_relations = exhausted_relations
        # RDF (Turtle) abbreviations inside one <fact> block: where a fact can end,
        # " ;" goes on with the same subject and " ," with the same subject and
        # relation; each abbreviated fact is matched against the trie as the full
        # fact (see constrain).
        self.abbrev = abbrev
        self.max_block_facts = max_block_facts
        self._base, self._seg, self._sep_at, self._block_facts = [], 0, None, 0
        self.sentinel = sentinel
        self.fact_format = get_format(fact_format)
        self.sentinel_text = sentinel_text or self.fact_format.sentinel_object
        self.sentinel_prefix_text = self.fact_format.sentinel_prefix
        self.avoid_duplicates = avoid_duplicates

        self.eot_tokens = []
        if eot is not None:
            if isinstance(eot, str):
                if isinstance(tokenizer, ProcessorMixin):
                    encoded = tokenizer.tokenizer.encode(eot, add_special_tokens=False)
                else:
                    encoded = tokenizer.encode(eot, add_special_tokens=False)
            else:
                encoded = list(eot)
            self.eot_tokens = encoded
        self.eot_remaining = []

        self._sentinel_ids_cache = None
        self.completed_with_sentinel = False
        self.prev_exhausted = set()

        # Structural decoding flags.  Both transitions are monotonic within a
        # triple, so once they become true we no longer need to decode the
        # whole generated prefix on every token.
        self._at_or_past_object = False
        self._in_object = False

    def _sentinel_ids(self):
        if self._sentinel_ids_cache is None:
            if isinstance(self.tokenizer, ProcessorMixin):
                self._sentinel_ids_cache = self.tokenizer.tokenizer.encode(
                    self.sentinel_text, add_special_tokens=False)
            else:
                self._sentinel_ids_cache = self.tokenizer.encode(
                    self.sentinel_text, add_special_tokens=False)
        return self._sentinel_ids_cache

    def _begin_sentinel(self, mask, mask_idx, sequence=None, sentinel_text=None):
        """Start emitting sentinel tokens.

        Parameters
        ----------
        sentinel_text : str, optional
            Override the default ``self.sentinel_text`` for this invocation.
            Use this to emit a level-appropriate sentinel (e.g. with
            surrounding ``<>`` and ``.`` at subject/relation level).
        """
        if sentinel_text is not None:
            if isinstance(self.tokenizer, ProcessorMixin):
                ids = self.tokenizer.tokenizer.encode(
                    sentinel_text, add_special_tokens=False)
            else:
                ids = self.tokenizer.encode(
                    sentinel_text, add_special_tokens=False)
        else:
            ids = self._sentinel_ids()
        mask[mask_idx, :] = -math.inf
        mask[mask_idx, ids[0]] = 0
        self.state.sentinel_remaining = list(ids[1:])
        if not self.completed_with_sentinel and self.state.on_sentinel_generated is not None:
            self.state.on_sentinel_generated()
        self.completed_with_sentinel = True
        if sequence is not None:
            self._sentinel_triple = sequence[:]
        if not self.state.sentinel_remaining:
            self._queue_eot_or_finish()

    def _visited_tokens(self, state, sequence, possible_tokens):
        """{token: facts already generated below it}.  An index that matches
        facts on something other than token ids (the byte walk) counts them itself."""
        visited_counts = getattr(self.index, 'visited_counts', None)
        if visited_counts is not None:
            return visited_counts(state.cache_index, sequence, possible_tokens)
        visited, _ = state.cache_index.next_tokens(sequence)
        return visited

    def _emit_next(self, remaining, mask, mask_idx, on_complete):
        """Constrain the next token in a queued terminal sequence."""
        nxt = remaining.pop(0)
        mask[mask_idx, :] = -math.inf
        mask[mask_idx, nxt] = 0
        if not remaining:
            on_complete()

    def _queue_eot_or_finish(self):
        """Queue the EOT sequence, or finish when no EOT is configured."""
        if self.eot_tokens:
            self.eot_remaining = list(self.eot_tokens)
        else:
            self._finish()

    def _start_eot(self, mask, mask_idx):
        """Start emitting EOT immediately from the current mask row."""
        self._queue_eot_or_finish()
        if self.eot_remaining:
            self._emit_next(self.eot_remaining, mask, mask_idx, self._finish)

    def _finish(self):
        # print('finish')
        if self.completed_with_sentinel and hasattr(self, '_sentinel_triple'):
            # recorded, but not added to the visit counts: a partial sequence
            # counted as a fact would make its live siblings look exhausted
            record = getattr(self.state, 'record_sentinel', None) or self.state.cache_add
            record(self._sentinel_triple, self.start_idx)
            # a dead end on this subject: its exhausted relations are not offered again
            subj = self._subject_key(self._sentinel_triple)
            if subj is not None:
                dead = getattr(self.state, 'fact_dead_subjects', None)
                if dead is None:
                    dead = set()
                    setattr(self.state, 'fact_dead_subjects', dead)
                dead.add(subj)
        # consecutive <fact> calls that found nothing new (only a sentinel)
        found_nothing = self.completed_with_sentinel and self._block_facts == 0
        streak = getattr(self.state, 'sentinel_streak', 0)
        setattr(self.state, 'sentinel_streak', streak + 1 if found_nothing else 0)
        self.state.subtree_cache.reset()
        self.state.sentinel_remaining = []
        self.state.state = 0
        self.done = True

    def _structural_flags(self, sequence):
        """Return ``(at_or_past_object, in_object)`` for the generated prefix.

        The condition is monotonic: once a triple has reached the object level
        (or entered an object entity) it never goes back.  Re-decoding the full
        prefix on every token made object generation O(T^2) in tokenizer work.
        """
        if self._at_or_past_object and self._in_object:
            return True, True
        decoded = (self.tokenizer or self.state.tokenizer).decode(sequence)
        if not self._at_or_past_object:
            self._at_or_past_object = self.fact_format.structure(decoded)[0] >= 2
        if not self._in_object:
            self._in_object = self.fact_format.in_object(decoded)
        return self._at_or_past_object, self._in_object

    def _subject_key(self, sequence):
        """Token prefix of the completed subject of ``sequence`` (None if the
        subject is not complete)."""
        tok = self.tokenizer or self.state.tokenizer
        if self.fact_format.structure(tok.decode(sequence))[0] < 1:
            return None
        return tuple(self._prefix(sequence, 1))

    def _encode1(self, text):
        tok = getattr(self.tokenizer, 'tokenizer', self.tokenizer)
        ids = tok.encode(text, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def _abbrev_tokens(self):
        if not hasattr(self, '_abbrev_ids'):
            end = getattr(self.fact_format, 'END', None)
            self._abbrev_ids = (self._encode1(end or ' .'), self._encode1(' ;'), self._encode1(' ,'))
        return self._abbrev_ids

    def _prefix(self, fact, level):
        """Shortest token prefix of ``fact`` with ``level`` components done
        (1: subject, 2: subject and relation), as the trie tokenizes it."""
        tok = self.tokenizer or self.state.tokenizer
        for i in range(1, len(fact) + 1):
            if self.fact_format.structure(tok.decode(fact[:i]))[0] >= level:
                return list(fact[:i])
        return list(fact)

    def constrain(self, sequence, mask, mask_idx):
        if not self.abbrev:
            return self._constrain(sequence, mask, mask_idx)
        dot, semi, comma = self._abbrev_tokens()
        seq = list(sequence)
        if self._sep_at is not None and len(seq) == self._sep_at + 1:
            if seq[-1] in (semi, comma):
                # the model abbreviated: the fact before the separator is complete
                fact = self._base + seq[self._seg:self._sep_at] + [dot]
                self.state.cache_add(fact, self.start_idx)
                self._block_facts += 1
                level = 1 if seq[-1] == semi else 2
                self._enumerating = level == 2
                self._base, self._seg = self._prefix(fact, level), len(seq)
                self._at_or_past_object, self._in_object = level >= 2, False
                self.prev_exhausted = set()
            self._sep_at = None
        virtual = self._base + seq[self._seg:]
        self._constrain(virtual, mask, mask_idx)
        if (None in (dot, semi, comma) or self.done or self.state.sentinel_remaining
                or self.eot_remaining or self._block_facts + 1 >= self.max_block_facts
                or mask[mask_idx, dot] != 0 or mask[mask_idx, semi] == 0 or mask[mask_idx, comma] == 0):
            return
        try:
            after, _ = self.index.next_tokens(virtual + [dot], state=self.state, probe=True)
        except Exception:
            return
        if not after:  # " ." would end the fact: " ;" / " ," may go on instead
            mask[mask_idx, semi] = 0
            mask[mask_idx, comma] = 0
            self._sep_at = len(seq)

    def _constrain(self, sequence, mask, mask_idx):
        state = self.state

        # Mid-sentinel: keep emitting the "no further records" object token by token.
        if state.sentinel_remaining:
            self._emit_next(
                state.sentinel_remaining, mask, mask_idx,
                self._queue_eot_or_finish)
            return

        if self.eot_remaining:
            self._emit_next(
                self.eot_remaining, mask, mask_idx, self._finish)
            return

        possible_tokens, _ = self.index.next_tokens(sequence, state=state)

        if not self.sentinel:
            # ---- original behaviour: prune exhausted branches ----
            if self.avoid_duplicates:
                try:
                    visited_tokens = self._visited_tokens(state, sequence, possible_tokens)
                    state.cache_index.subtract_tokens(possible_tokens, visited_tokens)
                except EmptyIndexException:
                    pass
                except TripleNotFoundException:
                    pass

            possible_tokens = list(possible_tokens.keys())

            if len(possible_tokens) == 0:
                state.cache_add(sequence, self.start_idx)
                if self.eot_tokens:
                    self._start_eot(mask, mask_idx)
                    return
                self._finish()
            else:
                vocab_size = mask.shape[-1]
                invalid_tokens = [t for t in possible_tokens if t < 0 or t >= vocab_size]
                if invalid_tokens:
                    raise ValueError(
                        f"Invalid token ids in constrained generation: {invalid_tokens[:10]} "
                        f"(showing up to 10) with vocab_size={vocab_size}"
                    )

            mask[mask_idx, possible_tokens] = 0
            return

        # ---- sentinel-enabled behaviour ----
        # If the model just picked an exhausted token (remaining == 0)
        # on the previous step, fire the sentinel — there are no valid
        # children left down this branch.
        if sequence and sequence[-1] in self.prev_exhausted:
            _, in_object = self._structural_flags(sequence)
            if in_object:
                self._begin_sentinel(mask, mask_idx, sequence=sequence)
            else:
                self._begin_sentinel(
                    mask, mask_idx, sequence=sequence,
                    sentinel_text=self.sentinel_prefix_text)
            return

        # Compute *live* (remaining > 0) and *exhausted* (remaining == 0)
        # dicts.  Over-visited tokens (remaining < 0) are discarded.
        # Both live and exhausted are always offered — the prev_exhausted
        # check above catches when the model enters a dead end.
        live = {}
        exhausted = {}
        if self.qual_index is not None and self._enumerating and possible_tokens:
            try:
                qual_next, _ = self.qual_index.next_tokens(sequence)
            except Exception:
                qual_next = {}
            if qual_next:
                possible_tokens = {t: n - qual_next.get(t, 0) for t, n in possible_tokens.items()
                                   if n - qual_next.get(t, 0) > 0}
                if not possible_tokens:  # only qualifiers are left: no further objects
                    self._begin_sentinel(mask, mask_idx, sequence=sequence)
                    return
        if self.avoid_duplicates:
            visited_tokens = {}
            try:
                visited_tokens = self._visited_tokens(state, sequence, possible_tokens)
            except EmptyIndexException:
                pass
            except TripleNotFoundException:
                pass
            for tok, total in possible_tokens.items():
                remaining = total - visited_tokens.get(tok, 0)
                if remaining > 0:
                    live[tok] = remaining
                elif remaining == 0:
                    exhausted[tok] = remaining
        else:
            live = dict(possible_tokens)

        dead_prefixes = getattr(state, 'fact_dead_prefixes', None)
        if dead_prefixes and exhausted:  # a dead end already answered is not offered again
            exhausted = {t: r for t, r in exhausted.items()
                         if tuple(sequence) + (t,) not in dead_prefixes}
        self.prev_exhausted = set(exhausted.keys())

        if len(possible_tokens) == 0:
            # Index itself has nothing at this prefix — record and emit EOT.
            state.cache_add(sequence, self.start_idx)
            if self.eot_tokens:
                self._start_eot(mask, mask_idx)
                return
            self._finish()
            mask[mask_idx, :] = 0
            return

        # At subject / relation levels offer live + exhausted so the
        # model can explore exhausted branches (prev_exhausted catches
        # it on the next call).  At object+ levels only live tokens
        # are offered — exhausted objects must not be re-chosen.
        at_or_past_object, _ = self._structural_flags(sequence)

        if at_or_past_object:
            offer_keys = list(live.keys())
        elif exhausted and not self.exhausted_relations and self._subject_key(sequence) is not None:
            offer_keys = list(live.keys())
        elif exhausted and self._subject_key(sequence) in getattr(state, 'fact_dead_subjects', ()):
            # this subject already gave "no further records": its exhausted
            # relations stay closed instead of looping into the sentinel again
            offer_keys = list(live.keys())
        else:
            offer_keys = list(set(list(live.keys()) + list(exhausted.keys())))

        if offer_keys:
            vocab_size = mask.shape[-1]
            valid_keys = [t for t in offer_keys if 0 <= t < vocab_size]
            mask[mask_idx, valid_keys] = 0
        else:
            # ALL children over-visited (remaining < 0) — fire sentinel.
            _, in_object = self._structural_flags(sequence)
            if in_object:
                self._begin_sentinel(mask, mask_idx, sequence=sequence)
            else:
                self._begin_sentinel(
                    mask, mask_idx, sequence=sequence,
                    sentinel_text=self.sentinel_prefix_text)


# ---------------------------------------------------------------------------
# CountBranchesGeneration — <count> <S> <R> tool call
# ---------------------------------------------------------------------------

def _count_completed_angle_groups(text: str) -> tuple[int, bool]:
    """Count completed ``<...>`` groups in *text*.

    Returns ``(groups, inside_group)``.  The count tool uses this to find the
    ``<Subject> <Relation>`` boundary: the count must be taken after exactly
    two completed groups, never mid-entity/mid-relation and never after the
    object has started.
    """
    groups = 0
    inside_group = False
    for char in text:
        if char == '<':
            inside_group = True
        elif char == '>' and inside_group:
            groups += 1
            inside_group = False
    return groups, inside_group


class CountBranchesGeneration(PatternConstrainedGeneration):
    """Handles ``<count> <Subject> <Relation>`` tool calls.

    Triggered when the state detects ``<count>``.  Collects prefix tokens
    until the model emits a newline at the ``<Subject> <Relation>`` boundary,
    counts KB leaves, then forces ``= <count>\\n</count>``.
    """

    MODE_COLLECTING = 0
    MODE_EMITTING = 1

    def __init__(self, state, tokenizer, start_idx, kb_index, delimiter="\n", eot="</count>\n",
                 fact_format='angle'):
        super().__init__(state, tokenizer, start_idx)
        self.kb_index = kb_index
        self.fact_format = get_format(fact_format)
        # Arrow format: ``<count> S -> r`` + newline.  The closing separator is
        # appended by the tool (``S -> r ->``), so the model never has to emit
        # `` ->\n`` (one merged token in Qwen3) and relation prefixes such as
        # ``film`` vs ``film performance`` are counted separately.
        self.separator_ids = {
            self._encode(sep)[0]: sep for sep in self.fact_format.separators}
        self.subject_separator = None
        self.mode = self.MODE_COLLECTING
        self.prefix_tokens: list[int] = []
        self.count_tokens: list[int] = []
        self.calls: list[tuple[str, int]] = []
        encoded_delim = self._encode(delimiter)
        if len(encoded_delim) != 1:
            raise ValueError(
                "CountBranchesGeneration requires a single-token delimiter; "
                f"{delimiter!r} encodes to {encoded_delim}"
            )
        self.delimiter_token = encoded_delim[0]
        self.eot = eot

    def _encode(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "tokenizer"):
            return self.tokenizer.tokenizer.encode(text, add_special_tokens=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _decode(self, token_ids) -> str:
        return self.tokenizer.decode(token_ids)

    def _count_at_prefix(self, prefix_token_ids: list[int]) -> int:
        import logging
        _log = logging.getLogger(__name__)
        try:
            # For PostgresTrieIndex: if the prefix exceeds switch_parameter,
            # the index can't resolve it in one shot — it needs a warmed-up
            # subtree cache.  Warm it by querying with the truncated prefix
            # first, then query with the full prefix.
            sp = getattr(self.kb_index, 'switch_parameter', None)
            if sp is not None and len(prefix_token_ids) >= sp - 1:
                warm = prefix_token_ids[:sp - 1]
                self.kb_index.next_tokens(warm, state=self.state)

            next_tokens, _ = self.kb_index.next_tokens(
                prefix_token_ids, state=self.state)
        except Exception as exc:
            _log.warning(
                "count_branches: lookup failed for prefix %s: %s",
                prefix_token_ids, exc)
            return 0
        if not next_tokens:
            _log.warning(
                "count_branches: no children for prefix %s (%r)",
                prefix_token_ids,
                self.tokenizer.tokenizer.decode(prefix_token_ids)
                    if hasattr(self.tokenizer, 'tokenizer')
                    else prefix_token_ids)
            return 0
        return sum(next_tokens.values())

    def _finish_collecting(self, mask, mask_idx):
        self.state.tool_calls += 1
        prefix = list(self.prefix_tokens)
        if self.subject_separator is not None:
            prefix.append(self.subject_separator)
        count = self._count_at_prefix(prefix)
        prefix_text = self._decode(self.prefix_tokens).strip()
        self.calls.append((prefix_text, count))
        if self.state.on_count_generated is not None:
            self.state.on_count_generated(prefix_text, count)
        count_str = f"= {count}\n{self.eot}"
        self.count_tokens = self._encode(count_str)
        self.mode = self.MODE_EMITTING
        self._emit_count(mask, mask_idx)

    def constrain(self, sequence, mask, mask_idx):
        last_token = sequence[-1] if sequence else None

        if self.mode == self.MODE_COLLECTING:
            if last_token == self.delimiter_token:
                self._finish_collecting(mask, mask_idx)
                return

            if last_token is not None:
                self.prefix_tokens.append(last_token)

            # Only offer the delimiter once the model has completed a subject
            # and a relation (two balanced ``<...>`` groups).  Offering it at
            # every step lets the model stop mid-entity/mid-relation, which
            # counts leaves of a partial prefix, or run past the relation into
            # the object, which degenerates to counting the single terminator
            # leaf.  Once the boundary is reached, force the delimiter and do
            # not offer any object tokens.
            if self.fact_format.name == "dash":
                self._constrain_dash(mask, mask_idx)
                return
            if self.separator_ids:
                self._constrain_arrow(mask, mask_idx, last_token)
                return
            groups, inside_group = _count_completed_angle_groups(
                self._decode(self.prefix_tokens))
            if groups >= 2 and not inside_group:
                mask[mask_idx, self.delimiter_token] = 0
                return

            possible_tokens, _ = self.kb_index.next_tokens(
                self.prefix_tokens, state=self.state)
            possible_tokens = [
                token for token in possible_tokens
                if isinstance(token, int) and 0 <= token < mask.shape[-1]
            ]
            if possible_tokens:
                mask[mask_idx, possible_tokens] = 0
            else:
                # Dead end before the <Subject> <Relation> boundary: the only
                # escape is to finish the call (the count will be 0).
                mask[mask_idx, self.delimiter_token] = 0

        elif self.mode == self.MODE_EMITTING:
            self._emit_count(mask, mask_idx)

    def _constrain_dash(self, mask, mask_idx):
        """Collecting step for the dash format (``<count> S - r ->`` + newline).

        The model writes the direction itself; after it only the newline is
        allowed, and the count is taken at ``S - r ->`` (or ``<-``).
        """
        if self.fact_format.structure(self._decode(self.prefix_tokens))[0] >= 2:
            mask[mask_idx, self.delimiter_token] = 0
            return
        try:
            possible, _ = self.kb_index.next_tokens(self.prefix_tokens, state=self.state)
        except Exception:
            possible = {}
        possible = [t for t in possible if isinstance(t, int) and 0 <= t < mask.shape[-1]]
        if possible:
            mask[mask_idx, possible] = 0
        else:
            mask[mask_idx, self.delimiter_token] = 0

    def _constrain_arrow(self, mask, mask_idx, last_token):
        """Collecting step for the arrow format (``<count> S -> r`` + newline)."""
        if (self.subject_separator is None and last_token in self.separator_ids
                and self.fact_format.structure(self._decode(self.prefix_tokens))[0] == 1):
            self.subject_separator = last_token
        try:
            possible, _ = self.kb_index.next_tokens(self.prefix_tokens, state=self.state)
        except Exception:
            possible = {}
        possible = [t for t in possible if isinstance(t, int) and 0 <= t < mask.shape[-1]]
        if self.subject_separator is not None:
            # Inside the relation: the separator closes it, so offer the
            # delimiter instead of the separator itself.
            if self.subject_separator in possible:
                possible = [t for t in possible if t != self.subject_separator]
                mask[mask_idx, self.delimiter_token] = 0
        if possible:
            mask[mask_idx, possible] = 0
        else:
            mask[mask_idx, self.delimiter_token] = 0

    def _emit_count(self, mask, mask_idx):
        if self.count_tokens:
            nxt = self.count_tokens.pop(0)
            mask[mask_idx, :] = -math.inf
            if 0 <= nxt < mask.shape[-1]:
                mask[mask_idx, nxt] = 0
            if not self.count_tokens:
                self.done = True
        else:
            self.done = True


# ---------------------------------------------------------------------------
# PatternConstrainedState — per-beam state machine
# ---------------------------------------------------------------------------

def _copy_value(value, memo):
    """Copy a state attribute. Lists of ints (token ids) are copied with list();
    deepcopy on every element dominated beam snapshots."""
    if value is None or type(value) in (int, float, str, bool):
        return value
    if type(value) is list:
        if value and type(value[0]) is int:
            return list(value)
        return [_copy_value(item, memo) for item in value]
    return deepcopy(value, memo)


class PatternConstrainedState():
    def __init__(self, tokenizer, cache_index, subtree_cache, state=0,
                 debug=False, regex_window=10, ignore_case=True,
                 thinking_end_pattern='</think>', max_tool_calls=None) -> None:

        self.NORMAL_GENERATION = 0
        self.CONSTRAINED_GENERATION = 1

        self.token_ids = []
        self.input_ids = []

        self.tokenizer = tokenizer
        self.regex_window = regex_window

        self.ignore_case = ignore_case

        self.patterns: list[PatternConfig] = []
        self.active_generation: PatternConstrainedGeneration | None = None
        self.generation_history: list[PatternConstrainedGeneration] = []

        self.state = state
        self.cursor = 0
        # KB table used by RoutedIndex for this decode row (set by the caller).
        self.index_table = None

        self.cache_index = cache_index
        self.on_triple_generated: Callable[[list[int]], None] | None = None
        # Exact decoder-side tool callbacks: fire when the constrained decoder
        # actually computes a count or emits an exhausted-retrieval sentinel.
        self.on_count_generated: Callable[[str, int], None] | None = None
        self.on_sentinel_generated: Callable[[], None] | None = None
        self.generated_triples = []
        self.generated_triples_idx = []
        self.generated_triples_str = []

        self.subtree_cache = subtree_cache

        self.sentinel_remaining = []

        # Retrieval budget: after this many completed fact/count calls the
        # decoder is forced to open the answer section, which prevents the
        # retrieval loops that otherwise run into max_new_tokens.
        self.max_tool_calls = max_tool_calls
        self.tool_calls = 0
        self.ent_cache = DictIndex()  # names already looked up with <ent> (refactx.entities)
        self.ent_dead = set()  # <ent> branches answered with "no further records"
        self.ent_lists = 0
        self.fact_dead_subjects = set()  # subjects that already gave a relation-level sentinel
        self.kg = {}  # graph spans (refactx.graph_span): visited facts, listed titles, ...
        self.fact_dead_prefixes = set()  # partial facts answered with no further records
        self.sentinel_streak = 0  # consecutive <fact> calls that found only a sentinel
        self.answer_prefix_remaining = []
        self.answer_started = False

        self.thinking_end_pattern = thinking_end_pattern.lower() if ignore_case and thinking_end_pattern else thinking_end_pattern
        self._thinking_cache_reset_done = False

        self._first_call = True

        self.debug = debug
        self.debug_history = []

    def print_debug(self, tokenizer, print_class=False, end_with_newline=True):
        if print_class:
            print('{} '.format(self), end='')
        if end_with_newline:
            print()

    def first_call(self):
        if self._first_call:
            self._first_call = False
            return True
        else:
            return False

    def cache_add(self, sequence, start_idx=0):
        self.tool_calls += 1
        self.cache_index.add(sequence, new_leaf=True)
        self.generated_triples.append(sequence)
        self.generated_triples_idx.append([list(range(start_idx, len(sequence)))])
        if self.tokenizer is not None:
            self.generated_triples_str.append(self.tokenizer.decode(sequence))
        if self.on_triple_generated is not None:
            self.on_triple_generated(list(sequence))

    def record_sentinel(self, sequence, start_idx=0):
        """Like cache_add for a call that ended in "no further records": the
        partial sequence is logged and remembered as a dead end, but it is not a
        fact, so it does not enter the visit counts of cache_index."""
        self.tool_calls += 1
        self.fact_dead_prefixes.add(tuple(sequence))
        self.generated_triples.append(sequence)
        self.generated_triples_idx.append([list(range(start_idx, len(sequence)))])
        if self.tokenizer is not None:
            self.generated_triples_str.append(self.tokenizer.decode(sequence))
        if self.on_triple_generated is not None:
            self.on_triple_generated(list(sequence))

    def is_constrained(self):
        return self.active_generation is not None

    def end_of_triple_reset(self):
        self.subtree_cache.reset()
        self.sentinel_remaining = []
        self.state = 0

    def reset(self, clear_patterns=True):
        self.state = 0
        self.token_ids = []
        self.input_ids = []
        self.history = ()
        self.cursor = 0
        self.generated_triples = []
        self.generated_triples_idx = []
        self.generated_triples_str = []
        self.cache_index.reset()
        self._thinking_cache_reset_done = False
        self._first_call = True
        self.active_generation = None
        self.tool_calls = 0
        self.ent_cache = DictIndex()  # names already looked up with <ent> (refactx.entities)
        self.ent_dead = set()
        self.ent_lists = 0
        self.fact_dead_subjects = set()
        self.fact_dead_prefixes = set()
        self.sentinel_streak = 0
        self.kg = {}
        self.answer_prefix_remaining = []
        self.answer_started = False
        if clear_patterns:
            self.patterns = []
        self.generation_history = []
        self.end_of_triple_reset()

    def copy(self, other, copy=True):
        self.state = other.state
        self.tokenizer = other.tokenizer
        self.regex_window = other.regex_window
        self.index_table = other.index_table
        self.token_ids = deepcopy(other.token_ids)
        self.input_ids = deepcopy(other.input_ids)

        self.history = other.history
        self.cursor = other.cursor

        self.patterns = other.patterns
        self.active_generation = deepcopy(other.active_generation) if copy and other.active_generation else other.active_generation
        self.generation_history = deepcopy(other.generation_history) if copy else other.generation_history

        self.generated_triples = other.generated_triples.copy() if copy else other.generated_triples
        self.on_triple_generated = other.on_triple_generated
        self.on_count_generated = other.on_count_generated
        self.on_sentinel_generated = other.on_sentinel_generated
        self.cache_index = deepcopy(other.cache_index) if copy else other.cache_index
        self.subtree_cache = deepcopy(other.subtree_cache) if copy else other.subtree_cache
        self.thinking_end_pattern = other.thinking_end_pattern
        self._thinking_cache_reset_done = other._thinking_cache_reset_done
        self.max_tool_calls = other.max_tool_calls
        self.tool_calls = other.tool_calls
        self.ent_cache = deepcopy(other.ent_cache) if copy else other.ent_cache
        self.ent_dead = set(getattr(other, 'ent_dead', ())) if copy else getattr(other, 'ent_dead', set())
        self.ent_lists = getattr(other, 'ent_lists', 0)
        self.fact_dead_subjects = set(getattr(other, 'fact_dead_subjects', ()))
        self.fact_dead_prefixes = set(getattr(other, 'fact_dead_prefixes', ()))
        self.kg = {k: (set(v) if isinstance(v, set) else list(v) if isinstance(v, list) else v)
                   for k, v in getattr(other, 'kg', {}).items()}
        self.sentinel_streak = getattr(other, 'sentinel_streak', 0)
        self.answer_prefix_remaining = list(other.answer_prefix_remaining)
        self.answer_started = other.answer_started

        self.debug = other.debug
        self.debug_history = deepcopy(other.debug_history) if copy else other.debug_history

    # Attributes that are large or read-only and must be shared, not copied, when
    # a beam state is snapshotted for HF beam permutation.
    _SHARED_SNAPSHOT_ATTRS = ('tokenizer', 'index_table', 'on_triple_generated',
                              'on_count_generated', 'on_sentinel_generated')

    def _snapshot_dict(self):
        memo = {id(getattr(self, a)): getattr(self, a)
                for a in self._SHARED_SNAPSHOT_ATTRS if getattr(self, a, None) is not None}
        out = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Index) and not isinstance(value, DictIndex):
                # Shared read-only index (e.g. Postgres trie): never copy it.
                out[key] = value
                continue
            if type(value) is DictIndex:
                # Plain in-memory trie: structural clone is much cheaper than deepcopy.
                out[key] = value.copy()
                continue
            try:
                out[key] = _copy_value(value, memo)
            except TypeError:
                # Non-copyable handle (e.g. a DB connection): share it, read-only use.
                out[key] = value
        return out

    def dump(self):
        """Independent snapshot of this state (used by beam_permutation)."""
        snap = PatternConstrainedState.__new__(PatternConstrainedState)
        snap.__dict__ = self._snapshot_dict()
        return snap

    def load(self, snap, copy=True):
        """Replace this state with a snapshot. Always copies, because one snapshot
        can feed several beams."""
        self.__dict__.clear()
        self.__dict__.update(snap._snapshot_dict())

    def _decode_recent(self):
        text = self.tokenizer.decode(self.token_ids[-self.regex_window:])
        if self.ignore_case:
            text = text.lower()
        return text

    def _bridge_open(self, text, pattern):
        """The pattern ends inside the last token, which also carries more text."""
        raw = self.tokenizer.decode(self.token_ids[-1:])
        last = raw.lower() if self.ignore_case else raw  # ``text`` is lowercased too
        if not last or not text.endswith(last):
            return False
        head = text[:len(text) - len(last)]
        for k in range(len(pattern)):
            rest = pattern[k:]
            if head.endswith(pattern[:k]) and last.startswith(rest) and len(last) > len(rest):
                self.bridge_tail = raw[len(rest):]
                return True
        return False

    def _activate_generation(self, config: PatternConfig):
        start_idx = self.get_cursor()
        self.active_generation = config.generation_class(
            state=self, tokenizer=self.tokenizer, start_idx=start_idx,
            **config.config
        )
        self.state = self.CONSTRAINED_GENERATION
        self.token_ids = []
        self.cursor = 0

    def update(self, new_token):
        state = self.state
        self.token_ids.append(new_token)
        self.input_ids.append(new_token)
        self.cursor += 1

        # If a generation is active, check for completion
        if self.active_generation:
            if self.active_generation.done:
                gen = self.active_generation
                gen.on_complete()
                self.generation_history.append(gen)
                self.active_generation = None
                self.end_of_triple_reset()
                # a generation that ends on a free step (the token after it is
                # already free text) keeps that token for pattern detection
                self.token_ids = [new_token] if getattr(gen, 'keep_last_token', False) else []
            else:
                return

        # No active generation: check patterns.  Activation is anchored to the
        # end of the recent decode window, so the marker must be emitted as its
        # own token(s) at the end of the stream.  A prose mention such as
        # "`<count>`" or "<count> tool" therefore does not activate the tool;
        # this is intentional.
        text = self._decode_recent()
        for config in self.patterns:
            if config.trigger_ids is not None:
                if self.token_ids and self.token_ids[-1] in config.trigger_ids:
                    self._activate_generation(config)
                    break
                continue
            pattern = config.pattern.lower() if self.ignore_case else config.pattern
            if text.endswith(pattern):
                self.bridge_tail = ""
                self._activate_generation(config)
                break
            if config.bridge and self._bridge_open(text, pattern):
                self._activate_generation(config)
                break

        # Feat 3: detect end-of-thinking and reset duplicate cache
        if (not self._thinking_cache_reset_done and
                self.thinking_end_pattern is not None):
            normalized = "".join(text.split())
            if normalized.rstrip().endswith(self.thinking_end_pattern):
                self.cache_index.reset()
                self._thinking_cache_reset_done = True

        if self.debug:
            self.debug_history.append({
                'state': self.state,
                'token': new_token,
                'token_ids': deepcopy(self.token_ids),
                'input_ids': deepcopy(self.input_ids),
            })

    def _update_state(self, state, initial_cursor=0):
        if state != self.state:
            self.history = (self.state, self.cursor)
            self.state = state
            self.cursor = initial_cursor
            self.token_ids = []

    def get_cursor(self):
        return self.cursor


# ---------------------------------------------------------------------------
# ConstrainedStateList — 2D container [batch][beam]
# ---------------------------------------------------------------------------

class ConstrainedStateList():
    def __init__(self, states, num_beams=1, num_batches=1, debug=False, debug_tokenizer=None):
        if states == 'auto':
            assert debug_tokenizer is not None, 'debug_tokenizer must be provided when states is "auto"'
            states = []
            for _ in range(num_batches):
                batch_states = []
                for _ in range(num_beams):
                    batch_states.append(PatternConstrainedState(
                        tokenizer=debug_tokenizer,
                        cache_index=DictIndex(),
                        subtree_cache=DictIndex(),
                    ))
                states.append(batch_states)
        elif states != []:
            assert isinstance(states, list) and isinstance(states[0], list), 'ERROR: states is not a list of lists'
            assert len(states) == num_batches and len(states[0]) == num_beams, 'ERROR: states size does not match num_batches or num_beams'

        self.states = states

        self.num_beams = num_beams
        self.num_batches = num_batches
        self.beam_idx = []

        self.debug = debug
        self.debug_tokenizer = debug_tokenizer
        assert not self.debug or self.debug_tokenizer is not None

        self.num_permutations = 0

    def __getitem__(self, key):
        if isinstance(key, tuple):
            batch_key, beam_key = key

            if isinstance(batch_key, int) and isinstance(beam_key, int):
                return self.states[batch_key][beam_key]
            else:
                if isinstance(batch_key, int):
                    batch_key = slice(batch_key, batch_key + 1)
                if isinstance(beam_key, int):
                    beam_key = slice(beam_key, beam_key + 1)

                sliced_states = [row[beam_key] for row in self.states[batch_key]]

                new_num_batches = len(sliced_states)
                new_num_beams = len(sliced_states[0]) if sliced_states else 0

                return ConstrainedStateList(
                    sliced_states,
                    num_beams=new_num_beams,
                    num_batches=new_num_batches
                )

        elif isinstance(key, slice):
            return ConstrainedStateList(
                self.states[key],
                num_beams=self.num_beams,
                num_batches=len(self.states[key])
            )
        elif isinstance(key, int):
            return self.states[key]
        else:
            raise TypeError(f"Invalid argument type: {type(key)}")

    def __len__(self):
        return len(self.states) * len(self.states[0])

    def reset(self, clear_patterns=True):
        for batch in self.states:
            for state in batch:
                state.reset(clear_patterns=clear_patterns)

    def get_batch_idx(self, idx):
        return int(idx // self.num_beams)

    def get_beam_idx(self, idx):
        return int(idx % self.num_beams)

    def get_last_beam_z(self):
        z = -1
        ids = (self.beam_idx[0, 0] != -1).nonzero(as_tuple=False).squeeze()
        if ids.numel() > 0:
            if ids.dim() == 0:
                z = ids.item()
            else:
                z = ids[-1].item()
        return z

    def beam_permutation(self):
        if len(self.beam_idx) > 0:
            assert self.beam_idx.shape[0] * self.beam_idx.shape[1] == self.num_beams * self.num_batches, f'ERROR: beam_idx size unexpected: {len(self.beam_idx)} != {self.num_beams} * {self.num_batches}'
            copies = []
            for batch_i in range(self.num_batches):
                batch_copies = []
                for beam_i in range(self.num_beams):
                    batch_copies.append(self[batch_i, beam_i].dump())
                copies.append(batch_copies)
            last_beam_z = self.get_last_beam_z()
            if last_beam_z >= 0:
                if self.debug:
                    for batch_idx in range(self.beam_idx.shape[0]):
                        for num_beam in range(self.beam_idx.shape[1]):
                            print((batch_idx, num_beam), end='')
                            self.states[batch_idx][num_beam].print_debug(self.debug_tokenizer)

                for batch_idx in range(self.beam_idx.shape[0]):
                    for num_beam in range(self.beam_idx.shape[1]):
                        replacement_idx = self.beam_idx[batch_idx, num_beam, last_beam_z]
                        replacement_batch_idx = self.get_batch_idx(replacement_idx)
                        local_beam_idx = self.get_beam_idx(replacement_idx)
                        assert replacement_batch_idx == batch_idx, f'ERROR: permutating between different batches! {replacement_batch_idx} --> {batch_idx}, with num_beams {self.num_beams}. replacement_idx {replacement_idx}'
                        if num_beam != local_beam_idx:
                            self.states[batch_idx][num_beam].load(copies[batch_idx][local_beam_idx], copy=True)
                            self.num_permutations += 1
                            if self.debug:
                                print(f'permutation {self.num_permutations}: ({batch_idx},{local_beam_idx}) into {batch_idx}{num_beam}')


# ---------------------------------------------------------------------------
# ConstrainedLogitsProcessor — thin orchestrator
# ---------------------------------------------------------------------------

class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, states, tokenizer, reinit_states=False,
                 on_triple_generated=None, on_count_generated=None,
                 on_sentinel_generated=None, parallel_workers=0,
                 max_tool_calls=None):
        self.states = states
        self.reinit_states = reinit_states
        self.on_triple_generated = on_triple_generated
        self.on_count_generated = on_count_generated
        self.on_sentinel_generated = on_sentinel_generated
        self.tokenizer = tokenizer
        self.max_tool_calls = max_tool_calls
        self._answer_prefix_ids_cache = None
        self._tool_block_ids_cache = None
        self.pattern_configs = []
        self.parallel_workers = max(0, int(parallel_workers or 0))
        self._executor = (
            ThreadPoolExecutor(max_workers=self.parallel_workers)
            if self.parallel_workers > 1 else None
        )
        self._mask_matrix_buffer = None
        # (state attribute, cap, opener token ids, blocked token id): once
        # getattr(state, attr) >= cap, the blocked token cannot follow an opener
        # (e.g. no "ent" after "<" once <ent> was used max_lists times)
        self.pattern_caps = []
        self._attach_callbacks()

    def _attach_callbacks(self):
        """Install the shared tool callbacks on every per-beam state."""
        for batch in self.states.states:
            for state in batch:
                state.on_triple_generated = self.on_triple_generated
                state.on_count_generated = self.on_count_generated
                state.on_sentinel_generated = self.on_sentinel_generated
                state.max_tool_calls = self.max_tool_calls

    def _encode(self, text):
        tokenizer = getattr(self.tokenizer, 'tokenizer', self.tokenizer)
        return tokenizer.encode(text, add_special_tokens=False)

    def _answer_prefix_ids(self):
        if self._answer_prefix_ids_cache is None:
            self._answer_prefix_ids_cache = self._encode('\n<answer>\n')
        return self._answer_prefix_ids_cache

    def _tool_block_ids(self):
        """First tokens that can start a new fact/count call."""
        if self._tool_block_ids_cache is None:
            ids = set()
            for marker in ('<', ' <', '<count', ' <count'):
                encoded = self._encode(marker)
                if encoded:
                    ids.add(encoded[0])
            ids |= set(getattr(self, 'extra_tool_block_ids', ()))
            self._tool_block_ids_cache = sorted(ids)
        return self._tool_block_ids_cache

    def _retrieval_budget_action(self, state):
        """Advance the forced-answer state machine for one unconstrained row.

        Returns ``('force', token)`` to force a specific token, ``('block', None)``
        to forbid new tool calls, or ``None`` when no action is required.
        """
        if state.answer_prefix_remaining:
            token = state.answer_prefix_remaining.pop(0)
            if not state.answer_prefix_remaining:
                state.answer_started = True
            return ('force', token)
        if state.answer_started:
            return ('block', None)
        if state.max_tool_calls is not None and state.tool_calls >= state.max_tool_calls:
            state.answer_prefix_remaining = list(self._answer_prefix_ids())
            if state.answer_prefix_remaining:
                token = state.answer_prefix_remaining.pop(0)
                if not state.answer_prefix_remaining:
                    state.answer_started = True
                return ('force', token)
            state.answer_started = True
            return ('block', None)
        return None

    def clear_patterns(self):
        self.pattern_configs = []
        for batch in self.states.states:
            for state in batch:
                state.patterns = []

    def add_pattern(self, pattern, generation_class, trigger_ids=None, bridge=False, **config):
        cfg = PatternConfig(pattern=pattern, generation_class=generation_class, config=config,
                            trigger_ids=frozenset(trigger_ids) if trigger_ids is not None else None,
                            bridge=bridge)
        if trigger_ids is not None:
            self.extra_tool_block_ids = set(getattr(self, 'extra_tool_block_ids', ())) | set(trigger_ids)
            self._tool_block_ids_cache = None
        self.pattern_configs.append(cfg)
        for batch in self.states.states:
            for state in batch:
                state.patterns.append(cfg)

    def reset_states(self, num_beams=None, num_batches=None):
        """Reset request state while retaining registered pattern configs."""
        num_beams = self.states.num_beams if num_beams is None else num_beams
        num_batches = self.states.num_batches if num_batches is None else num_batches
        if (num_beams != self.states.num_beams or
                num_batches != self.states.num_batches or
                len(self.states.states) == 0):
            self.states.__init__(
                'auto', num_beams=num_beams, num_batches=num_batches,
                debug_tokenizer=self.tokenizer,
            )
            for cfg in self.pattern_configs:
                for batch in self.states.states:
                    for state in batch:
                        state.patterns.append(cfg)
            self._attach_callbacks()
        else:
            self.states.reset(clear_patterns=False)

    def _reinit_states(self, num_beams, num_batches):
        self.states.__init__('auto',
                num_beams=num_beams,
                num_batches=num_batches,
                debug_tokenizer=self.tokenizer
        )
        self._attach_callbacks()

    def _reinit_states_to_input_ids(self, input_ids):
        for i in range(input_ids.shape[0]):
            batch_idx = self.states.get_batch_idx(i)
            beam_i = self.states.get_beam_idx(i)
            self.states[batch_idx, beam_i].input_ids = input_ids[i].tolist()[:-1]

    def cap_pattern(self, attr, cap, opener_texts, blocked_text):
        """Forbid a tool marker once ``state.<attr>`` reaches ``cap``."""
        openers = {i for t in opener_texts for i in self._encode(t)[-1:]}
        blocked = self._encode(blocked_text)
        if len(blocked) == 1:
            self.pattern_caps.append((attr, cap, openers, blocked[0]))

    def block_in_free_text(self, ids):
        """Tokens never allowed outside a constrained span (e.g. tokens that merge a
        backtick with other characters: they would open a span the trie never sees)."""
        self.free_block_ids = sorted(set(getattr(self, 'free_block_ids', ())) | set(ids))

    def _capped_tokens(self, state):
        free_block = getattr(self, 'free_block_ids', None) or []
        if not self.pattern_caps or not state.input_ids:
            return list(free_block)
        last = state.input_ids[-1]
        return list(free_block) + [b for attr, cap, openers, b in self.pattern_caps
                                   if last in openers and getattr(state, attr, 0) >= cap]

    def apply_row(self, state, sequence, row):
        """Apply the constraint or budget mask for one state to one score row, in place.

        Same logic as one row of ``__call__``, for callers that manage their own
        per-beam states (see ``refactx.beam``). ``sequence`` is the full token list
        including the last token already fed to ``state.update``.
        """
        if state.is_constrained():
            mask = torch.full((1, row.shape[-1]), -math.inf, dtype=row.dtype, device=row.device)
            start = len(sequence) - state.get_cursor()
            state.active_generation.constrain(sequence[start:], mask, 0)
            row.add_(mask[0])
            return
        for blocked in self._capped_tokens(state):
            row[blocked] = -math.inf
        action = self._retrieval_budget_action(state)
        if action is None:
            return
        kind, token = action
        if kind == 'force':
            row.fill_(-math.inf)
            if 0 <= token < row.shape[-1]:
                row[token] = 0.0
        else:
            for blocked in self._tool_block_ids():
                if 0 <= blocked < row.shape[-1]:
                    row[blocked] = -math.inf

    def _mask_row(self, scores):
        """Return a reusable ``(1, vocab)`` scratch buffer on ``scores.device``."""
        shape = (1, scores.shape[-1])
        buffer = getattr(self, '_mask_buffer', None)
        if (
            buffer is None
            or buffer.shape != shape
            or buffer.dtype != scores.dtype
            or buffer.device != scores.device
        ):
            buffer = torch.empty(shape, dtype=scores.dtype, device=scores.device)
            self._mask_buffer = buffer
        return buffer

    def _mask_matrix(self, scores, rows):
        """Return a reusable ``(rows, vocab)`` buffer for parallel masking."""
        shape = (rows, scores.shape[-1])
        buffer = self._mask_matrix_buffer
        if (
            buffer is None
            or buffer.shape[1] != shape[1]
            or buffer.shape[0] < shape[0]
            or buffer.dtype != scores.dtype
            or buffer.device != scores.device
        ):
            buffer = torch.empty(shape, dtype=scores.dtype, device=scores.device)
            self._mask_matrix_buffer = buffer
        return buffer

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        if input_ids.shape[0] != len(self.states):
            message = f'number of states ({len(self.states)}) should match `num_batches * num_beams` ({input_ids.shape[0]})'
            if self.reinit_states:
                num_beams = 1
                num_batches = input_ids.shape[0]
                self._reinit_states(num_beams, num_batches)
                print(f'Warning: {message}')
            else:
                raise ValueError(f'Error: {message}')
            self._reinit_states(num_beams=1, num_batches=input_ids.shape[0])

        self.states.beam_permutation()

        sequence_length = input_ids.shape[1]
        constrained_rows = []
        budget_rows = []
        for i in range(input_ids.shape[0]):
            batch_idx = self.states.get_batch_idx(i)
            beam_i = self.states.get_beam_idx(i)
            state = self.states[batch_idx, beam_i]

            if state.first_call():
                state.input_ids = input_ids[i].tolist()
            else:
                # Fast path: a normal decode step appends exactly one token, so
                # only the tail needs checking.  Materialize the full sequence
                # only for constrained rows or when the prefix unexpectedly
                # changed (e.g. beam reordering).
                last_token = int(input_ids[i, -1])
                expected_length = len(state.input_ids) + 1
                consistent = sequence_length == expected_length
                if consistent and expected_length >= 2 and state.input_ids:
                    consistent = int(input_ids[i, expected_length - 2]) == state.input_ids[-1]
                if not consistent:
                    sequence = input_ids[i].tolist()
                    if sequence[:-1] != state.input_ids:
                        if self.reinit_states:
                            print(f'Warning: sequence changed unexpectedly for batch {batch_idx} beam {beam_i}, reinitializing all states.')
                            self.states.reset()
                            self._reinit_states_to_input_ids(input_ids)
                            self.states[batch_idx, beam_i].update(last_token)
                            state = self.states[batch_idx, beam_i]
                        else:
                            raise ValueError(f'Error: sequence changed unexpectedly for batch {batch_idx} beam {beam_i}')
                    else:
                        state.update(last_token)
                else:
                    state.update(last_token)

            if state.is_constrained():
                constrained_rows.append((i, state))
            else:
                for blocked in self._capped_tokens(state):
                    scores[i, blocked] = -math.inf
                action = self._retrieval_budget_action(state)
                if action is not None:
                    budget_rows.append((i, action))

        if not constrained_rows and not budget_rows:
            return scores

        use_parallel = (
            self._executor is not None and len(constrained_rows) > 1
        )
        if use_parallel:
            mask = self._mask_matrix(scores, len(constrained_rows))

            def _constrain_one(position):
                i, state = constrained_rows[position]
                row = mask[position]
                row.fill_(-math.inf)
                sequence = input_ids[i].tolist()
                start = len(sequence) - state.get_cursor()
                state.active_generation.constrain(sequence[start:], row.unsqueeze(0), 0)

            list(self._executor.map(_constrain_one, range(len(constrained_rows))))
            for position, (i, _state) in enumerate(constrained_rows):
                scores[i].add_(mask[position])
        else:
            mask = self._mask_row(scores)
            for i, state in constrained_rows:
                mask.fill_(-math.inf)
                sequence = input_ids[i].tolist()
                constrain_generation_sequence_start_idx = len(sequence) - state.get_cursor()
                constrain_generation_sequence = sequence[constrain_generation_sequence_start_idx:]
                state.active_generation.constrain(
                    constrain_generation_sequence, mask, 0)
                # Adding -inf on disallowed positions and 0 on allowed positions
                # keeps the model's relative scores for allowed tokens.
                scores[i].add_(mask[0])

        for i, action in budget_rows:
            kind, token = action
            if kind == 'force':
                scores[i].fill_(-math.inf)
                if 0 <= token < scores.shape[-1]:
                    scores[i, token] = 0.0
            else:
                for blocked in self._tool_block_ids():
                    if 0 <= blocked < scores.shape[-1]:
                        scores[i, blocked] = -math.inf

        return scores



# ---------------------------------------------------------------------------
# State/pattern factory (shared by HF, vLLM and benchmark paths)
# ---------------------------------------------------------------------------

def make_pattern_configs(index, sentinel=True, fact_pattern='<fact>',
                         count_pattern='<count>', eot=' </fact>\n', **kwargs):
    """Build the fact/count pattern configs used by every decode backend."""
    fact_config = dict(kwargs)
    fact_config['eot'] = eot
    fact_config['index'] = index
    fact_config['sentinel'] = sentinel
    return [
        PatternConfig(fact_pattern, FactGeneration, fact_config),
        PatternConfig(count_pattern, CountBranchesGeneration,
                      {'kb_index': index, 'fact_format': kwargs.get('fact_format', 'angle')}),
    ]


def build_pattern_state(tokenizer, index, sentinel=True,
                        fact_pattern='<fact>', count_pattern='<count>',
                        eot=' </fact>\n', **kwargs):
    """Create a ``PatternConstrainedState`` with the standard patterns."""
    state = PatternConstrainedState(
        tokenizer=tokenizer,
        cache_index=DictIndex(),
        subtree_cache=DictIndex(),
    )
    state.patterns.extend(make_pattern_configs(
        index, sentinel=sentinel, fact_pattern=fact_pattern,
        count_pattern=count_pattern, eot=eot, **kwargs))
    return state


def activate_constrained_fact(state, index, start_idx=0,
                              sentinel=True, eot=' </fact>\n', **kwargs):
    """Force a state into fact-constrained mode immediately.

    Useful for throughput benchmarks and engines that start constrained after
    their own trigger handling.  The caller is responsible for keeping the
    state's ``token_ids`` / ``cursor`` in sync with the constrained segment.
    """
    config = make_pattern_configs(
        index, sentinel=sentinel, eot=eot, **kwargs)[0]
    state.active_generation = config.generation_class(
        state=state, tokenizer=state.tokenizer, start_idx=start_idx,
        **config.config)
    state.state = state.CONSTRAINED_GENERATION
    state.token_ids = []
    state.cursor = 0
    return state.active_generation

# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_constrained_logits_processor(tokenizer, index, num_beams=1, num_batches=1,
                                     return_list=True, sentinel=True,
                                     fact_pattern='<fact>', count_pattern='<count>',
                                     eot=' </fact>\n', reinit_states=False,
                                     on_triple_generated=None,
                                     on_count_generated=None,
                                     on_sentinel_generated=None,
                                     parallel_workers=0, max_tool_calls=None,
                                     **kwargs):
    """Build the constrained processor.

    Sentinel (exhausted-retrieval ``<no further records>``) is enabled by
    default, so exhausted subject-relation branches report completion instead of
    being silently pruned. Pass ``sentinel=False`` to restore the old behaviour.
    """
    CONSTRAINED_STATES.__init__('auto',
                num_beams=num_beams,
                num_batches=num_batches,
                debug_tokenizer=tokenizer
        )

    # Parallel row processing is only safe for read-only in-memory tries.
    effective_workers = (
        parallel_workers if getattr(index, 'is_thread_safe', False) else 0
    )
    constrained_processor = ConstrainedLogitsProcessor(
        states=CONSTRAINED_STATES,
        tokenizer=tokenizer,
        reinit_states=reinit_states,
        on_triple_generated=on_triple_generated,
        on_count_generated=on_count_generated,
        on_sentinel_generated=on_sentinel_generated,
        parallel_workers=effective_workers,
        max_tool_calls=max_tool_calls,
    )

    fact_config = dict(kwargs)
    fact_config['eot'] = eot
    constrained_processor.add_pattern(
        fact_pattern, FactGeneration,
        index=index, sentinel=sentinel, **fact_config)

    constrained_processor.add_pattern(
        count_pattern, CountBranchesGeneration,
        kb_index=index, fact_format=kwargs.get('fact_format', 'angle'))

    if return_list:
        logits_processor_list = LogitsProcessorList([
            constrained_processor
        ])
        return logits_processor_list
    else:
        return constrained_processor


CONSTRAINED_STATES = ConstrainedStateList([])
