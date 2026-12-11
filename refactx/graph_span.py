"""Graph-backed one-line spans: the decoder renders the syntax, the KB is a graph.

Same surface syntax as :mod:`refactx.tick` (``fact_format: tick``)::

    `Titanic (Q44578)`                                      a reference
    `Titanic | Titanic (Q1197729) | Titanic (no further records)`   homonyms
    `Titanic (Q44578) -- director --> James Cameron (Q42574)`        a fact
    `James Cameron (Q42574) -- director <-- Titanic (Q44578)`        inverse
    `S -- r1 --> O1 ; r2 --> O2 , O3`                       RDF abbreviations
    `Dublin -- population --> 553165 @ point in time --> 2016-04-24` a qualifier
    `Donald Trump (Q22686) -- residence --> # 4`            a count
    `S -- r1 --> O -- r2 --> O2`                            long chain (``long_chain=True``)

but only entity names are indexed (a token trie walked byte by byte, see
:mod:`refactx.bytewalk`, so the same name index serves every tokenizer);
relations, objects and qualifiers are read from the graph
(:mod:`refactx.kg_backend`) when the span reaches them, and the separators are
written by the decoder.  Changing the surface syntax therefore never requires
re-indexing the KB.

Constraining works on bytes: a span is a sequence of components (subject,
relation, object, ...) separated by fixed strings; the decoder keeps the set of
parser configurations reached by the bytes generated so far, and the allowed
model tokens are those whose bytes can be walked from one of them (a joint walk
with a byte trie of the vocabulary).  Any segmentation of a valid span is
allowed, not only the canonical one, and tokens may cross the span boundaries
("bridge tokens"): a token can close the span and go on with free text
(``)`` + backtick + comma), and a token can open a span and already contain its
first bytes (backtick + ``(``).  This follows the minimally invasive
constraining of Beurer-Kellner et al. 2024: forcing the model onto a
tokenization it would not choose at a boundary costs accuracy.
TODO cite: Beurer-Kellner, Fischer, Vechev. "Guiding LLMs The Right Way: Fast,
Non-Invasive Constrained Generation" (DOMINO), ICML 2024, arXiv:2403.06988.

One limitation (by design, to keep graph lookups on the generated path only):
a token may cross from a component into a fixed separator or out of the span,
but not from a separator into the next component, whose candidates are only
fetched once the separator has been generated.  With the Qwen and Llama
vocabularies separators are single tokens (`` --``, `` -->``, `` ;``, ...),
so this removes no natural segmentation.
"""
from __future__ import annotations

import math
from collections import namedtuple

from refactx.bytewalk import _END, _vocab_trie, token_bytes
from refactx.fact_format import TickFormat
from refactx.generate import PatternConstrainedGeneration
from refactx.index import DictIndex
from refactx.kg_backend import FWD, INV, base_name

BT = ord("`")
SENTINEL = " no further records`"
NAME_END = -1  # token id that terminates a name in the name index

Opt = namedtuple("Opt", "data action effects")


# ----------------------------------------------------------------------------- tries
class BytesTrie:
    """A small set of candidate strings (relations, objects, titles of one name)."""

    def __init__(self, items):
        self.root = {}
        for text, payload in items:
            node = self.root
            for byte in text.encode("utf-8"):
                node = node.setdefault(byte, {})
            node.setdefault(_END, []).append(payload)

    def children(self, node):
        return [(b, child) for b, child in node.items() if b != _END]

    def child(self, node, byte):
        nxt = node.get(byte)
        return [nxt] if nxt is not None else []

    def ends(self, node):
        return node.get(_END, ())


class NameTrie:
    """Entity names as a token trie (tokenizer A) read byte by byte.

    A node is ``(A prefix, A token, offset)``; names end with ``NAME_END``.
    """

    def __init__(self, index, a_bytes, decode):
        self.index, self.A, self.decode = index, a_bytes, decode
        self.root = ((), None, 0)
        self._kids = {}

    def kids(self, prefix):
        hit = self._kids.get(prefix)
        if hit is None:
            try:
                hit = list(self.index.next_tokens(list(prefix))[0])
            except Exception:
                hit = []
            if len(self._kids) < 500_000:
                self._kids[prefix] = hit
        return hit

    def _step_into(self, prefix, c):
        return (prefix, c, 1) if len(self.A[c]) > 1 else (prefix + (c,), None, 0)

    def children(self, node):
        prefix, tok, off = node
        if tok is not None:
            b = self.A[tok]
            return [(b[off], (prefix, tok, off + 1) if off + 1 < len(b) else (prefix + (tok,), None, 0))]
        return [(self.A[c][0], self._step_into(prefix, c)) for c in self.kids(prefix)
                if c != NAME_END and self.A[c]]

    def child(self, node, byte):
        return [n for b, n in self.children(node) if b == byte]

    def ends(self, node):
        prefix, tok, _ = node
        if tok is None and NAME_END in self.kids(prefix):
            return (self.decode(prefix),)
        return ()


class SpanResources:
    """Everything shared by the spans of one decoder: graph, name index, vocabulary bytes."""

    def __init__(self, kg, model_tokenizer, name_tokenizer=None, names=None, close="`", lead_space=False):
        self.kg = kg
        # the span closer: a backtick (`...` spans) or a closing tag (<fact>...</fact>);
        # its first byte cannot occur in the free text carried by a bridge token
        self.close = close.encode("utf-8")
        self.stop = self.close[0]
        self.lead_space = lead_space
        self.fmt = TickFormat()
        mt = getattr(model_tokenizer, "tokenizer", model_tokenizer)
        nt = getattr(name_tokenizer, "tokenizer", name_tokenizer) if name_tokenizer is not None else mt
        self.tok = mt
        self.B = token_bytes(mt)
        self.btrie = _vocab_trie(self.B)
        # names: rendered (escaped) -> raw label; bare names shared by several titles
        labels = list(names if names is not None else kg.names())
        self.labels = set(labels)
        self.raw = {}
        bases = {}
        for label in labels:
            self.raw[self.fmt.escape_name(label)] = label
            b = base_name(label)
            if b:
                bases[b] = bases.get(b, 0) + 1
        self.homonym_bases = set(bases)
        for b in self.homonym_bases:
            self.raw.setdefault(self.fmt.escape_name(b), b)
        a_bytes = token_bytes(nt)
        index = DictIndex()
        rendered = sorted(self.raw)
        for i in range(0, len(rendered), 10_000):
            for ids in nt(rendered[i:i + 10_000], add_special_tokens=False)["input_ids"]:
                index.add(ids + [NAME_END], new_leaf=True)
        self.names = NameTrie(index, a_bytes, lambda p: b"".join(a_bytes[t] for t in p).decode("utf-8", "replace"))
        self._free = {}
        self._start_cache = {}

    def with_close(self, close, lead_space=False):
        """The same graph and name index with another closer (e.g. one per tag)."""
        import copy
        other = copy.copy(self)
        other.close, other.stop, other.lead_space = close.encode("utf-8"), close.encode("utf-8")[0], lead_space
        other._free, other._start_cache = {}, {}
        return other

    def esc(self, label):
        return self.fmt.escape_name(label)

    def free_tokens(self, vnode):
        """Tokens that continue below ``vnode`` with free text (no further backtick)."""
        key = id(vnode)
        hit = self._free.get(key)
        if hit is None:
            hit, stack = [], [vnode]
            first = True
            while stack:
                node = stack.pop()
                if not first:
                    hit.extend(node.get(_END, ()))
                first = False
                for b, child in node.items():
                    if b != _END and b != self.stop:
                        stack.append(child)
            self._free[key] = hit
        return hit


# ----------------------------------------------------------------------------- generation
class GraphSpanGeneration(PatternConstrainedGeneration):
    keep_last_token = True

    def __init__(self, state, tokenizer, start_idx, resources, max_items=12, max_lists=4,
                 max_block_facts=6, count=False, lists=True, long_chain=False):
        super().__init__(state, tokenizer, start_idx)
        self.R = resources
        self.max_items, self.max_lists, self.max_block = max_items, max_lists, max_block_facts
        self.count_enabled, self.lists_enabled, self.long_chain = count, lists, long_chain
        self.kgs = self._kg_state()
        self.block_facts = 0
        self.list_items = 0
        self.in_list = False
        self.emit = []
        self.pending_free = False
        self.n_seen = 0
        self.configs = None
        self.kind = None
        # a bridge token that opened the span may already carry its first bytes
        self.initial = b""
        last = state.input_ids[-1] if getattr(state, "input_ids", None) else None
        if (self.R.close == b"`" and last is not None and 0 <= last < len(self.R.B)
                and b"`" in self.R.B[last]):
            self.initial = self.R.B[last].split(b"`", 1)[1]
        elif self.R.close != b"`" and getattr(state, "bridge_tail", ""):
            # a tag whose ">" was merged with the first characters ("<ent" + ">A")
            self.initial = state.bridge_tail.encode("utf-8")
            state.bridge_tail = ""

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__ = dict(self.__dict__)
        clone.emit = list(self.emit)
        clone.configs = list(self.configs) if self.configs is not None else None
        return clone

    def _close_str(self):
        return self.R.close.decode("utf-8")

    def _sentinel(self):
        return SENTINEL[:-1] + self._close_str()

    def _kg_state(self):
        kgs = getattr(self.state, "kg", None)
        if kgs is None:
            kgs = {}
            setattr(self.state, "kg", kgs)
        kgs.setdefault("visited", set())
        kgs.setdefault("qvisited", set())
        kgs.setdefault("listed", set())
        kgs.setdefault("lists", 0)
        kgs.setdefault("refs", [])
        kgs.setdefault("counts", [])
        return kgs

    # ------------------------------------------------------------------ KB views
    def _new_quals(self, s, r, o):
        """{qualifier: [values]} of s -r-> o not read yet."""
        seen = self.kgs["qvisited"]
        out = {}
        for q, vals in self.R.kg.qualifiers(s, r, o).items():
            vals = [v for v in vals if (s, r, o, q, v) not in seen]
            if vals:
                out[q] = vals
        return out

    def _requal(self, s, r, d):
        """Objects already read whose qualifiers are not (as in the trie, where the
        qualifier lines are leaves of their own): reachable again, only to go on with "@"."""
        if d != FWD:
            return []
        visited = self.kgs["visited"]
        return [o for o in self.R.kg.objects(s, r, d)
                if (s, r, o) in visited and self._new_quals(s, r, o)]

    def _unvisited(self, s, r, d):
        visited = self.kgs["visited"]
        objs = self.R.kg.objects(s, r, d)
        if d == FWD:
            return [o for o in objs if (s, r, o) not in visited]
        return [o for o in objs if (o, r, s) not in visited]

    def _cand(self, trie, phase, ctx):
        return ("cand", trie, trie.root, phase, ctx)

    def _enter(self, opt):
        """Configurations after an option is complete (effects applied)."""
        for eff in opt.effects:
            self._effect(eff)
        act = opt.action
        kind = act[0]
        if kind == "close":
            return [("free",)]
        if kind == "force":
            return [("force", act[1])]
        if kind == "start":
            return [self._cand(self.R.names, "SUBJ", None)]
        if kind == "rel":
            s = act[1]
            # as in the trie, relations whose facts were all read are not offered
            # (few-shot models re-wrote the relation just read and got "no further records")
            touched = {(v[1], FWD) if v[0] == s else (v[1], INV) for v in self.kgs["visited"]
                       if s in (v[0], v[2])}
            rels = [(r, d) for r, d in self.R.kg.relations(s)
                    if (r, d) not in touched or self._unvisited(s, r, d) or self._requal(s, r, d)]
            if not rels:
                self._effect(("sentinel",))
                return [("force", self._sentinel())]
            trie = BytesTrie([(f" {self.R.esc(r)} {d}", (r, d)) for r, d in rels])
            return [self._cand(trie, "REL", s)]
        if kind == "obj":
            s, r, d = act[1:4]
            enumerating = len(act) > 4  # after ",": objects not read yet only
            objs = self._unvisited(s, r, d) + ([] if enumerating else self._requal(s, r, d))
            if not objs:
                self._effect(("sentinel",))
                return [("force", self._sentinel())]
            return [self._cand(BytesTrie([(f" {self.R.esc(o)}", o) for o in objs]), "OBJ", (s, r, d))]
        if kind == "count":
            _, s, r, d = act
            n = len(self.R.kg.objects(s, r, d))
            self._effect(("count", s, r, d, n))
            return [("force", f" {n}" + self._close_str())]
        if kind == "qual":
            _, s, r, o = act
            quals = self._new_quals(s, r, o)
            return [self._cand(BytesTrie([(f" {self.R.esc(q)} -->", q) for q in quals]), "QUAL", (s, r, o))]
        if kind == "qval":
            _, s, r, o, q = act
            vals = self._new_quals(s, r, o).get(q, [])
            return [self._cand(BytesTrie([(f" {self.R.esc(v)}", v) for v in vals]), "QVAL", (s, r, o, q))]
        if kind == "list":
            base = act[1]
            if not self.in_list:
                self.in_list = True
                self.kgs["lists"] += 1
            titles = [t for t in self.R.kg.homonyms(base) if t not in self.kgs["listed"]]
            if not titles:
                self._effect(("sentinel",))
                return [("force", f" {self.R.esc(base)} (no further records)" + self._close_str())]
            return [self._cand(BytesTrie([(f" {self.R.esc(t)}", t) for t in titles]), "LIST", base)]
        raise ValueError(act)

    def _options(self, phase, ctx, payload):
        R = self.R
        block_ok = self.block_facts + 1 < self.max_block
        if phase == "SUBJ":
            raw = R.raw.get(payload, payload)
            opts = []
            if raw in R.labels:
                opts.append(Opt(R.close, ("close",), (("ref", raw),)))
                opts.append(Opt(b" --", ("rel", raw), ()))
            base = base_name(raw) or raw
            if (self.lists_enabled and base in R.homonym_bases
                    and self.kgs["lists"] < self.max_lists):
                eff = (("listed", raw),) if base_name(raw) else ()
                opts.append(Opt(b" |", ("list", base), eff))
            return opts
        if phase == "REL":
            s = ctx
            r, d = payload
            if not self._unvisited(s, r, d) and not self._requal(s, r, d):
                return [Opt(b"", ("force", self._sentinel()), (("sentinel",),))]
            opts = [Opt(b"", ("obj", s, r, d), ())]
            if self.count_enabled and not any(c[:3] == (s, r, d) for c in self.kgs["counts"]):
                # once per subject-relation: repeated counts looped in few-shot runs
                opts.append(Opt(b" #", ("count", s, r, d), ()))
            return opts
        if phase == "OBJ":
            s, r, d = ctx
            o = payload
            if d == FWD and (s, r, o) in self.kgs["visited"]:
                # read already: only its qualifiers not read yet
                return [Opt(b" @", ("qual", s, r, o), ())] if self._new_quals(s, r, o) else []
            eff = (("fact", s, r, d, o),)
            opts = [Opt(R.close, ("close",), eff)]
            if block_ok:
                opts.append(Opt(b" ;", ("rel", s), eff))
                opts.append(Opt(b" ,", ("obj", s, r, d, "enum"), eff))
                if d == FWD and self._new_quals(s, r, o):
                    opts.append(Opt(b" @", ("qual", s, r, o), eff))
                if self.long_chain and o in R.labels:
                    opts.append(Opt(b" --", ("rel", o), eff))
            return opts
        if phase == "QUAL":
            s, r, o = ctx
            return [Opt(b"", ("qval", s, r, o, payload), ())]
        if phase == "QVAL":
            s, r, o, q = ctx
            eff = (("qfact", s, r, o, q, payload),)
            opts = [Opt(R.close, ("close",), eff)]
            if block_ok:
                opts.append(Opt(b" ;", ("rel", s), eff))
            return opts
        if phase == "LIST":
            eff = (("listed", payload),)
            opts = [Opt(R.close, ("close",), eff)]
            if self.list_items + 1 < self.max_items:
                opts.append(Opt(b" |", ("list", ctx), eff))
            return opts
        raise ValueError(phase)

    def _effect(self, eff):
        kind = eff[0]
        st = self.state
        if kind == "fact":
            _, s, r, d, o = eff
            self.kgs["visited"].add((s, r, o) if d == FWD else (o, r, s))
            self.block_facts += 1
            self._record(f"{self.R.esc(s)} -- {self.R.esc(r)} {d} {self.R.esc(o)}`")
        elif kind == "qfact":
            _, s, r, o, q, v = eff
            self.kgs["qvisited"].add((s, r, o, q, v))
            self.block_facts += 1
            e = self.R.esc
            self._record(f"{e(s)} -- {e(r)} --> {e(o)} @ {e(q)} --> {e(v)}`")
        elif kind == "listed":
            self.kgs["listed"].add(eff[1])
            self.list_items += 1
        elif kind == "ref":
            self.kgs["refs"].append(eff[1])
        elif kind == "sentinel":
            st.tool_calls = getattr(st, "tool_calls", 0) + 1
        elif kind == "count":
            _, s, r, d, n = eff
            st.tool_calls = getattr(st, "tool_calls", 0) + 1
            self.kgs["counts"].append((s, r, d, n))
            cb = getattr(st, "on_count_generated", None)
            if cb is not None:
                cb(f"{s} -- {r} {d}", n)

    def _record(self, text):
        st = self.state
        ids = self.R.tok.encode(text, add_special_tokens=False)
        st.tool_calls = getattr(st, "tool_calls", 0) + 1
        for attr, value in (("generated_triples", ids), ("generated_triples_str", text)):
            seq = getattr(st, attr, None)
            if seq is not None:
                seq.append(value)
        cb = getattr(st, "on_triple_generated", None)
        if cb is not None:
            cb(list(ids))

    # ------------------------------------------------------------------ parsing the generated bytes
    def _step(self, cfg, byte):
        kind = cfg[0]
        if kind == "free":
            return [] if byte == self.R.stop else [cfg]
        if kind == "force":
            return []
        if kind == "fixed":
            _, data, off, opt = cfg
            if data[off] != byte:
                return []
            if off + 1 < len(data):
                return [("fixed", data, off + 1, opt)]
            return self._enter(opt)
        _, trie, node, phase, ctx = cfg
        out = [("cand", trie, child, phase, ctx) for child in trie.child(node, byte)]
        for payload in trie.ends(node):
            for opt in self._options(phase, ctx, payload):
                if not opt.data:
                    if opt.action[0] == "force":
                        continue
                    for nxt in self._enter(opt):
                        out.extend(self._step(nxt, byte))
                elif opt.data[0] == byte:
                    out.extend(self._step(("fixed", opt.data, 0, opt), byte))
        return out

    def _advance(self, configs, data):
        for byte in data:
            new, seen = [], set()
            for cfg in configs:
                for nxt in self._step(cfg, byte):
                    key = tuple(x if isinstance(x, (str, bytes, int, tuple, type(None))) else id(x)
                                for x in nxt)
                    if key not in seen:
                        seen.add(key)
                        new.append(nxt)
            configs = new
            if not configs:
                break
        return configs

    # ------------------------------------------------------------------ allowed tokens
    def _dfs(self, cfg, vnode, out):
        kind = cfg[0]
        if kind == "free":
            out.update(self.R.free_tokens(vnode))
            return
        if kind == "force":
            return
        if kind == "fixed":
            _, data, off, opt = cfg
            node = vnode
            for i in range(off, len(data)):
                node = node.get(data[i])
                if node is None:
                    return
                out.update(node.get(_END, ()))
            if opt.action[0] == "close":
                out.update(self.R.free_tokens(node))
            elif opt.action[0] == "start":  # " Titanic" can be one token after "<fact>"
                for nxt in self._enter(opt):
                    self._dfs(nxt, node, out)
            return
        _, trie, node, phase, ctx = cfg
        for payload in trie.ends(node):
            for opt in self._options(phase, ctx, payload):
                if opt.data:
                    self._dfs(("fixed", opt.data, 0, opt), vnode, out)
                elif opt.action[0] != "force" and vnode is self.R.btrie:
                    # the next component starts with the next token: fetch its candidates
                    for nxt in self._enter(opt):
                        self._dfs(nxt, vnode, out)
        for byte, child in trie.children(node):
            v = vnode.get(byte)
            if v is None:
                continue
            ends = v.get(_END)
            if ends:
                out.update(ends)
            self._dfs(("cand", trie, child, phase, ctx), v, out)

    def _forced(self, configs):
        for cfg in configs:
            if cfg[0] == "force":
                return cfg[1]
        for cfg in configs:
            if cfg[0] != "cand":
                continue
            _, trie, node, phase, ctx = cfg
            if trie.children(node):
                continue
            for payload in trie.ends(node):
                opts = self._options(phase, ctx, payload)
                if len(opts) == 1 and opts[0].action[0] == "force":
                    for eff in opts[0].effects:
                        self._effect(eff)
                    return opts[0].action[1]
        return None

    def _force(self, text, mask, mask_idx):
        self.emit = self.R.tok.encode(text, add_special_tokens=False)
        self._emit_one(mask, mask_idx)

    def _emit_one(self, mask, mask_idx):
        mask[mask_idx, :] = -math.inf
        mask[mask_idx, self.emit.pop(0)] = 0
        if not self.emit:
            self.pending_free = True

    def constrain(self, sequence, mask, mask_idx):
        seq = list(sequence)
        if self.pending_free:
            self.done = True
            mask[mask_idx, :] = 0
            return
        if self.emit:
            return self._emit_one(mask, mask_idx)
        if self.configs is None:
            start = [self._cand(self.R.names, "SUBJ", None)]
            if self.R.lead_space:  # "<fact> Titanic" as well as "<fact>Titanic"
                start.append(("fixed", b" ", 0, Opt(b" ", ("start",), ())))
            self.configs = self._advance(start, self.initial)
        if len(seq) > self.n_seen:
            data = b"".join(self.R.B[t] for t in seq[self.n_seen:])
            self.n_seen = len(seq)
            self.configs = self._advance(self.configs, data)
        if any(c[0] == "free" for c in self.configs):
            # the span was closed (possibly by a bridge token that also carries free text)
            self.done = True
            mask[mask_idx, :] = 0
            return
        forced = self._forced(self.configs)
        if forced is not None:
            return self._force(forced, mask, mask_idx)
        # the first step of a span (any name can start) is the same for every span:
        # computed once (~100 ms on KQA Pro) and cached
        key = None
        if not seq and not self.initial:
            key = ("start", self.lists_enabled and self.kgs["lists"] < self.max_lists)
            cached = self.R._start_cache.get(key)
            if cached is not None:
                mask[mask_idx, cached] = 0
                return
        out = set()
        for cfg in self.configs:
            self._dfs(cfg, self.R.btrie, out)
        out = [t for t in out if 0 <= t < mask.shape[-1]]
        if key is not None and out:
            self.R._start_cache[key] = out
        if not out:  # nothing valid can follow: close the span
            return self._force(self._close_str(), mask, mask_idx)
        mask[mask_idx, out] = 0


# ----------------------------------------------------------------------------- triggers
def span_trigger_ids(resources):
    """Tokens that open a span: a backtick alone (after spaces/punctuation), or a
    backtick followed by bytes that are a valid start of a span (bridge tokens)."""
    import re
    probe = GraphSpanGeneration.__new__(GraphSpanGeneration)
    probe.R = resources
    probe.state = type("S", (), {})()
    probe.max_items, probe.max_lists, probe.max_block = 12, 4, 6
    probe.count_enabled, probe.lists_enabled, probe.long_chain = True, True, False
    probe.kgs = {"visited": set(), "qvisited": set(), "listed": set(), "lists": 0, "refs": [], "counts": []}
    probe.block_facts = probe.list_items = 0
    probe.in_list = False
    triggers, blocked = set(), set()
    for i, b in enumerate(resources.B):
        if b"`" not in b:
            continue
        head, _, rest = b.partition(b"`")
        if not re.fullmatch(rb"[\s(\[{:,;]*", head) or b"`" in rest:
            blocked.add(i)
            continue
        if not rest:
            triggers.add(i)
            continue
        root = [probe._cand(resources.names, "SUBJ", None)]
        if probe._advance(root, rest):
            triggers.add(i)
        else:
            blocked.add(i)
    return triggers, blocked
