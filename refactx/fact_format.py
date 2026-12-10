"""Surface formats for KB facts.

Three formats are supported (``dash``: see :class:`DashFormat`); every component that writes, parses or decodes
facts goes through :func:`get_format` so the format is a single config switch.

``angle`` (original)::

    <Richard Nixon> <notable types> <US President> .
    <LeBron James | drafted by | Cleveland Cavaliers> <point in time> <2003-06-26> .

``arrow``::

    Richard Nixon -> notable types -> US President .
    US President <- notable types <- Richard Nixon .          (inverse view)
    (LeBron James -> drafted by -> Cleveland Cavaliers) -> point in time -> 2003-06-26 .

In the arrow format the separators ``" ->"`` and ``" <-"`` are single tokens
for the Qwen tokenizers and words keep their natural tokenization (a fact is
about 9 tokens instead of 14). An inverse reuses the relation name, so no
``is r of`` names are needed. A statement node (qualifiers) is the whole fact
in parentheses: it diverges from the plain subject at the first token, so
``<count>`` and the sentinel on ``S -> r`` are not affected by qualifiers.

Structure is read at parenthesis depth 0, so names such as
``Kim Richards (Musical Recording)`` or ``(500) Days of Summer`` are fine;
names with unbalanced parentheses or with an arrow inside are escaped by
:meth:`ArrowFormat.escape_name` when the KB is verbalized.
"""
from __future__ import annotations

import re

SENTINEL_WORDS = "no further records"


class AngleFormat:
    name = "angle"
    separators = ()
    sentinel_object = f"{SENTINEL_WORDS}>"
    sentinel_prefix = f" <{SENTINEL_WORDS}> ."
    _line = re.compile(r"^<(.*)> <(.*)> <(.*)> \.$")
    _lazy = re.compile(r"<([^<>\n]+)>\s*<([^<>\n]+)>\s*<([^<>\n]+)>\s*\.")

    @staticmethod
    def escape_name(name: str) -> str:
        return name.replace("<", "‹").replace(">", "›").replace("\n", " ").strip()

    def render(self, s, r, o):
        return f"<{s}> <{r}> <{o}> ."

    def render_inverse(self, s, r, o, inverse_name):
        return f"<{o}> <{inverse_name}> <{s}> ."

    def statement(self, s, r, o):
        return f"{s} | {r} | {o}"

    @staticmethod
    def is_statement(node: str) -> bool:
        return " | " in node

    def parse(self, line):
        """``(s, r, o, inverse)`` for one fact line, or ``None``."""
        m = self._line.match(line.strip())
        return (*m.groups(), False) if m else None

    def find_facts(self, text):
        """``(s, r, o)`` for every fact in free text (e.g. a model trace)."""
        return [m.groups() for m in self._lazy.finditer(text)]

    @staticmethod
    def structure(text):
        """``(completed components, inside a component)``.

        Components are ``<...>`` groups: 2 completed means subject and
        relation are done and the object comes next.
        """
        groups, inside = 0, False
        for char in text:
            if char == "<":
                inside = True
            elif char == ">" and inside:
                groups += 1
                inside = False
        return groups, inside

    def in_object(self, text):
        return text.count("> <") >= 2


class ArrowFormat:
    name = "arrow"
    FORWARD, BACKWARD = " ->", " <-"
    separators = (FORWARD, BACKWARD)
    sentinel_object = f" {SENTINEL_WORDS} ."
    sentinel_prefix = f" {SENTINEL_WORDS} ."

    @staticmethod
    def escape_name(name: str) -> str:
        name = name.replace("\n", " ").strip()
        name = name.replace("->", "→").replace("<-", "←")
        depth, balanced = 0, True
        for char in name:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if not balanced or depth != 0:
            name = name.replace("(", "[").replace(")", "]")
        return name

    def render(self, s, r, o):
        return f"{s} -> {r} -> {o} ."

    def render_inverse(self, s, r, o, inverse_name=None):
        return f"{o} <- {r} <- {s} ."

    def statement(self, s, r, o):
        return f"({s} -> {r} -> {o})"

    @staticmethod
    def is_statement(node: str) -> bool:
        return node.startswith("(") and node.endswith(")") and len(_split_top(node[1:-1])[0]) == 3

    def parse(self, line):
        line = line.strip()
        if not line.endswith(" ."):
            return None
        parts, seps = _split_top(line[:-2])
        if len(parts) != 3 or seps[0] != seps[1]:
            return None
        if seps[0] == "->":
            return parts[0], parts[1], parts[2], False
        return parts[2], parts[1], parts[0], True

    def find_facts(self, text):
        out = []
        for chunk in re.findall(r"<fact>(.*?)</fact>", text, flags=re.S):
            parsed = self.parse(chunk)
            if parsed:
                out.append(parsed[:3])
        return out

    @staticmethod
    def structure(text):
        """Completed components = separators seen at parenthesis depth 0."""
        depth, count = 0, 0
        for i, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and char == " " and text[i:i + 3] in (" ->", " <-"):
                count += 1
        return count, False

    def in_object(self, text):
        return self.structure(text)[0] >= 2


class DashFormat(ArrowFormat):
    """``S - r -> O .`` and, for the inverse view, ``O - r <- S .``

    The subject-relation link is undirected; the direction is chosen after
    the relation.  So ``S - r`` is one trie prefix whether the model then
    reads the relation forwards (``->``) or backwards (``<-``): the model
    names the entity and the relation first and only then commits to a
    direction, and no ``is r of`` inverse names are needed.
    ``" -"``, ``" ->"`` and ``" <-"`` are single Qwen3 tokens.
    """
    name = "dash"
    LINK = " -"
    separators = (" ->", " <-")

    @staticmethod
    def escape_name(name: str) -> str:
        name = ArrowFormat.escape_name(name)
        name = name.replace(" - ", " – ")
        return name[:-2] + " –" if name.endswith(" -") else name

    def render(self, s, r, o):
        return f"{s} - {r} -> {o} ."

    def render_inverse(self, s, r, o, inverse_name=None):
        return f"{o} - {r} <- {s} ."

    def statement(self, s, r, o):
        return f"({s} - {r} -> {o})"

    @staticmethod
    def is_statement(node: str) -> bool:
        return (node.startswith("(") and node.endswith(")")
                and _split_dash(node[1:-1]) is not None)

    def parse(self, line):
        line = line.strip()
        if not line.endswith(" ."):
            return None
        parsed = _split_dash(line[:-2])
        if parsed is None:
            return None
        s, r, sep, o = parsed
        return (s, r, o, False) if sep == "->" else (o, r, s, True)

    @staticmethod
    def structure(text):
        """Completed components: the `` -`` link, then the direction arrow (depth 0)."""
        depth, count = 0, 0
        for i, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and char == " ":
                nxt = text[i + 1:i + 3]
                if count == 0 and nxt[:1] == "-" and (len(nxt) == 1 or nxt[1] == " "):
                    count = 1
                elif count == 1 and nxt in ("->", "<-"):
                    count = 2
        return count, False


def _split_dash(text):
    """``(S, r, '->' | '<-', O)`` for ``S - r -> O`` / ``S - r <- O`` at depth 0, else None."""
    depth, link = 0, None
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif depth == 0:
            if link is None and text[i:i + 3] == " - ":
                link = i
            elif link is not None and text[i:i + 4] in (" -> ", " <- "):
                return text[:link], text[link + 3:i], text[i + 1:i + 3], text[i + 4:]
    return None


def _split_top(text):
    """Split at `` -> `` / `` <- `` outside parentheses: (parts, separators)."""
    parts, seps, depth, start, i = [], [], 0, 0, 0
    while i < len(text):
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif depth == 0 and text[i:i + 4] in (" -> ", " <- "):
            parts.append(text[start:i])
            seps.append(text[i + 1:i + 3])
            i += 4
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts, seps


class TickFormat:
    """A fact is a one-line code span: ``S -- r --> O`` and, for the inverse
    view, ``O -- r <-- S``; a qualifier extends the fact it qualifies::

        `Titanic (Q44578) -- director --> James Cameron (Q42574)`
        `James Cameron (Q42574) -- director <-- Titanic (Q44578)`
        `Dublin -- population --> 553165 @ point in time --> 2016-04-24`

    The opening backtick is written by the model (it starts the span); the
    closing one ends every trie entry, so facts are stored without a leading
    space and end with ``"`"`` instead of `` .``.  As in the dash format the
    direction is chosen after the relation (`` -->`` / `` <--``).  A statement
    node (the subject of a qualifier) is the fact itself, ``S -- r --> O``.
    ``" --"``, ``" -->"``, ``" <--"``, ``" @"`` and ``"`"`` are single Qwen3 tokens.
    """
    name = "tick"
    LINK = " --"
    FORWARD, BACKWARD = " -->", " <--"
    separators = (FORWARD, BACKWARD)
    QUAL = " @"
    END = "`"
    trie_prefix = ""
    sentinel_object = f" {SENTINEL_WORDS}`"
    sentinel_prefix = f" {SENTINEL_WORDS}`"

    @staticmethod
    def escape_name(name: str) -> str:
        name = ArrowFormat.escape_name(name)
        name = name.replace("`", "'").replace(" | ", " / ").replace("|", "/")
        name = name.replace(" -- ", " – ").replace("-->", "→").replace("<--", "←")
        name = name.replace(" @ ", " at ")
        return name[:-3] + " –" if name.endswith(" --") else name

    def render(self, s, r, o):
        if self.is_statement(s):
            return f"{s} @ {r} --> {o}`"
        return f"{s} -- {r} --> {o}`"

    def render_inverse(self, s, r, o, inverse_name=None):
        return f"{o} -- {r} <-- {s}`"

    def statement(self, s, r, o):
        return f"{s} -- {r} --> {o}"

    @staticmethod
    def is_statement(node: str) -> bool:
        return _split_tick(node) is not None

    def statement_parts(self, node):
        parsed = _split_tick(node)
        if parsed is None:
            return None
        s, r, sep, o = parsed
        return (s, r, o) if sep == "-->" else (o, r, s)

    def parse(self, line):
        line = line.strip()
        if line.startswith("`"):
            line = line[1:]
        if not line.endswith("`"):
            return None
        body = line[:-1]
        at = _find_top(body, " @ ")
        if at is not None:
            main, qual = body[:at], body[at + 3:]
            if _split_tick(main) is None or " --> " not in qual:
                return None
            q, v = qual.split(" --> ", 1)
            return main, q, v, False
        parsed = _split_tick(body)
        if parsed is None:
            return None
        s, r, sep, o = parsed
        return (s, r, o, False) if sep == "-->" else (o, r, s, True)

    def find_facts(self, text):
        out = []
        for chunk in re.findall(r"`([^`\n]+)`", text):
            parsed = self.parse(chunk + "`")
            if parsed:
                out.append(parsed[:3])
        return out

    @staticmethod
    def structure(text):
        """Completed components (depth 0): `` --`` after the subject, then the arrow."""
        depth, count = 0, 0
        for i, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and char == " ":
                nxt = text[i + 1:i + 4]
                if count == 0 and nxt[:2] == "--" and nxt[2:3] in ("", " "):
                    count = 1
                elif count == 1 and nxt in ("-->", "<--"):
                    count = 2
        return count, False

    def in_object(self, text):
        return self.structure(text)[0] >= 2


def _find_top(text, needle):
    depth = 0
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif depth == 0 and text.startswith(needle, i):
            return i
    return None


def _split_tick(text):
    """``(S, r, '-->' | '<--', O)`` for ``S -- r --> O`` / ``S -- r <-- O`` at depth 0, else None."""
    depth, link = 0, None
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif depth == 0:
            if link is None and text.startswith(" -- ", i):
                link = i
            elif link is not None and text[i:i + 5] in (" --> ", " <-- "):
                o = text[i + 5:]
                if " @ " in o:
                    return None
                return text[:link], text[link + 4:i], text[i + 1:i + 4], o
    return None


FORMATS = {"angle": AngleFormat(), "arrow": ArrowFormat(), "dash": DashFormat(), "tick": TickFormat()}


def get_format(fmt="angle"):
    if isinstance(fmt, (AngleFormat, ArrowFormat, TickFormat)):
        return fmt
    try:
        return FORMATS[fmt or "angle"]
    except KeyError:
        raise ValueError(f"unknown fact format {fmt!r}; use one of {sorted(FORMATS)}") from None
