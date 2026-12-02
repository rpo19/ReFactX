"""Surface formats for KB facts.

Two formats are supported; every component that writes, parses or decodes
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


FORMATS = {"angle": AngleFormat(), "arrow": ArrowFormat()}


def get_format(fmt="angle"):
    if isinstance(fmt, (AngleFormat, ArrowFormat)):
        return fmt
    try:
        return FORMATS[fmt or "angle"]
    except KeyError:
        raise ValueError(f"unknown fact format {fmt!r}; use one of {sorted(FORMATS)}") from None
