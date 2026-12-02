"""Verbalize Freebase (FastRDFStore ``fb_en.txt``) with readable names and no meta data.

Two streaming passes over the TSV dump, which is grouped by subject.

Entity names
------------
1. Wikipedia ``en_title`` when the entity has one: ``Richard Nixon``.
2. Otherwise ``label (Notable Type)``: ``Over You (Musical Recording)``.
   With several notable types (591 entities) the rarest, i.e. most specific,
   is used.
3. Otherwise ``label (m/id)``.
4. Nameless entities with a domain type are CVT/mediator nodes (film
   performances, positions held, dated values, ...): ``Film performance (m/id)``.
5. Nameless entities whose types are all meta/infrastructure (documents,
   webpages, content blobs, keys) or that have no type are dropped, together
   with every fact that points to them.

A name shared by several entities gets the id: a duplicated title becomes
``title (Notable Type)`` and then ``title (Notable Type, m/id)``; a duplicated
``label (Notable Type)`` becomes ``label (Notable Type, m/id)``.

Relations
---------
Meta and infrastructure properties are dropped by schema domain (see
``META_PREFIXES``/``META_PROPERTIES``): ``type.*`` (``type``, ``name``, keys),
``freebase.*``, ``authority.*``/``source.*``/``imdb.*`` external ids,
``common.document/webpage/resource/image/licensed_object``, ``kg.*``,
``user.*`` sandboxes, ``topic equivalent webpage``, ``notable for``, ``article``.
``type.object.name`` is kept only for titled entities whose label differs from
the title (``United States -> name -> United States of America``).

Relation names keep the last segment of the property id; when the most
frequent property with that segment has it, the others use the last two (then
three) segments as words (``music.artist.genre`` -> ``artist genre``) and the
full id only as a last resort.

Example::

    python -m utils.verbalize_freebase_v2 \
        --dump /workspace/data/FastRDFStore-data/data/fb_en.txt \
        --en-titles /workspace/data/FastRDFStore-data/data/fb_en_titles.txt \
        --schema-names logs/kbstats/schema_names.tsv \
        --enumeration-properties logs/kbstats/enumeration_properties.txt \
        --format arrow --output /workspace/data/ReFactX_data/freebase_v2_arrow.txt.gz
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import time

from refactx.fact_format import get_format
from utils.load_freebase_labels import load_en_titles

META_PREFIXES = (
    "type.", "freebase.", "dataworld.", "authority.", "source.", "imdb.", "kg.",
    "common.document.", "common.webpage.", "common.resource.", "common.image.",
    "common.licensed_object.", "common.annotation", "common.notable_for.",
    "user.", "base.type_ontology.", "topic_server.", "key.", "soft.", "rdf-schema",
)
META_PROPERTIES = {
    "en", "common.topic.topic_equivalent_webpage", "common.topic.notable_for",
    "common.topic.article", "common.topic.image", "common.topic.webpage",
    "common.topic.topical_webpage",
}
# Identifier properties: the schema marks them with expected type
# ``type.enumeration``. Database ids of single websites/catalogues (tvrage,
# openlibrary, netflix, gnis, ...) are dropped; international standard codes
# are real-world knowledge and kept.
STANDARD_CODES = ("iso", "iata", "icao", "fips", "isbn")
ENUMERATION_PROPERTIES: set[str] = set()


def load_enumeration_properties(path):
    with open(path, encoding="utf-8") as source:
        ENUMERATION_PROPERTIES.update(line.strip() for line in source if line.strip())


# Types that do not make a nameless node meaningful on their own.
META_TYPE_PREFIXES = META_PREFIXES + ("common.topic",)

_MID_FROM = "0123456789bcdfghjklmnpqrstvwxyz_"
_MID_TO = "0123456789abcdefghijklmnopqrstuv"
_MID_TABLE = str.maketrans(_MID_FROM, _MID_TO)


def mid_key(mid: str) -> int | None:
    """Compact int key for ``m.xxx`` (length folded in to keep it unique)."""
    if not mid.startswith("m.") or len(mid) < 3:
        return None
    body = mid[2:]
    try:
        return int(body.translate(_MID_TABLE), 32) * 16 + len(body)
    except ValueError:
        return None


def is_meta_property(pid: str) -> bool:
    if pid in META_PROPERTIES or pid.startswith(META_PREFIXES):
        return True
    last = pid.rsplit(".", 1)[-1]
    if "opac" in last:          # library catalogue record numbers
        return True
    return pid in ENUMERATION_PROPERTIES and not any(code in last for code in STANDARD_CODES)


def is_meta_type(type_id: str) -> bool:
    return type_id.startswith(META_TYPE_PREFIXES)


def display_id(mid: str) -> str:
    return mid.replace(".", "/", 1)


def property_names(counts: dict[str, int]) -> dict[str, str]:
    """``{property id: display name}`` with the shortest readable suffix."""
    def words(pid, n):
        segments = [s.replace("_", " ").strip() for s in pid.replace("#", ".").split(".") if s.strip()]
        return " ".join(segments[-n:])

    groups = collections.defaultdict(list)
    for pid in counts:
        groups[words(pid, 1)].append(pid)
    names = {}
    for last, pids in groups.items():
        pids.sort(key=lambda p: (-counts[p], p))
        names[pids[0]] = last
        taken = {last}
        for pid in pids[1:]:
            for n in (2, 3):
                candidate = words(pid, n)
                if candidate not in taken:
                    break
            else:
                candidate = f"{last} ({pid})"
            names[pid] = candidate
            taken.add(candidate)
    return names


def read_groups(path, limit=None):
    """Yield ``(subject, [(predicate, object), ...])`` for a subject-grouped TSV."""
    current, facts = None, []
    with open(path, encoding="utf-8", errors="replace") as source:
        for i, line in enumerate(source):
            if limit and i >= limit:
                break
            fields = line.rstrip("\n").split("\t", 2)
            if len(fields) != 3:
                continue
            subject, predicate, obj = fields
            if subject != current:
                if current is not None:
                    yield current, facts
                current, facts = subject, []
            facts.append((predicate, obj))
    if current is not None:
        yield current, facts


class Verbalizer:
    def __init__(self, titles, schema_names, fmt):
        self.titles = titles                  # mid -> title
        self.schema_names = schema_names      # type id -> display name
        self.fmt = fmt
        self.entities = {}                    # key -> "base\tnotable_mid\tlabel" | int (CVT type index)
        self.cvt_types: list[str] = []
        self.cvt_index: dict[str, int] = {}
        self.notable_counts = collections.Counter()
        self.name_counts = collections.Counter()   # hash(candidate name) -> entities
        self.property_counts = collections.Counter()
        self.stats = collections.Counter()

    # ---- pass 1 -------------------------------------------------------------
    def scan(self, dump, limit=None, progress_every=5_000_000):
        started = time.time()
        pending = []   # (key, base, notables, label) until notable counts are known
        for n, (subject, facts) in enumerate(read_groups(dump, limit)):
            key = mid_key(subject)
            if key is None:
                continue
            label, notables, types = "", [], []
            for predicate, obj in facts:
                if predicate == "type.object.name":
                    label = label or obj
                elif predicate == "common.topic.notable_types":
                    notables.append(obj)
                elif predicate == "type.object.type":
                    types.append(obj)
                if not is_meta_property(predicate) and predicate != "type.object.name":
                    self.property_counts[predicate] += 1
            for t in notables:
                self.notable_counts[t] += 1
            title = self.titles.get(subject, "")
            if title or label:
                if len(notables) > 1:
                    # Rare (591): pick the most specific once frequencies are known.
                    pending.append((key, title, label, notables))
                else:
                    self._add_named(key, title, label, notables[0] if notables else "")
            else:
                domain = [t for t in types if not is_meta_type(t)]
                if domain:
                    t = domain[0]
                    if t not in self.cvt_index:
                        self.cvt_index[t] = len(self.cvt_types)
                        self.cvt_types.append(t)
                    self.entities[key] = self.cvt_index[t]
                    self.stats["cvt"] += 1
                else:
                    self.stats["dropped_entities"] += 1
            if progress_every and (n + 1) % progress_every == 0:
                print(f"pass 1: {n + 1:,} subjects, {time.time() - started:.0f}s", flush=True)
        for key, title, label, notables in pending:
            notable = min(notables, key=lambda t: (self.notable_counts[t], t))
            self._add_named(key, title, label, notable)
        self.stats["multi_notable"] = len(pending)

    def _add_named(self, key, title, label, notable):
        base = title or label
        self.entities[key] = f"{base}\t{notable}\t{label if title and label != title else ''}"
        self.stats["title" if title else "label"] += 1
        if title:
            # Only titles compete for the bare name: labels always get a suffix.
            self.name_counts[hash(base)] += 1
        if notable:
            self.name_counts[hash((base, notable))] += 1

    # ---- naming ---------------------------------------------------------------
    def notable_name(self, notable_mid):
        record = self.entities.get(mid_key(notable_mid)) if notable_mid else None
        if isinstance(record, str):
            return record.split("\t", 1)[0]
        return ""

    def name(self, mid):
        """Display name of an entity, or ``None`` when it was dropped."""
        record = self.entities.get(mid_key(mid))
        if record is None:
            return None
        if isinstance(record, int):
            type_id = self.cvt_types[record]
            type_name = self.schema_names.get(type_id) or type_id.rsplit(".", 1)[-1].replace("_", " ").capitalize()
            return self.fmt.escape_name(f"{type_name} ({display_id(mid)})")
        base, notable_mid, _label = record.split("\t")
        is_title = mid in self.titles
        type_name = self.notable_name(notable_mid)
        if is_title and self.name_counts[hash(base)] == 1:
            name = base
        elif type_name and self.name_counts[hash((base, notable_mid))] == 1:
            name = f"{base} ({type_name})"
        elif type_name:
            name = f"{base} ({type_name}, {display_id(mid)})"
        else:
            name = f"{base} ({display_id(mid)})"
        return self.fmt.escape_name(name)

    # ---- pass 2 -------------------------------------------------------------
    def write(self, dump, output, limit=None, progress_every=5_000_000):
        names = property_names(self.property_counts)
        self.property_display = names
        fmt, esc = self.fmt, self.fmt.escape_name
        rel_names = {pid: esc(name) for pid, name in names.items()}
        started = time.time()
        opener = gzip.open if output.endswith(".gz") else open
        kwargs = {"compresslevel": 1} if output.endswith(".gz") else {}
        with opener(output, "wt", encoding="utf-8", **kwargs) as out:
            for n, (subject, facts) in enumerate(read_groups(dump, limit)):
                if mid_key(subject) is None:
                    continue
                s = self.name(subject)
                if s is None:
                    self.stats["facts_dropped_subject"] += len(facts)
                    continue
                record = self.entities[mid_key(subject)]
                label_fact = isinstance(record, str) and record.split("\t")[2]
                if label_fact:
                    out.write(fmt.render(s, "name", esc(label_fact)) + "\n")
                    self.stats["facts_written"] += 1
                # Distinct source facts can verbalize to the same line (e.g. twitter and
                # facebook URLs that both end in the same handle); duplicates would
                # inflate the leaf counts used by <count>.
                written = set()
                for predicate, obj in facts:
                    relation = rel_names.get(predicate)
                    if relation is None:
                        self.stats["facts_dropped_meta"] += 1
                        continue
                    if obj.startswith("m.") and mid_key(obj) is not None:
                        o = self.name(obj)
                        if o is None:
                            self.stats["facts_dropped_object"] += 1
                            continue
                    elif obj.startswith("g."):
                        self.stats["facts_dropped_object"] += 1
                        continue
                    else:
                        o = esc(obj)
                        if not o:
                            continue
                    line = fmt.render(s, relation, o)
                    if line in written:
                        self.stats["facts_duplicate"] += 1
                        continue
                    written.add(line)
                    out.write(line + "\n")
                    self.stats["facts_written"] += 1
                if progress_every and (n + 1) % progress_every == 0:
                    print(f"pass 2: {n + 1:,} subjects, {self.stats['facts_written']:,} facts, "
                          f"{time.time() - started:.0f}s", flush=True)


def load_schema_names(path):
    names = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\n").split("\t")
            if len(fields) == 3 and fields[1] == "type.object.name":
                names.setdefault(fields[0], fields[2])
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--en-titles", required=True)
    parser.add_argument("--schema-names", required=True,
                        help="type.object.name lines of fb_en_nonM.txt (schema ids)")
    parser.add_argument("--enumeration-properties", default=None,
                        help="properties with expected type type.enumeration (identifiers)")
    parser.add_argument("--format", default="arrow", choices=["arrow", "angle"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats", default=None, help="JSON with counts and relation names")
    parser.add_argument("--limit", type=int, default=None, help="Read only the first N lines (testing)")
    args = parser.parse_args()

    if args.enumeration_properties:
        load_enumeration_properties(args.enumeration_properties)
    titles = load_en_titles(__import__("pathlib").Path(args.en_titles))
    print(f"{len(titles):,} Wikipedia titles", flush=True)
    verbalizer = Verbalizer(titles, load_schema_names(args.schema_names), get_format(args.format))
    verbalizer.scan(args.dump, args.limit)
    print("pass 1:", dict(verbalizer.stats), flush=True)
    if os.path.dirname(args.output):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
    verbalizer.write(args.dump, args.output, args.limit)
    print("done:", dict(verbalizer.stats), flush=True)
    if args.stats:
        with open(args.stats, "w") as out:
            json.dump({"stats": dict(verbalizer.stats),
                       "relations": verbalizer.property_display,
                       "property_counts": dict(verbalizer.property_counts)}, out, indent=1)


if __name__ == "__main__":
    main()
