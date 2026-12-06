"""Load the KQA Pro facts into Neo4j as a graph that mirrors the trie exactly.

Every label in the verbalized triples (the same file the trie index is built
from) is a ``(:KQA2 {label})`` node, every triple a ``[:F {p}]`` edge, so a
graph backend and the trie return the same facts.  Entity and concept nodes
also carry what is needed to tell homonyms apart:

  label   the trie label, e.g. ``Milan (Q6850484)``
  name    the bare name, ``Milan``
  qid, kind (entity | concept | literal | statement), types, year
  degree  number of facts with the node as subject

  python utils/build_kqa_neo4j_v2.py \
      --triples /workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import click
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.prep_kqa_pro import _year, clean_text, display_names  # noqa: E402

LINE = re.compile(r"^<(.*?)> <(.*?)> <(.*)> \.$")


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


@click.command()
@click.option("--triples", required=True, type=click.Path(exists=True))
@click.option("--kb", default="/workspace/data/kqa_pro/kb.json", show_default=True)
@click.option("--label-style", default="qid", show_default=True,
              help="Must match the labels of --triples.")
@click.option("--uri", default="bolt://localhost:7687")
@click.option("--user", default="neo4j")
@click.option("--password", default="password")
@click.option("--database", default="freebase-v2")
@click.option("--node-label", default="KQA2")
@click.option("--reset", is_flag=True, help="Delete existing nodes with --node-label first.")
@click.option("--batch-size", default=20000)
def main(triples, kb, label_style, uri, user, password, database, node_label, reset, batch_size):
    kb = json.load(open(kb, encoding="utf-8"))
    display, _ = display_names(kb, label_style)
    meta = {}
    for section in ("concepts", "entities"):
        for qid, info in kb[section].items():
            types = [clean_text(kb["concepts"][t]["name"]) for t in info.get("instanceOf", [])
                     if t in kb["concepts"]]
            meta[display[qid]] = {
                "qid": qid, "name": clean_text(info.get("name", "")) or qid,
                "kind": "concept" if section == "concepts" else "entity",
                "types": types, "year": _year(info) or "",
            }

    facts, degree, labels = [], collections.Counter(), set()
    for line in gzip.open(triples, "rt", encoding="utf-8"):
        m = LINE.match(line.strip())
        if not m:
            continue
        s, p, o = m.groups()
        facts.append({"s": s, "p": p, "o": o})
        degree[s] += 1
        labels.update((s, o))
    nodes = []
    for label in labels:
        node = meta.get(label) or {"qid": "", "name": label, "types": [], "year": "",
                                   "kind": "statement" if " | " in label else "literal"}
        nodes.append({"label": label, "degree": degree[label], **node})
    click.echo(f"{len(nodes):,} nodes, {len(facts):,} facts")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session(database=database) as session:
        if reset:
            session.run(f"MATCH (n:{node_label}) CALL {{ WITH n DETACH DELETE n }} "
                        f"IN TRANSACTIONS OF 10000 ROWS").consume()
        session.run(f"CREATE INDEX {node_label.lower()}_label IF NOT EXISTS "
                    f"FOR (n:{node_label}) ON (n.label)").consume()
        session.run(f"CREATE INDEX {node_label.lower()}_name IF NOT EXISTS "
                    f"FOR (n:{node_label}) ON (n.name)").consume()
        session.run("CALL db.awaitIndexes()").consume()
        for batch in chunks(nodes, batch_size):
            session.run(f"UNWIND $rows AS r MERGE (n:{node_label} {{label: r.label}}) "
                        f"SET n.name = r.name, n.qid = r.qid, n.kind = r.kind, "
                        f"n.types = r.types, n.year = r.year, n.degree = r.degree",
                        rows=batch).consume()
        click.echo("nodes done")
        for i, batch in enumerate(chunks(facts, batch_size)):
            session.run(f"UNWIND $rows AS r "
                        f"MATCH (s:{node_label} {{label: r.s}}) MATCH (o:{node_label} {{label: r.o}}) "
                        f"CREATE (s)-[:F {{p: r.p}}]->(o)", rows=batch).consume()
            if i % 10 == 0:
                click.echo(f"  facts {min((i + 1) * batch_size, len(facts)):,}")
        n = session.run(f"MATCH (:{node_label})-[f:F]->() RETURN count(f) AS n").single()["n"]
    click.echo(f"done: {n:,} edges")


if __name__ == "__main__":
    main()
