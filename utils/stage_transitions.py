"""Does the model find the right information, and does it use it?

Conditional stage transitions of eval traces on RoG datasets (WebQSP, CWQ):
given the right information at one step, does the trace move to the next?

The RoG sample carries the gold subgraph (``graph``: ``[head, relation,
tail]`` with Freebase CVTs as ``m.xxx``), the question entities
(``q_entity``) and the answer entities (``a_entity``). On the subgraph,
taken as undirected, the shortest paths from a question entity to an answer
have length ``L``; layer ``k`` holds the nodes at distance ``k`` from the
question entities and ``L - k`` from the answers. Relation names are not
compared (the KB verbalizes them differently), only the nodes a retrieved
fact connects:

* ``S1``  entity: a retrieved fact mentions a question entity;
* ``H1``  first fact: a retrieved fact links layer 0 to layer 1;
* ``Hk``  next fact (paths of 2+ hops, e.g. through a CVT): layer k-1 to k;
* ``AF``  answer fact: every hop of a shortest path was retrieved, so at
  least one answer is in a fact reached from the question entity;
* ``ALL`` all answers: every gold answer appears in a retrieved fact (on
  multi-answer questions AF alone does not tell a complete answer list from a
  partial one; ``cov`` is the share of gold answers retrieved);
* ``found``: an answer appears in any retrieved fact (reached or not);
* ``acc`` answer: ``evaluation.correct`` (or ``hit``: at least one right
  answer, ``evaluation.precision > 0``).

Rates are conditional on the previous stage (``H1|S1``, ``H2|H1``,
``ALL|AF``, ``acc|ALL``), so "finds" (S1 → AF → ALL) and "uses" (ALL → acc)
are separate.

    python utils/stage_transitions.py logs/a.out.0 logs/b.out.0 [--dump rows.jsonl]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refactx.fact_format import get_format  # noqa: E402

ID_SUFFIX = re.compile(r"\s*\((?:[mg][/.][\w]+|Q\d+)\)$")
MAX_DEPTH = 4


def _list(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
    return list(value or [])


def norm(node: str) -> str:
    """KB label or RoG node -> comparable key: ``m/0abc`` and ``m.0abc`` -> ``m.0abc``;
    ``Leon Cole (m/0n9hk0h)`` -> ``leon cole``; names lowercased."""
    node = node.strip()
    if re.fullmatch(r"[mg][/.][\w]+", node):
        return node.replace("/", ".")
    return ID_SUFFIX.sub("", node).strip().lower()


def bfs(adj, sources, max_depth=MAX_DEPTH):
    dist = {s: 0 for s in sources if s in adj}
    queue = deque(dist)
    while queue:
        u = queue.popleft()
        if dist[u] >= max_depth:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def layers(graph, q_entities, answers):
    """Layers of the shortest question->answer paths, or None if none within MAX_DEPTH."""
    adj = defaultdict(set)
    for h, _, t in graph:
        h, t = norm(h), norm(t)
        adj[h].add(t)
        adj[t].add(h)
    ds, dt = bfs(adj, q_entities), bfs(adj, answers)
    common = [ds[v] + dt[v] for v in ds if v in dt]
    if not common:
        return None
    length = min(common)
    if length == 0:
        return None  # the answer is a question entity
    out = [set() for _ in range(length + 1)]
    for v, d in ds.items():
        if v in dt and d + dt[v] == length:
            out[d].add(v)
    return out


def score(row, fmt):
    s = row["input_sample"]
    q_ent = {norm(e) for e in _list(s.get("q_entity"))}
    answers = {norm(a) for a in _list(s.get("a_entity")) or _list(s.get("answer"))}
    lay = layers(_list(s.get("graph")), q_ent, answers)
    edges, nodes = set(), set()
    for t in row.get("triples") or []:
        p = fmt.parse(t.strip())
        if not p:
            continue
        a, b = norm(p[0]), norm(p[2])
        edges.add((a, b))
        edges.add((b, a))
        nodes |= {a, b}
    ev = row["evaluation"]
    cov = len(answers & nodes) / len(answers) if answers else 0.0
    res = {"cov": cov, "all": bool(answers) and cov == 1, "multi": len(answers) > 1, "id": s.get("id"), "correct": bool(ev.get("correct")), "hit": (ev.get("precision") or 0) > 0,
           "s1": bool(q_ent & nodes), "found": bool(answers & nodes), "hops": None}
    if lay is None:
        return res
    res["hops"] = len(lay) - 1
    hop_ok, reached = [], set(lay[0])
    for k in range(1, len(lay)):
        nxt = {v for v in lay[k] if any((u, v) in edges for u in reached)}
        hop_ok.append(bool(nxt))
        if not nxt:
            break
        reached = nxt
    res["hop_ok"] = hop_ok
    res["af"] = len(hop_ok) == res["hops"] and all(hop_ok)
    return res


def pct(num, den):
    return f"{100 * num / den:5.1f}" if den else "  n/a"


def summarize(name, rows):
    with_path = [r for r in rows if r["hops"]]
    n = len(rows)
    s1 = [r for r in with_path if r["s1"]]
    h1 = [r for r in s1 if r["hop_ok"] and r["hop_ok"][0]]
    multi = [r for r in h1 if r["hops"] >= 2]
    h2 = [r for r in multi if len(r["hop_ok"]) >= 2 and r["hop_ok"][1]]
    af = [r for r in with_path if r["af"]]
    no_af = [r for r in with_path if not r["af"]]
    print(f"{name}\n  n={n} with gold path={len(with_path)} | acc={pct(sum(r['correct'] for r in rows), n)}"
          f" hit={pct(sum(r['hit'] for r in rows), n)} found={pct(sum(r['found'] for r in rows), n)}")
    print(f"  finds: S1={pct(len(s1), len(with_path))}  H1|S1={pct(len(h1), len(s1))}"
          f"  H2|H1={pct(len(h2), len(multi))} (n={len(multi)})  AF={pct(len(af), len(with_path))}")
    full = [r for r in af if r["all"]]
    part = [r for r in af if not r["all"]]
    n_multi = sum(r["multi"] for r in af)
    print(f"  complete: ALL|AF={pct(len(full), len(af))}"
          f"  ALL|AF multi-answer={pct(sum(r['all'] for r in af if r['multi']), n_multi)} (n={n_multi})"
          f"  mean cov|AF={sum(r['cov'] for r in af) / len(af) if af else 0:.2f}")
    print(f"  uses:  acc|ALL={pct(sum(r['correct'] for r in full), len(full))}"
          f"  acc|AF,partial={pct(sum(r['correct'] for r in part), len(part))}"
          f"  acc|AF={pct(sum(r['correct'] for r in af), len(af))}"
          f"  hit|AF={pct(sum(r['hit'] for r in af), len(af))}"
          f"  acc|notAF={pct(sum(r['correct'] for r in no_af), len(no_af))}"
          f"  hit|notAF={pct(sum(r['hit'] for r in no_af), len(no_af))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    dump = open(args.dump, "w") if args.dump else None
    for path in args.outs:
        with open(path) as fh:
            meta = json.loads(fh.readline())
            fmt = get_format(meta.get("fact_format") or "angle")
            rows = [score(r, fmt) for r in map(json.loads, fh) if "input_sample" in r]
        summarize(path, rows)
        if dump:
            for r in rows:
                dump.write(json.dumps({"log": path, **r}) + "\n")


if __name__ == "__main__":
    main()
