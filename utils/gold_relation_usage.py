"""Which Freebase relations lie on gold question-to-answer paths (RoG train).

For every training question the shortest paths from the question entities to
the gold answers in the RoG subgraph are collected (all shortest paths, up to
``--max-depth`` hops). Each predicate is counted once per question, both as the
raw Freebase id and under the short name used in the ReFactX index
(``simplify_property``), so the result can be joined with ``kb_stats``.

Example::

    python -m utils.gold_relation_usage --out logs/kbstats/gold_relations.tsv
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from datasets import load_dataset

from utils.build_path_sft import norm
from utils.load_freebase_properties import simplify_property


def shortest_path_predicates(graph, sources, targets, max_depth):
    """Predicates on any shortest path from *sources* to *targets* (BFS layers)."""
    out_edges = defaultdict(list)
    for subject, predicate, obj in graph:
        out_edges[norm(subject)].append((predicate, norm(obj)))
    targets = {norm(t) for t in targets}
    frontier = {norm(s) for s in sources if s}
    seen = set(frontier)
    layers = []
    for _ in range(max_depth):
        layer, nxt = [], set()
        for node in frontier:
            for predicate, obj in out_edges.get(node, []):
                layer.append((node, predicate, obj))
                if obj not in seen:
                    nxt.add(obj)
        layers.append(layer)
        reached = nxt & targets
        if reached:
            # Walk back from the reached targets to keep only edges on shortest paths.
            keep, wanted = set(), reached
            for layer_edges in reversed(layers):
                parents = set()
                for node, predicate, obj in layer_edges:
                    if obj in wanted:
                        keep.add(predicate)
                        parents.add(node)
                wanted = parents
            return keep
        seen |= nxt
        frontier = nxt
        if not frontier:
            break
    return set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+",
                        default=["rmanluo/RoG-webqsp", "rmanluo/RoG-cwq"])
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    raw, short, in_graph = Counter(), Counter(), Counter()
    questions = with_path = 0
    for name in args.datasets:
        for sample in load_dataset(name, split=args.split):
            questions += 1
            answers = sample.get("answer") or []
            if isinstance(answers, str):
                answers = [answers]
            graph = sample.get("graph") or []
            for predicate in {p for _s, p, _o in graph}:
                in_graph[predicate] += 1
            used = shortest_path_predicates(
                graph, sample.get("q_entity") or [], answers, args.max_depth)
            if used:
                with_path += 1
            for predicate in used:
                raw[predicate] += 1
    for predicate, count in raw.items():
        short[simplify_property(predicate)] += count

    with open(args.out, "w") as out:
        out.write("predicate\tshort_name\tquestions_on_path\tquestions_in_subgraph\n")
        for predicate in sorted(in_graph, key=lambda p: (-raw[p], -in_graph[p])):
            out.write(f"{predicate}\t{simplify_property(predicate)}\t"
                      f"{raw[predicate]}\t{in_graph[predicate]}\n")
    print(f"{questions} questions, {with_path} with a gold path, "
          f"{len(raw)} predicates on paths, {len(in_graph)} in subgraphs")
    for predicate, count in raw.most_common(25):
        print(f"{count:6d}  {predicate}  -> {simplify_property(predicate)}")


if __name__ == "__main__":
    main()
