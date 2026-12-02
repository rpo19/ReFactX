"""Answer-conditioned ("hinted") trace-generation tasks for a teacher model.

The teacher runs the normal constrained ReFactX decoding (``utils/eval.py``,
greedy or ``own_beam``), but its user message carries a ``### Hints`` block with
everything the dataset knows about how to get from the question to the answer:
the gold answer, the question entities, and the gold reasoning structure
(KQA Pro KoPL program, WebQSP inferential chain and constraints, 2Wiki
evidence triples, or a RoG graph path from the question entities to the
answers). The teacher system prompt (``prompt`` sub-command) tells the model
to use the hints only to choose which facts to retrieve and never to mention
them. :mod:`utils.build_hinted_sft` then keeps the verified traces and swaps in
the student prompt and the plain question.

Two task types per source question (``--tasks``):

``qa``
    The original question; answer = gold answer.
``entities``
    Question-entity disambiguation: "Which knowledge-base entities does this
    question mention? ..." The trace retrieves a fact for each entity (the
    entity name alone may be ambiguous) and the answer is the list of entities
    with their KB names.

Rows: ``{"id", "source_id", "dataset", "task", "question", "teacher_question",
"answer", "entities", "hints"}``; ``question`` is what the student will see.

Examples::

    python -m utils.hinted_tasks build --dataset webqsp --split train --n 200 \\
        --output data/hinted/webqsp_train_pilot.jsonl
    python -m utils.hinted_tasks prompt prompts/prompt_compact_arrow.yaml \\
        prompts/prompt_compact_arrow_hinted.yaml
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import zipfile
from collections import defaultdict, deque
from pathlib import Path

import yaml

ENTITY_TEMPLATE = (
    "Which knowledge-base entities does this question mention? Retrieve a fact about each "
    "entity that identifies it, then answer with the list of entities, using their exact "
    "names from the retrieved facts.\nQuestion: {question}"
)

HINT_SECTION = """\

## Teacher mode
The user message ends with a `### Hints` block taken from the dataset: the
correct answer and, when available, the question entities and the reasoning
steps (a query, a program or a chain of relations). The student model that
will learn from your output does not see the hints.
- Use the hints only to decide which facts to retrieve. Every fact must still
  be retrieved with the tools, and the KB may use different names for
  entities and relations than the hints: follow the names in the retrieved
  facts.
- Write the trace as if you did not have the hints. Never mention the hints,
  the correct answer, the dataset, a query or a program.
- Answer only with what the retrieved facts support, in the answer format
  above. If they do not support the hinted answer, answer `["I don't know."]`."""

SHOW_ANSWERS = 10
PAREN = re.compile(r"\s*\([^()]*\)\s*$")


def base_name(name):
    """``"Move (1970 film)"`` -> ``"move"``: drop a trailing parenthetical, lowercase."""
    return PAREN.sub("", str(name)).strip().lower()


def _words(text):
    return re.findall(r"[^\W_]+", str(text).lower())


def mentioned(entity, question):
    """At least half of the entity's words (ignoring 1-2 letter ones) occur in the question."""
    words = [w for w in _words(base_name(entity) or entity) if len(w) > 2] or _words(entity)
    q = set(_words(question))
    return bool(words) and sum(w in q for w in words) * 2 >= len(words)


def render_hints(answer, entities=None, steps=None, extra=None):
    lines = []
    shown = answer[:SHOW_ANSWERS]
    more = f" (and {len(answer) - SHOW_ANSWERS} more)" if len(answer) > SHOW_ANSWERS else ""
    lines.append(f"- Correct answer: {json.dumps(shown, ensure_ascii=False)}{more}")
    if entities:
        lines.append(f"- Question entities: {json.dumps(entities, ensure_ascii=False)}")
    for key, value in (extra or {}).items():
        lines.append(f"- {key}: {value}")
    if steps:
        lines.append("- Reasoning steps:")
        lines.extend(f"  {s}" for s in steps)
    return "### Hints\n" + "\n".join(lines)


def make_rows(dataset, source_id, question, answer, entities, steps, tasks, extra=None):
    """One row per task. ``entities`` are dataset names (KB names may differ)."""
    rows = []
    if "qa" in tasks and answer:
        rows.append(dict(
            id=f"{source_id}:qa", source_id=source_id, dataset=dataset, task="qa",
            question=question, answer=answer, entities=entities,
            teacher_question=question + "\n\n" + render_hints(answer, entities, steps, extra),
            hints=dict(steps=steps, **(extra or {}))))
    if "entities" in tasks and entities:
        student = ENTITY_TEMPLATE.format(question=question)
        note = {"Note": "the KB names of these entities may add a type or an id in parentheses; "
                        "use the names from the retrieved facts"}
        rows.append(dict(
            id=f"{source_id}:entities", source_id=source_id, dataset=dataset, task="entities",
            question=student, answer=entities, entities=entities,
            teacher_question=student + "\n\n" + render_hints(entities, None, steps, note),
            hints=dict(steps=steps, original_answer=answer)))
    return rows


# --------------------------------------------------------------------------- KQA Pro

FILTERS = {"FilterStr", "FilterNum", "FilterYear", "FilterDate"}


class KQAResolver:
    """Map ``Find(name)`` to the index label (``name`` or ``name (QID)`` when ambiguous)."""

    def __init__(self, kb_path):
        from utils.prep_kqa_pro import display_names, value_to_string
        self.kb = json.load(open(kb_path, encoding="utf-8"))
        self.display, _ = display_names(self.kb)
        self.value_to_string = value_to_string
        self.by_name = defaultdict(list)
        for qid, ent in self.kb["entities"].items():
            self.by_name[ent["name"]].append(qid)

    def _ancestors(self, cids):
        seen, todo = set(), list(cids)
        while todo:
            c = todo.pop()
            if c in seen:
                continue
            seen.add(c)
            todo.extend(self.kb["concepts"].get(c, {}).get("instanceOf", []))
        return {self.kb["concepts"][c]["name"] for c in seen if c in self.kb["concepts"]}

    def _keep(self, qid, step):
        ent, fn, args = self.kb["entities"][qid], step["function"], step["inputs"]
        if fn == "FilterConcept":
            return args[0] in self._ancestors(ent.get("instanceOf", []))
        if fn in FILTERS and (len(args) < 3 or args[2] == "="):
            key, value = args[0], args[1]
            for attr in ent["attributes"]:
                if attr["key"] == key:
                    text = self.value_to_string(attr["value"]) or ""
                    if text == value or (fn == "FilterYear" and text[:4] == value):
                        return True
            return False
        return True

    def find_labels(self, program):
        """Index labels of the Find entities, or None if one stays ambiguous."""
        users = defaultdict(list)
        for i, step in enumerate(program):
            for d in step["dependencies"]:
                users[d].append(i)
        labels = []
        for i, step in enumerate(program):
            if step["function"] != "Find":
                continue
            cands = self.by_name.get(step["inputs"][0], [])
            j = i
            # Narrow with the filters applied directly to this Find.
            while len(cands) > 1 and len(users[j]) == 1:
                j = users[j][0]
                if program[j]["function"] not in FILTERS | {"FilterConcept"}:
                    break
                cands = [q for q in cands if self._keep(q, program[j])]
            if len(cands) != 1:
                return None
            labels.append(self.display[cands[0]])
        return labels


def render_program(program):
    steps = []
    for i, step in enumerate(program, 1):
        args = ", ".join(step["inputs"])
        deps = ", ".join(str(d + 1) for d in step["dependencies"])
        steps.append(f"{i}. {step['function']}({args})" + (f" <- step {deps}" if deps else ""))
    return steps


def kqa_rows(args, tasks):
    resolver = KQAResolver(Path(args.kqa_dir) / "kb.json")
    path = Path(args.kqa_dir) / f"{args.split}.jsonl"
    for line in open(path, encoding="utf-8"):
        s = json.loads(line)
        if "answer" not in s:
            continue
        entities = resolver.find_labels(s["program"]) or []
        yield from make_rows("kqa", s["id"], s["question"], [str(s["answer"])], entities,
                             render_program(s["program"]), tasks)


# --------------------------------------------------------------------------- RoG (WebQSP, CWQ)

def simplify(rel):
    from utils.load_freebase_properties import simplify_property
    return simplify_property(rel)


def graph_path(graph, sources, targets, max_depth=4):
    """Shortest path (list of triples) from a source to a target; edges are walked
    both ways, as in the KB with inverses."""
    adjacency = defaultdict(list)
    for s, p, o in graph:
        adjacency[s.lower()].append((o, s, p, o))
        adjacency[o.lower()].append((s, s, p, o))
    targets = {t.lower() for t in targets}
    queue = deque((s.lower(), []) for s in sources if s)
    seen = set()
    while queue:
        node, path = queue.popleft()
        if node in targets and path:
            return path
        if len(path) >= max_depth:
            continue
        for nxt, s, p, o in adjacency.get(node, []):
            if nxt.lower() not in seen:
                seen.add(nxt.lower())
                queue.append((nxt.lower(), path + [(s, p, o)]))
    return None


def webqsp_parses(zip_path):
    """{QuestionId: parse} from the original WebQSP release (inferential chain, constraints)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith(("WebQSP.train.json", "WebQSP.test.json")):
                for q in json.load(z.open(name))["Questions"]:
                    good = [p for p in q["Parses"] if p.get("InferentialChain")]
                    if good:
                        out[q["QuestionId"]] = good[0]
    return out


def _as_list(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
    return value or []


def webqsp_steps(parse):
    chain = [simplify(r) for r in _as_list(parse["InferentialChain"])]
    steps = [f"from {parse['TopicEntityName']} follow: " + " -> ".join(chain)]
    for c in _as_list(parse.get("Constraints")):
        name = c.get("EntityName") or c.get("Argument")
        steps.append(f"constraint: {simplify(c['NodePredicate'])} {c['Operator'].lower()} {name}")
    if parse.get("Order") not in (None, "None"):
        steps.append(f"order: {parse['Order']}")
    return steps


def rog_rows(args, tasks):
    from datasets import load_dataset
    name = {"webqsp": "rmanluo/RoG-webqsp", "cwq": "rmanluo/RoG-cwq"}[args.dataset]
    parses = webqsp_parses(args.webqsp_zip) if args.dataset == "webqsp" and args.webqsp_zip else {}
    data = load_dataset(name, split=args.split)
    for i in _order(len(data), args):
        s = data[i]
        answer = list(s["answer"])
        # RoG q_entity also lists constraint types ("Country") that the question
        # does not name; keep the entities mentioned in the question.
        entities = [e for e in s["q_entity"]
                    if not re.match(r"^[mg]\.", e) and mentioned(e, s["question"])]
        parse = parses.get(s["id"])
        if parse:
            steps = webqsp_steps(parse)
        else:
            path = graph_path(s["graph"], s["q_entity"], s["a_entity"] or answer)
            steps = [f"{a} -> {simplify(r)} -> {b}" for a, r, b in path] if path else []
        yield from make_rows(args.dataset, s["id"], s["question"], answer, entities, steps, tasks)


# --------------------------------------------------------------------------- 2WikiMultihopQA

def twowiki_rows(args, tasks):
    from datasets import load_dataset
    data = load_dataset("xanhho/2WikiMultihopQA", split=args.split)
    for i in _order(len(data), args):
        s = data[i]
        q = s["question"].lower()
        evidences = s["evidences"]
        if isinstance(evidences, str):  # stored as a JSON string
            evidences = json.loads(evidences)
        evidences = [e for e in evidences if len(e) == 3]
        names = []
        for subj, _, obj in evidences:
            for n in (subj, obj):
                if n not in names and base_name(n) and base_name(n) in q:
                    names.append(n)
        steps = [f"{a} -> {r} -> {b}" for a, r, b in evidences]
        yield from make_rows("2wiki", s["_id"], s["question"], [s["answer"]], names, steps,
                             tasks, extra={"Question type": s["type"]})


# --------------------------------------------------------------------------- CLI

def _order(n, args):
    idx = list(range(n))
    random.Random(args.seed).shuffle(idx)
    return idx


def load_exclude(paths):
    ids = set()
    for p in paths or []:
        text = Path(p).read_text(encoding="utf-8")
        if p.endswith(".jsonl"):
            ids |= {str(json.loads(l).get("id")) for l in text.splitlines() if l.strip()}
        else:
            ids |= {str(x) for x in json.loads(text)}
    return ids


def build(args):
    tasks = set(args.tasks.split(","))
    gen = {"kqa": kqa_rows, "webqsp": rog_rows, "cwq": rog_rows, "2wiki": twowiki_rows}[args.dataset]
    exclude = load_exclude(args.exclude)
    rows, sources = [], set()
    for row in gen(args, tasks):
        if row["source_id"] in exclude:
            continue
        if row["source_id"] not in sources:
            if args.n and len(sources) >= args.n:
                break
            sources.add(row["source_id"])
        rows.append(row)
    if args.dataset == "kqa":  # KQA is read in file order: shuffle after the fact
        random.Random(args.seed).shuffle(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_task = defaultdict(int)
    for r in rows:
        by_task[r["task"]] += 1
    print(f"{len(sources)} questions -> {len(rows)} rows {dict(by_task)} -> {args.output}")


def write_teacher_prompt(student_path, output_path):
    """Append :data:`HINT_SECTION` to the system message of a student prompt."""
    messages = yaml.safe_load(open(student_path, encoding="utf-8"))
    out = []
    for m in messages:
        content = m["content"] + HINT_SECTION if m["role"] == "system" else m["content"]
        body = "\n".join(("    " + l) if l else "" for l in content.split("\n"))
        out.append(f"- role: {m['role']}\n  content: |-\n{body}\n")
    Path(output_path).write_text("".join(out), encoding="utf-8")
    assert yaml.safe_load(open(output_path, encoding="utf-8"))[0]["content"].endswith(HINT_SECTION.strip()[-40:])
    print(f"wrote {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write hinted task rows")
    b.add_argument("--dataset", required=True, choices=["kqa", "webqsp", "cwq", "2wiki"])
    b.add_argument("--split", default="train")
    b.add_argument("--n", type=int, default=None, help="number of source questions")
    b.add_argument("--tasks", default="qa,entities")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--exclude", nargs="*", help="JSON id lists / JSONL files with ids to skip")
    b.add_argument("--kqa-dir", default="/workspace/data/kqa_pro")
    b.add_argument("--webqsp-zip", default="data/WebQSP.zip")
    b.add_argument("--output", required=True)
    p = sub.add_parser("prompt", help="teacher prompt = student prompt + hint instructions")
    p.add_argument("student")
    p.add_argument("output")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args)
    else:
        write_teacher_prompt(args.student, args.output)


if __name__ == "__main__":
    main()
