"""Re-score eval outputs with the current refactx.get_answer (e.g. after a parser fix).

    python utils/rescore.py logs/X.out.0 [...]          prints old/new accuracy
    python utils/rescore.py --write logs/X.out.0        also rewrites the file (keeps X.out.0.bak)
"""
import json
import shutil
import sys

import refactx
sys.path.insert(0, "utils")
from eval import calculate_metrics  # noqa: E402

write = "--write" in sys.argv
for path in [a for a in sys.argv[1:] if a != "--write"]:
    rows = [json.loads(line) for line in open(path)]
    old = new = n = 0
    key = (rows[0].get("answer_key") if "question" not in rows[0] else None) or "answer"
    for r in rows:
        if "question" not in r:
            continue
        n += 1
        old += r["evaluation"]["correct"]
        if "<answer>" not in (r.get("full_prediction") or ""):
            new += r["evaluation"]["correct"]  # scored by other code: left as it is
            continue
        pred = refactx.get_answer(r["full_prediction"])
        p, rc, f1, c, dk = calculate_metrics(pred, r["input_sample"], answer_key=key)
        r.update(prediction=pred, answer_complete=bool(pred),
                 evaluation=dict(precision=p, recall=rc, f1=f1, correct=c, dont_know=dk))
        new += c
    print(f"{path}: n={n} acc {100*old/n:.1f} -> {100*new/n:.1f}")
    if write:
        shutil.copy(path, path + ".bak")
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
