"""How invasive is the trie? Per-token diagnostics of constrained fact generation.

For every fact the model generated in an eval output (``logs/<exp>.out.0``),
re-run a single forward pass over prompt + trace and, at each token inside the
fact, compare the model's unconstrained next-token distribution with the set
of tokens the trie allows at that point.

Per token we record:
  mass      sum of the model's probability over the tokens the trie allows
            (1 - mass is the probability the constraint throws away)
  top1_ok   whether the model's unconstrained argmax is allowed
  logp      model log-probability of the token actually generated
  n_allowed number of allowed continuations
  segment   0 subject, 1 relation, 2 object

The trace is re-tokenized the way generation produced it: free text with the
tokenizer, each fact body with the trie tokenization (``" <S> <r> <O> ."``),
the end-of-fact marker with the eot used at eval.  Sentinel objects are forced
by the processor and are skipped.  Count calls are treated as free text.

Usage:
  python utils/trie_mass.py --config configs/q3_kqa_qwen3_4b_mixv3ep1.json \
      --out logs/trie_mass/q3_kqa_qwen3_4b_mixv3ep1.jsonl
"""
import json
import math
import os
import re
import sys

import click
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import refactx  # noqa: E402
from refactx.fact_format import AngleFormat, SENTINEL_WORDS  # noqa: E402

FACT_RE = re.compile(r"<fact>(.*?)</fact>\n?", re.S)


def load_index(cfg, tokenizer):
    index = refactx.load_index(cfg["index_path"], tokenizer=tokenizer)
    index.set_tokenizer(tokenizer)
    if cfg.get("index_rules"):
        from refactx.rules import build_rules_index
        rc = cfg["index_rules"]
        index = build_rules_index(index, rc["triples"], rc["rules"], tokenizer,
                                  fact_format=cfg.get("fact_format", "angle"))
    return index


def allowed_tokens(index, prefix):
    try:
        possible, _ = index.next_tokens(list(prefix))
    except Exception:
        return set()
    return set(possible.keys())


def build_ids(tokenizer, prompt, trace, eot):
    """Token ids for prompt + trace, plus the fact spans as (start, body_ids, text)."""
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    ids = enc(prompt)
    facts = []
    pos = 0
    for m in FACT_RE.finditer(trace):
        ids += enc(trace[pos:m.start()] + "<fact>")
        body = m.group(1).rstrip()
        if not body.endswith("."):
            pos = m.start()  # truncated fact: stop here
            break
        body_ids = enc(body)
        facts.append((len(ids), body_ids, body))
        ids += body_ids
        ids += enc(eot)
        pos = m.end()
    ids += enc(trace[pos:])
    return ids, facts


@click.command()
@click.option("--config", required=True, help="Eval config (model, adapter, index).")
@click.option("--eval-out", default=None, help="Eval output; default logs/<experiment_name>.out.0")
@click.option("--out", required=True)
@click.option("--n", default=None, type=int)
@click.option("--eot", default=None, help="End-of-fact marker used at eval (default: config fact_eot or '</fact>\\n').")
def main(config, eval_out, out, n, eot):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.load(open(config))
    eval_out = eval_out or os.path.join(cfg.get("log_dir", "logs"), cfg["experiment_name"] + ".out.0")
    eot = eot or cfg.get("fact_eot", "</fact>\n")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    index = load_index(cfg, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.float16, device_map="cuda")
    if cfg.get("adapter_path"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg["adapter_path"])
    model.eval()

    rows = [json.loads(line) for line in open(eval_out).read().splitlines()[1:] if line.strip()]
    rows = [r for r in rows if "prompt" in r and "full_prediction" in r]
    if n:
        rows = rows[:n]

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fout:
        for qi, r in enumerate(rows):
            ids, facts = build_ids(tokenizer, r["prompt"], r["full_prediction"], eot)
            if not facts:
                fout.write(json.dumps({"q": qi, "correct": _correct(r), "facts": []}) + "\n")
                continue
            with torch.no_grad():
                logits = model(torch.tensor([ids], device=model.device)).logits[0].float()
            logprobs = torch.log_softmax(logits, dim=-1)
            fact_rows = []
            for fi, (start, body_ids, body) in enumerate(facts):
                sentinel = SENTINEL_WORDS in body
                toks = []
                for j, tid in enumerate(body_ids):
                    prefix_text = tokenizer.decode(body_ids[:j])
                    allowed = allowed_tokens(index, body_ids[:j])
                    if tid not in allowed:
                        break  # forced by the processor (sentinel), not chosen by the model
                    lp = logprobs[start + j - 1]
                    if allowed:
                        al = torch.tensor(sorted(allowed), device=lp.device)
                        mass = float(torch.logsumexp(lp[al], 0).exp())
                    else:
                        mass = float("nan")
                    top1 = int(lp.argmax())
                    toks.append({
                        "tok": tokenizer.decode([tid]),
                        "seg": min(AngleFormat.structure(prefix_text)[0], 2),
                        "mass": mass,
                        "top1_ok": top1 in allowed,
                        "top1": tokenizer.decode([top1]),
                        "logp": float(lp[tid]),
                        "n_allowed": len(allowed),
                        "in_trie": tid in allowed,
                    })
                fact_rows.append({"i": fi, "fact": body, "sentinel": sentinel, "tokens": toks,
                                  "log_mass": sum(math.log(max(t["mass"], 1e-12)) for t in toks
                                                  if t["mass"] == t["mass"])})
            fout.write(json.dumps({"q": qi, "correct": _correct(r), "facts": fact_rows}) + "\n")
            fout.flush()
            print(f"{qi + 1}/{len(rows)}", end="\r", flush=True)
    print()


def _correct(r):
    ev = r.get("evaluation") or {}
    for k in ("exact_match", "correct", "em", "is_correct"):
        if k in ev:
            return ev[k]
    return ev


if __name__ == "__main__":
    main()
