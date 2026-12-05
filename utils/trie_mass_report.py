"""Summarise utils/trie_mass.py output: where and how much the trie overrides the model.

  python utils/trie_mass_report.py logs/trie_mass/<exp>.jsonl [--threshold 0.1]
"""
import json
import math
import statistics as st
import sys

import click

SEG = ["subject", "relation", "object"]


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  n/a"


@click.command()
@click.argument("paths", nargs=-1, required=True)
@click.option("--threshold", default=0.1, help="A token is 'forced' if the trie keeps less than this mass.")
@click.option("--examples", default=0)
def main(paths, threshold, examples):
    for path in paths:
        rows = [json.loads(line) for line in open(path)]
        print(f"\n=== {path}  ({len(rows)} questions)")
        seg_tok = {s: [] for s in range(3)}
        facts = []
        for r in rows:
            for f in r["facts"]:
                toks = [t for t in f["tokens"] if t["mass"] == t["mass"]]
                for t in toks:
                    seg_tok[t["seg"]].append(t)
                if toks:
                    facts.append((r, f, toks))

        print("per segment (tokens with a choice: n_allowed > 1 | all tokens)")
        print(f"{'':10s} {'tokens':>7s} {'mean mass':>10s} {'top1 ok':>8s} {'forced':>8s}   {'choice tok':>10s} {'mass':>6s} {'top1 ok':>8s}")
        for s in range(3):
            ts = seg_tok[s]
            ch = [t for t in ts if t["n_allowed"] > 1]
            if not ts:
                continue
            print(f"{SEG[s]:10s} {len(ts):7d} {st.mean(t['mass'] for t in ts):10.3f} "
                  f"{pct(sum(t['top1_ok'] for t in ts), len(ts)):>8s} "
                  f"{pct(sum(t['mass'] < threshold for t in ts), len(ts)):>8s}   "
                  f"{len(ch):10d} {st.mean(t['mass'] for t in ch) if ch else float('nan'):6.3f} "
                  f"{pct(sum(t['top1_ok'] for t in ch), len(ch)):>8s}")

        # fact level
        def forced(toks):
            return any(t["mass"] < threshold for t in toks)

        def first_forced_seg(toks):
            for t in toks:
                if t["mass"] < threshold:
                    return SEG[t["seg"]]
            return None

        nf = len(facts)
        nforced = sum(forced(t) for _, _, t in facts)
        print(f"\nfacts: {nf}, with a forced token (mass < {threshold}): {nforced} ({pct(nforced, nf).strip()})")
        segc = {}
        for _, _, t in facts:
            s = first_forced_seg(t)
            if s:
                segc[s] = segc.get(s, 0) + 1
        print("  first forced token in:", {k: segc.get(k, 0) for k in SEG})
        lm = [sum(math.log(max(t["mass"], 1e-12)) for t in toks) for _, _, toks in facts]
        print(f"  log P(stay in trie) per fact: median {st.median(lm):.2f}, "
              f"P(stay) mean {st.mean(math.exp(x) for x in lm):.3f}")

        # question level
        def correct(r):
            c = r["correct"]
            return bool(c.get("correct")) if isinstance(c, dict) else bool(c)

        with_f = [r for r in rows if r["facts"]]

        def sr_forced(f):
            return any(t["mass"] < threshold for t in f["tokens"] if t["mass"] == t["mass"] and t["seg"] < 2)

        groups = {
            "S/R forced in fact 1": [r for r in with_f if sr_forced(r["facts"][0])],
            "S/R clean in fact 1": [r for r in with_f if not sr_forced(r["facts"][0])],
            "S/R forced anywhere": [r for r in with_f if any(sr_forced(f) for f in r["facts"])],
            "S/R never forced": [r for r in with_f if not any(sr_forced(f) for f in r["facts"])],
            "first fact forced": [r for r in with_f if forced([t for t in r["facts"][0]["tokens"] if t["mass"] == t["mass"]])],
            "first fact clean": [r for r in with_f if not forced([t for t in r["facts"][0]["tokens"] if t["mass"] == t["mass"]])],
            "any fact forced": [r for r in with_f if any(forced([t for t in f["tokens"] if t["mass"] == t["mass"]]) for f in r["facts"])],
            "no fact forced": [r for r in with_f if not any(forced([t for t in f["tokens"] if t["mass"] == t["mass"]]) for f in r["facts"])],
        }
        print("\naccuracy by group")
        for k, g in groups.items():
            print(f"  {k:20s} n={len(g):4d}  acc {pct(sum(correct(r) for r in g), len(g))}")
        print(f"  {'all':20s} n={len(rows):4d}  acc {pct(sum(correct(r) for r in rows), len(rows))}")

        if examples:
            print("\nforced facts (lowest-mass token shown):")
            shown = 0
            for r, f, toks in facts:
                if forced(toks):
                    t = min(toks, key=lambda x: x["mass"])
                    print(f"  [{'OK ' if correct(r) else 'ERR'}] {f['fact'][:110]}\n"
                          f"        at {t['tok']!r} ({SEG[t['seg']]}) mass {t['mass']:.3f}, "
                          f"model wanted {t['top1']!r}, allowed {t['n_allowed']}")
                    shown += 1
                    if shown >= examples:
                        break


if __name__ == "__main__":
    main()
