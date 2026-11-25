"""Summarise decoding throughput from eval output files (*.out.0).

Reports generated tokens per second of generation time (model loading and
dataset setup excluded), using the per-question generation_seconds field.
For beam search, the returned sequence is counted once; the approximate
beam-token rate multiplies by num_beams.

Usage: python scripts/bench_tokens_per_sec.py logs/bench_*.out.0
"""
import json
import sys

for path in sys.argv[1:]:
    rows, beams, tok, secs = 0, None, 0, 0.0
    cfg_beams = None
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if "num_beams" in d and "evaluation" not in d and "input_sample" not in d:
            cfg_beams = d.get("num_beams")
            continue
        if "generation_seconds" in d:
            rows += 1
            tok += d.get("new_tokens_generated", 0)
            secs += d["generation_seconds"]
    if rows == 0:
        print(f"{path}: no timed rows")
        continue
    b = cfg_beams or 1
    print(f"{path}: n={rows} returned_tokens={tok} gen_seconds={secs:.1f} "
          f"returned_tok/s={tok / secs:.1f} approx_beam_tok/s={tok * b / secs:.1f} beams={b}")
