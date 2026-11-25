"""Run several eval configs in parallel, several processes per GPU.

Constrained decoding is mostly CPU-bound (Python trie logic), so one GPU can
serve several eval processes at once. Each job is pinned to a GPU with
CUDA_VISIBLE_DEVICES; jobs are assigned round-robin.

Usage:
    python scripts/run_evals_parallel.py --gpus 0 1 --per-gpu 3 configs/a.json configs/b.json ...
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import threading
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--per-gpu", type=int, default=2)
    args = ap.parse_args()

    slots = [g for g in args.gpus for _ in range(args.per_gpu)]
    gpu_of_slot = itertools.cycle(range(len(slots)))
    lock = threading.Lock()
    free = list(range(len(slots)))
    failures = []

    def run(cfg: Path, slot: int):
        gpu = slots[slot]
        log = Path("logs") / f"parallel_{cfg.stem}.log"
        t0 = time.time()
        with log.open("w") as fh:
            rc = subprocess.call(
                [sys.executable, "-m", "utils.eval", "--config", str(cfg), "--flush"],
                stdout=fh, stderr=subprocess.STDOUT,
                env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": gpu},
            )
        print(f"{cfg.name}: exit={rc} gpu={gpu} wall={time.time() - t0:.0f}s", flush=True)
        if rc != 0:
            failures.append(cfg.name)
        with lock:
            free.append(slot)

    threads = []
    pending = list(args.configs)
    while pending:
        with lock:
            ready = free.pop(0) if free else None
        if ready is None:
            time.sleep(2)
            continue
        cfg = pending.pop(0)
        t = threading.Thread(target=run, args=(cfg, ready))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
