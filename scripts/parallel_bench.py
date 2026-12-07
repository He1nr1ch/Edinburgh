"""How much more a node writes when Ollama serves several calls at once.

Sends the same analyst-sized call (about 6k tokens in, up to 1,300 out) to this
machine's plain Ollama, first one at a time, then N at once, and prints each
level's total output rate. Run it after restarting Ollama with
OLLAMA_NUM_PARALLEL set; with the default of 1, the calls simply queue and the
total stays flat.

    .venv/bin/python scripts/parallel_bench.py --levels 1 2 3

Live sweep calls reaching the same GPU through PAIR make the numbers
conservative, not inflated.

A level by default is a fixed batch timed to its last call, which is the right
measure for one machine. Through PAIR's proxy it understates a cluster: one
call sent to a slow node sets the time for the whole batch. For a cluster, use
--sustain, which keeps N workers calling without a pause and measures the
output rate over a steady stretch, the way the sweep loads it:

    python3 scripts/parallel_bench.py --levels 8 --sustain 300
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import time
import urllib.request

FILLER = (
    "Quarterly revenue rose on stronger services demand while hardware margins narrowed; "
    "management reiterated full-year guidance and flagged currency headwinds in Europe. "
)


def prompt(seed: int) -> str:
    random.seed(seed)
    body = "".join(f"[{i}] {FILLER}" for i in range(260))   # about 6k tokens
    return (
        f"Report #{seed}-{random.random():.6f}. Read the notes below and write a detailed analyst "
        "report of at least 900 words on the company's outlook, risks and a trading view.\n\n" + body
    )


def call(url: str, model: str, seed: int, num_ctx: int, max_out: int) -> dict:
    payload = {
        "model": model, "stream": False, "think": False,
        "messages": [{"role": "user", "content": prompt(seed)}],
        "options": {"num_ctx": num_ctx, "num_predict": max_out, "temperature": 0.7},
    }
    req = urllib.request.Request(f"{url}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as resp:
        r = json.load(resp)
    return {"out": r.get("eval_count", 0), "in": r.get("prompt_eval_count", 0),
            "gen_s": r.get("eval_duration", 0) / 1e9, "wall": time.monotonic() - t0}


def level(url: str, model: str, n: int, rounds: int, num_ctx: int, max_out: int) -> None:
    seeds = [random.randrange(10**9) for _ in range(n * rounds)]
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(n) as pool:
        results = list(pool.map(lambda s: call(url, model, s, num_ctx, max_out), seeds))
    wall = time.monotonic() - t0
    out = sum(r["out"] for r in results)
    per_call = sum(r["out"] / r["gen_s"] for r in results if r["gen_s"]) / len(results)
    print(f"{n} at once: {len(results)} calls, {out} tokens out in {wall:.0f} s -> "
          f"{out / wall:.0f} tok/s total, {per_call:.0f} tok/s per call, "
          f"{sum(r['wall'] for r in results) / len(results):.0f} s per call", flush=True)


def sustained(url: str, model: str, n: int, seconds: float, warmup: float,
              num_ctx: int, max_out: int) -> None:
    """N workers call without a pause; the rate is measured after the warm-up.

    A call's tokens count toward the measured stretch in proportion to how much
    of the call fell inside it, so a long call on a slow node that straddles
    either edge is neither dropped nor counted whole.
    """
    start = time.monotonic()
    lo, hi = start + warmup, start + warmup + seconds

    def worker(_: int) -> list[tuple[float, float, int]]:
        done = []
        while time.monotonic() < hi:
            t0 = time.monotonic()
            r = call(url, model, random.randrange(10**9), num_ctx, max_out)
            done.append((t0, time.monotonic(), r["out"]))
        return done

    with cf.ThreadPoolExecutor(n) as pool:
        calls = [c for per_worker in pool.map(worker, range(n)) for c in per_worker]
    out = sum(tokens * max(0.0, min(t1, hi) - max(t0, lo)) / (t1 - t0) for t0, t1, tokens in calls)
    inside = [t1 - t0 for t0, t1, _ in calls if t1 > lo and t0 < hi]
    print(f"{n} at once, sustained {seconds:.0f} s after {warmup:.0f} s warm-up: "
          f"{out / seconds:.0f} tok/s total, {len(inside)} calls, "
          f"{sum(inside) / len(inside):.0f} s per call, longest {max(inside):.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen3.8:27b")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--rounds", type=int, default=2, help="calls per slot at each level")
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--max-out", type=int, default=1300)
    ap.add_argument("--sustain", type=float, default=0,
                    help="seconds of steady load to measure per level, instead of a fixed batch")
    ap.add_argument("--warmup", type=float, default=60,
                    help="seconds of load before the measured stretch (with --sustain)")
    a = ap.parse_args()
    call(a.url, a.model, 0, a.num_ctx, 16)   # load the model at this context first
    for n in a.levels:
        if a.sustain:
            sustained(a.url, a.model, n, a.sustain, a.warmup, a.num_ctx, a.max_out)
        else:
            level(a.url, a.model, n, a.rounds, a.num_ctx, a.max_out)


if __name__ == "__main__":
    main()
