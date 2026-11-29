"""Per-request latency of the released Dispatcher, plus a check that it reproduces the benchmark.

Each test row becomes one `Dispatcher.dispatch(request, tools)` call, one at a time, exactly as a
host would make it (no batching). The tools are the row's candidates, so the prompt is the same one
the benchmark used, and the outputs can be scored and compared with a benchmark run.

Reported: wall-clock seconds per request (P50 / P90 / P99 / mean), generated and prompt tokens,
generation speed (generated tokens / second), strict accuracy, and, with --reference, how many raw
outputs are identical to the benchmark run's. Time to first token is not reported: the host can act
only on the complete JSON, so the time to the last token is what a user waits for.

    python -m src.evals.latency --test data/public_eval/public_test.jsonl \\
        --model Qwen/Qwen3-1.7B --adapter /path/to/adapter --out latency.json \\
        --reference data/eval/runs/<run>/public_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from mcp_dispatch import Dispatcher
from src.evals.metrics import candidates_from_prompt, score_row
from src.evals.runner import read_rows, sha256_file


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(times: list[float], gen: list[int], prompt: list[int]) -> dict[str, Any]:
    return {"requests": len(times),
            "seconds": {"p50": round(percentile(times, .5), 4), "p90": round(percentile(times, .9), 4),
                        "p99": round(percentile(times, .99), 4), "mean": round(statistics.mean(times), 4)},
            "gen_tokens_median": statistics.median(gen), "prompt_tokens_median": statistics.median(prompt),
            "gen_tokens_per_second": round(sum(gen) / sum(times), 1)}


def hardware() -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version(), "machine": platform.machine(),
                           "processor": platform.processor() or platform.platform()}
    for pkg in ("torch", "transformers", "peft", "vllm"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
        elif torch.backends.mps.is_available():
            env["gpu"] = "Apple MPS"
    except ImportError:
        pass
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    ap.add_argument("--device", default=None, help="transformers only: cuda | mps | cpu (default: best)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=3, help="untimed requests first (loading, compilation)")
    ap.add_argument("--reference", type=Path, default=None, help="benchmark outputs for the same test file")
    args = ap.parse_args(argv)

    rows = read_rows(args.test)[: args.limit]
    t0 = time.perf_counter()
    d = Dispatcher.from_pretrained(args.model, adapter=args.adapter, revision=args.revision,
                                   backend=args.backend, device=args.device)
    load_s = time.perf_counter() - t0
    for r in rows[: args.warmup]:
        d.dispatch(r["query"], candidates_from_prompt(r["messages"][1]["content"]), compacted=True)

    times, gen, prompt, correct, raws = [], [], [], 0, {}
    for i, r in enumerate(rows, 1):
        res = d.dispatch(r["query"], candidates_from_prompt(r["messages"][1]["content"]), compacted=True)
        times.append(res.seconds)
        gen.append(res.gen_tokens)
        prompt.append(res.prompt_tokens)
        correct += score_row(r, res.raw).correct
        raws[r["id"]] = res.raw
        if i % 25 == 0:
            print(f"{i}/{len(rows)}  p50 so far {percentile(times, .5):.3f} s", flush=True)

    report: dict[str, Any] = {"test": str(args.test), "test_sha256": sha256_file(args.test),
                              "model": args.model, "adapter": args.adapter, "backend": args.backend,
                              "device": args.device, "hardware": hardware(), "load_seconds": round(load_s, 1),
                              **summarize(times, gen, prompt),
                              "strict_accuracy": round(correct / len(rows), 4)}
    if args.reference:
        ref = {x["id"]: x["raw"] for x in read_rows(args.reference)}
        same = [raws[i].strip() == ref[i].strip() for i in raws if i in ref]
        report["identical_to_reference"] = {"rows": len(same), "identical": sum(same)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
