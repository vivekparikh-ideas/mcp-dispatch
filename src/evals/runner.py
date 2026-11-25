"""Eval runner: send every eval prompt to a model, save the raw output. Scoring is separate (score.py).

The prompt is the row's stored system + user messages, rendered with the model's own chat template
(the same prompt the student is trained and served with: Qwen3 ChatML, non-thinking mode).
Decoding is greedy, so a run is repeatable. Base model and fine-tuned model go through the same
code; only --adapter differs.

Output: one JSONL line per row {id, raw, gen_tokens, finish}, appended in batches, so a stopped run
(e.g. a Colab disconnect) resumes where it left off. A sidecar <out>.meta.json records the model,
adapter, backend, dtype, GPU, library versions and the test file's sha256; a resume with different
settings is refused, so one output file is always one configuration.

    python -m src.evals.runner --test data/eval/test_unseen.jsonl \\
        --out data/eval/runs/base-1.7b/test_unseen.jsonl --model Qwen/Qwen3-1.7B
    # fine-tuned:  ... --adapter /path/to/lora --out data/eval/runs/ft-1.7b/test_unseen.jsonl

Backends: vllm (fast, batched; default) or transformers (+ peft for adapters). Both are imported
only when used; neither is in requirements.txt (they belong to the GPU environment).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

from src.prompt.student import STUDENT_MODEL, STUDENT_SYSTEM_PROMPT, render_prompt

# (prompts) -> [(text, generated token count, finish reason)]
Generate = Callable[[list[str]], list[tuple[str, int, str]]]
SETTINGS_KEYS = ("model", "revision", "adapter", "backend", "dtype", "max_new_tokens", "test_sha256")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_chatml(messages: list[dict[str, str]]) -> str:
    """What the prompt must look like: src.prompt.student.render_prompt (Qwen3, non-thinking)."""
    return render_prompt(messages[0]["content"], messages[1]["content"])


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def done_ids(out: Path) -> set[str]:
    if not out.exists():
        return set()
    ids = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):   # a line cut off by a disconnect: rerun that row
            continue
    return ids


# ---------------- backends ----------------

def vllm_backend(args: argparse.Namespace) -> tuple[Generate, Callable[[list[dict]], str]]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=args.model, revision=args.revision, dtype=args.dtype, seed=0,
              max_model_len=args.max_model_len, enable_lora=bool(args.adapter),
              max_lora_rank=args.max_lora_rank, gpu_memory_utilization=args.gpu_memory_utilization)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None

    def generate(prompts: list[str]) -> list[tuple[str, int, str]]:
        outs = llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason or "")
                for o in outs]

    def render(messages: list[dict]) -> str:
        # enable_thinking=False: non-thinking mode (ignored by templates without it, which then
        # fail the template check instead of silently measuring a different prompt)
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    return generate, render


def transformers_backend(args: argparse.Namespace) -> tuple[Generate, Callable[[list[dict]], str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok.padding_side = "left"
    dtype = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype,
                                                 device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def generate(prompts: list[str]) -> list[tuple[str, int, str]]:
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=pad)
        out = []
        eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,
                                                                      list)
                  else [model.generation_config.eos_token_id])
        for seq in gen[:, enc["input_ids"].shape[1]:].tolist():
            n = next((i for i, t in enumerate(seq) if t in eos or t == pad), len(seq))
            finish = "stop" if n < len(seq) else "length"
            out.append((tok.decode(seq[:n], skip_special_tokens=True), n, finish))
        return out

    def render(messages: list[dict]) -> str:
        # enable_thinking=False: non-thinking mode (ignored by templates without it, which then
        # fail the template check instead of silently measuring a different prompt)
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    return generate, render


BACKENDS = {"vllm": vllm_backend, "transformers": transformers_backend}


# ---------------- run ----------------

def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version()}
    for pkg in ("torch", "vllm", "transformers", "peft"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except ImportError:
        pass
    return env


def check_dtype(dtype: str) -> None:
    """bfloat16 needs compute capability 8.0+ (L4, A100). torch.cuda.is_bf16_supported() is True on
    a T4 through emulation, but vLLM then fails deep in engine start-up; stop early and say why."""
    try:
        import torch
    except ImportError:
        return
    if dtype == "bfloat16" and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
        raise SystemExit(f"{torch.cuda.get_device_name(0)} has no native bfloat16: use --dtype float16")


def check_meta(meta_path: Path, settings: dict[str, Any], resuming: bool) -> None:
    if meta_path.exists() and resuming:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), settings[k]) for k in SETTINGS_KEYS if old.get(k) != settings[k]}
        if diff:
            raise SystemExit(f"{meta_path} was written with different settings {diff}; "
                             "use a new --out for a new configuration")


def run(rows: list[dict[str, Any]], out: Path, generate: Generate, render: Callable[[list[dict]], str],
        batch_size: int = 64, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Generates for every row not yet in `out`. Returns stats. Backend-agnostic (tests use a fake)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    todo = [r for r in rows if r["id"] not in done]
    # The chat template must produce exactly the ChatML the data was built for; a mismatch (other
    # tokenizer, other template) would make the benchmark measure the wrong prompt.
    mismatched = sum(render(r["messages"][:2]) != expected_chatml(r["messages"]) for r in rows[:20])
    if mismatched:
        raise SystemExit(f"chat template output differs from the expected ChatML in {mismatched}/20 rows")
    stale = sum(r["messages"][0]["content"] != STUDENT_SYSTEM_PROMPT for r in rows)
    if stale:
        log(f"warning: {stale} rows were built with a different system prompt than src.prompt.student")
    log(f"{len(done)} already done, {len(todo)} to run")
    started, n_done = time.monotonic(), 0
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        results = generate([render(r["messages"][:2]) for r in batch])
        with open(out, "a", encoding="utf-8") as f:
            for r, (text, n_tok, finish) in zip(batch, results, strict=True):
                f.write(json.dumps({"id": r["id"], "raw": text, "gen_tokens": n_tok, "finish": finish},
                                   ensure_ascii=False) + "\n")
        n_done += len(batch)
        rate = n_done / max(1e-9, time.monotonic() - started)
        log(f"  {len(done) + n_done}/{len(rows)}  ({rate:.1f} rows/s)")
    return {"rows": len(rows), "generated": n_done, "seconds": round(time.monotonic() - started, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=STUDENT_MODEL)
    ap.add_argument("--revision", default=None, help="Hugging Face commit to pin (recommended)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (fine-tuned run)")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="vllm")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto",
                    help="use the same value for base and fine-tuned runs (T4 has no bfloat16)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test)")
    args = ap.parse_args(argv)

    rows = read_rows(args.test)[: args.limit]
    settings = {"model": args.model, "revision": args.revision, "adapter": args.adapter,
                "backend": args.backend, "dtype": args.dtype, "max_new_tokens": args.max_new_tokens,
                "test_sha256": sha256_file(args.test)}
    meta_path = args.out.with_suffix(".meta.json")
    check_meta(meta_path, settings, resuming=args.out.exists())
    check_dtype(args.dtype)
    generate, render = BACKENDS[args.backend](args)
    stats = run(rows, args.out, generate, render, args.batch_size)
    meta = {**settings, "test": str(args.test), "limit": args.limit, "decoding": "greedy",
            "environment": environment(), "last_run": stats,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
