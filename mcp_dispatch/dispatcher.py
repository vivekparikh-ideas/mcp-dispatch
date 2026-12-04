"""Dispatcher: a request + a shortlist of MCP tools -> one guarded tool call, clarification or "no tool".

    from mcp_dispatch import Dispatcher

    dispatcher = Dispatcher.from_pretrained()            # merged weights from Hugging Face
    result = dispatcher.dispatch("What's the weather in Porto?", tools)
    if result.kind == "tool_call":
        await session.call_tool(result.tool, result.arguments)   # the host runs the call
    elif result.kind == "needs_clarification":
        ask_user(result.missing)
    elif result.kind == "no_tool":
        ...                                                # answer without a tool, or hand off
    else:                                                  # result.action == "reject"
        ...                                                # never run anything; hand off

Design (one model call, everything else deterministic):
  1. Tools come from the caller's tool search, best first. More than MAX_TOOLS are cut to the first
     MAX_TOOLS; then tools are dropped from the bottom until the prompt fits INPUT_TOKEN_BUDGET.
     If not even the first tool fits, ToolTooLargeError: a truncated schema would be a silent error.
  2. Each tool is trimmed and cleaned exactly as at training time (src.prompt.student.compact_tool),
     and the prompt is rendered by the same function the model was trained and benchmarked with.
  3. Greedy decoding, at most max_new_tokens.
  4. Every output goes through the serve-time guard (src.validator.guard): pass, clarify, or
     reject. A rejected output is never repaired. The guard checks the ORIGINAL schemas of the
     tools the model was shown (trimming drops some constraints, e.g. a `pattern` next to a
     `format`); tools outside the shown list are never valid choices.

mcp-dispatch never runs a tool. It writes the call; the host decides whether to run it, and should
put destructive or outward-facing tools behind a confirmation step.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from src.prompt.student import (
    GENERATION_PREFIX,
    INPUT_TOKEN_BUDGET,
    STUDENT_MODEL,
    STUDENT_SYSTEM_PROMPT,
    compact_tool,
    render_prompt,
    render_user_turn,
)
from src.validator.guard import guard

DEFAULT_MODEL = "vivekparikh-ideas/mcp-dispatch-qwen3-1.7b"     # merged 16-bit weights
MAX_TOOLS = 5

# (prompt text) -> (generated text, generated token count, finish reason: "stop" | "length")
Generate = Callable[[str], tuple[str, int, str]]
CountTokens = Callable[[str], int]


class ToolTooLargeError(ValueError):
    """Not even the first tool fits the input budget together with the request."""


@dataclass
class Result:
    """What the host may act on. `action` is the guard's verdict; `kind` is None when rejected."""

    action: Literal["pass", "clarify", "reject"]
    kind: Literal["tool_call", "needs_clarification", "no_tool"] | None
    output: dict[str, Any] | None              # the protocol JSON, parsed; None when rejected
    raw: str                                   # the model's text, before the guard
    tools_shown: list[str]                     # names of the tools that fit the budget, in order
    errors: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    gen_tokens: int = 0
    finish: str = ""
    seconds: float = 0.0

    @property
    def tool(self) -> str | None:
        """The tool to call (tool_call) or that needs arguments (needs_clarification)."""
        if self.kind == "tool_call":
            return self.output["params"]["name"]
        if self.kind == "needs_clarification":
            return self.output["needs_clarification"]["tool"]
        return None

    @property
    def arguments(self) -> dict[str, Any] | None:
        return self.output["params"]["arguments"] if self.kind == "tool_call" else None

    @property
    def missing(self) -> list[str] | None:
        return self.output["needs_clarification"]["missing"] if self.kind == "needs_clarification" else None


def as_tool_dict(tool: Any) -> dict[str, Any]:
    """MCP tool dict, an `mcp.types.Tool` (or any pydantic model), or an Anthropic-style dict with
    `input_schema` -> {"name", "description", "inputSchema"}."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump(by_alias=True, exclude_none=True)
    if not isinstance(tool, dict) or not tool.get("name"):
        raise TypeError(f"not an MCP tool: {tool!r:.80}")
    schema = tool.get("inputSchema", tool.get("input_schema")) or {"type": "object"}
    return {"name": tool["name"], "description": tool.get("description") or "", "inputSchema": schema}


class Dispatcher:
    def __init__(self, generate: Generate, count_tokens: CountTokens, *,
                 budget: int = INPUT_TOKEN_BUDGET, max_tools: int = MAX_TOOLS):
        self._generate = generate
        self._count = count_tokens
        self.budget = budget
        self.max_tools = max_tools

    # ---------------- building the prompt ----------------

    def prompt_tokens(self, tools: list[dict[str, Any]], request: str) -> int:
        """Budgeted tokens: system + user turn + chat template (GENERATION_PREFIX not counted)."""
        full = render_prompt(STUDENT_SYSTEM_PROMPT, render_user_turn(tools, request))
        return self._count(full.removesuffix(GENERATION_PREFIX))

    def fit(self, request: str, tools: Sequence[Any], *, compacted: bool = False) -> list[dict[str, Any]]:
        """The compacted tools the model will see: first max_tools, then trimmed to the budget.
        `compacted=True`: the tools are already in prompt form (e.g. parsed from a stored benchmark
        prompt), so they are used as they are; trimming twice is not a no-op ("…" becomes "...")."""
        return self._fit(request, tools, compacted=compacted)[0]

    def _fit(self, request: str, tools: Sequence[Any], *,
             compacted: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(compacted tools shown to the model, their original tools, same order). Trimming drops
        constraints the guard must still check (a `pattern` next to a `format`, long patterns in the
        strict tier), so the guard validates against the originals of the shown tools only."""
        originals = [as_tool_dict(t) for t in tools]
        compact = originals if compacted else [compact_tool(t) for t in originals]
        names = [t["name"] for t in compact]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tool names in the shortlist: {names}")
        shown = compact[: self.max_tools]
        while shown and self.prompt_tokens(shown, request) > self.budget:
            shown.pop()
        if compact and not shown:
            raise ToolTooLargeError(f"tool {names[0]!r} plus the request exceeds {self.budget} tokens")
        return shown, originals[: len(shown)]

    # ---------------- dispatch ----------------

    def dispatch(self, request: str, tools: Sequence[Any], *, compacted: bool = False) -> Result:
        """One request + its shortlist (best first) -> a guarded Result. An empty shortlist is valid:
        the model can then only answer {"tool":null}. `compacted`: see `fit`."""
        start = time.perf_counter()
        shown, originals = self._fit(request, tools, compacted=compacted)
        prompt = render_prompt(STUDENT_SYSTEM_PROMPT, render_user_turn(shown, request))
        raw, n_gen, finish = self._generate(prompt)
        g = guard(raw, originals)        # full schemas, but only of the tools the model was shown
        return Result(action=g.action, kind=g.kind, output=json.loads(g.output) if g.output else None,
                      raw=raw, tools_shown=[t["name"] for t in shown], errors=g.errors,
                      prompt_tokens=self.prompt_tokens(shown, request), gen_tokens=n_gen, finish=finish,
                      seconds=time.perf_counter() - start)

    # ---------------- loading ----------------

    @classmethod
    def from_pretrained(cls, model: str = DEFAULT_MODEL, *, adapter: str | None = None,
                        revision: str | None = None,
                        backend: Literal["transformers", "vllm"] = "transformers",
                        device: str | None = None, max_new_tokens: int = 256, **kwargs: Any) -> Dispatcher:
        """Load merged weights (`model`), or the base model plus a LoRA `adapter`:
        `Dispatcher.from_pretrained("Qwen/Qwen3-1.7B",
                                    adapter="vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-lora")`."""
        if adapter and model == DEFAULT_MODEL:
            model = STUDENT_MODEL
        make = {"transformers": _transformers, "vllm": _vllm}[backend]
        generate, count = make(model, adapter=adapter, revision=revision, device=device,
                               max_new_tokens=max_new_tokens)
        return cls(generate, count, **kwargs)


# ---------------- backends (imported only when used) ----------------

def _transformers(model: str, *, adapter: str | None, revision: str | None, device: str | None,
                  max_new_tokens: int) -> tuple[Generate, CountTokens]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    # float16 on GPUs matches the benchmark; CPUs run float32 (float16 matmuls are slow or missing).
    dtype = torch.float32 if device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(model, revision=revision)    # an adapter folder may lack one
    lm = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        lm = PeftModel.from_pretrained(lm, adapter).merge_and_unload()
    lm.eval()
    eos = lm.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def generate(prompt: str) -> tuple[str, int, str]:
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = lm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                              top_p=None, top_k=None, pad_token_id=tok.pad_token_id or next(iter(eos)))
        seq = out[0, ids["input_ids"].shape[1]:].tolist()
        n = next((i for i, t in enumerate(seq) if t in eos), len(seq))
        return tok.decode(seq[:n], skip_special_tokens=True), n, "stop" if n < len(seq) else "length"

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    return generate, count


def _vllm(model: str, *, adapter: str | None, revision: str | None, device: str | None,
          max_new_tokens: int) -> tuple[Generate, CountTokens]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=model, revision=revision, dtype="float16", seed=0, max_model_len=2048,
              enable_lora=bool(adapter), max_lora_rank=64)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    lora = LoRARequest("adapter", 1, adapter) if adapter else None

    def generate(prompt: str) -> tuple[str, int, str]:
        o = llm.generate([prompt], params, lora_request=lora, use_tqdm=False)[0].outputs[0]
        return o.text, len(o.token_ids), "length" if o.finish_reason == "length" else "stop"

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return generate, count
