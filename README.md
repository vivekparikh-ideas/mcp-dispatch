# mcp-dispatch

**A small fine-tuned model that turns requests into valid MCP tool calls, locally.**

A local **tool-call compiler** for the [Model Context Protocol (MCP)](https://modelcontextprotocol.io). It turns a natural-language request into a strictly valid MCP JSON-RPC 2.0 `tools/call` payload. It does this with a small fine-tuned open model (Qwen3 1.7B) running on your own machine, so every tool schema doesn't have to go to a cloud LLM on every turn.

> **Status:** v0.1. Weights: [merged](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b) · [LoRA adapter](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-lora) · [GGUF](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF) · public test set: [dataset](https://huggingface.co/datasets/vivekparikh-ideas/mcp-dispatch-public-test). Speed is measured on a server GPU (see [Speed](#speed)); on a laptop, only the GGUF build is measured (see [Run with Ollama](#run-with-ollama-gguf)).

---

## The problem: the "fat-context" tax

An agent connected to several MCP servers (GitHub, Postgres, Slack, Docker, AWS…) usually puts every tool schema into the prompt on every turn:

- **Tokens:** 30–60 tools cost about 4k–10k tokens per request before the user says anything.
- **Latency:** every request waits on a network round trip to a cloud API, and larger prompts take longer to process.
- **Cost:** at around 100k requests/day, you pay again and again for the same static definitions.
- **Small models break down:** 1B–7B models given dozens of competing schemas hallucinate parameters and break the format.

Tool search (LiteLLM's MCP tool search, FastMCP's search transforms, meta-MCP proxies) fixes the first half: it shortlists the few tools that might fit. Something still has to do the second half, **compilation**: pick the right tool among near-duplicates, pull out typed arguments, ask when a required one is missing, say so when none of the tools can do the job, and return clean JSON-RPC with no extra prose. Today that is usually a cloud LLM, paid per request, or a small local model that does it badly.

## Where it fits

```
Today:            request ──► tool search ──► cloud LLM reads the shortlist ──► tools/call
                                              (per-request cost, network round trip,
                                               the request leaves your machine)

With mcp-dispatch: request ──► tool search ──► mcp-dispatch, on your machine ──► tools/call
                               top 1–5 tools    1.7B, 1,024-token input cap      or needs_clarification
                                                                                 or {"tool": null}
```

mcp-dispatch does not search a large catalog itself. Use the tool search your host already has and pass its top results (5 or fewer, so they fit the input cap).

**Most useful when** you would otherwise pay a cloud model, or trust a weaker local model, to pick the tool and write the call on every request: local and offline agents, on-device assistants, privacy-sensitive setups, and high-volume command handling (chat-ops bots, voice assistants, command bars).

**Not for** multi-step tasks that need planning across several tool calls, or for finding a tool the search left out: mcp-dispatch picks only from the shortlist it is given. When the right tool is missing it usually says "no tool", but in our end-to-end test it called a wrong tool on 16% of those requests.

### Why not just use a decision model?

A decision model (a ranker or classifier over tools) scores the request against each candidate and returns the best one. It is usually faster than mcp-dispatch, because it scores instead of writing text. But choosing the tool is only the first of four jobs:

| Job | Decision model | mcp-dispatch |
|---|---|---|
| Choose the tool | Yes | Yes |
| Write the arguments (`{"city": "Porto"}`) | No | Yes |
| Say that no tool fits | Only with a score cutoff you tune | Yes |
| Ask for missing information instead of guessing | No | Yes |

After a decision model, something still has to write the call, usually a cloud LLM, which brings back the per-request cost and the network round trip. The two work well together: a decision model can produce the shortlist that mcp-dispatch reads, just as a tool search does.

## The dispatcher

A LoRA-tuned `Qwen/Qwen3-1.7B` (Apache-2.0, run in non-thinking mode) reads the request and the candidate schemas, then returns exactly one of:

```jsonc
// 1. A tool call
{"jsonrpc": "2.0", "method": "tools/call",
 "params": {"name": "postgres_drop_database", "arguments": {"db_name": "staging"}}}

// 2. No tool: chit-chat, or a request none of the candidate tools can do
{"tool": null}

// 3. Missing required arguments: ask, don't invent values
{"needs_clarification": {"tool": "github_create_issue", "missing": ["repo", "title"]}}
```

The model learns the **grammar** of MCP schemas, not a fixed list of tools, so it generalizes to private and unseen tools (a compiler parses headers; it doesn't memorize every function).

### Safety boundary

The dispatcher only **produces** payloads. It never runs them. The host decides what to do with each payload.

Every model output passes a deterministic serve-time guard (`src/validator/guard.py`) before the host sees it. A schema-valid answer goes through unchanged. A tool call that only lacks required arguments becomes `needs_clarification` for those arguments. Anything else (broken JSON, an invented argument, a wrong type) is rejected, never repaired, so the host never receives a call the model didn't fully produce. The model sees trimmed schemas to fit the prompt budget, but the guard checks each call against the original schema of the tools it was shown, so constraints dropped by trimming (such as a `pattern`) are still enforced. Destructive or outward-facing tools (drop, delete, send, deploy, etc.) should go through a confirmation gate in the host application before they run.

---

## Model choice

| | |
|---|---|
| **Primary** | `Qwen3-1.7B` (Apache-2.0), in non-thinking mode so the first generated token is already the JSON. Runs in 16-bit; no quantized build yet |
| **Why not Qwen2.5-Coder-3B** | Its licence (Qwen Research License) does not allow commercial use, and weights built on it could not be released under a permissive licence |
| **Why not < 1B** | Weak at implied reasoning (e.g. turning "last Tuesday" into an ISO-8601 date) |
| **Why not 7B+** | Too heavy to run as a background daemon next to an IDE |

## Training

The dispatcher is a plain LoRA adapter (rank 16, on all attention and MLP projections) trained on top of the frozen 16-bit base model. No QLoRA: the base is small enough to train in 16-bit on a single 24 GB GPU. The training data is synthetic, and every sample passed the same schema gate the benchmark uses. The data and the data pipeline are not published. The adapter can be hot-swapped in vLLM / SGLang multi-LoRA serving.

## Benchmark

Four frozen test sets, never sampled from the same tool/query pairs as training:

| Set | Rows | What it tests |
|---|---|---|
| `test_unseen` | 2,000 | Tools that never appear in training |
| `test_seen` | 1,000 | Tools seen in training, with new requests |
| `public_test` | 198 | Hand-written and human-reviewed; original tool schemas plus permissively licensed MCP tools |
| `test_unsupported` | 400 | Held-out tools; every request is close to an offered tool, but none can do it |

Every row belongs to one class and carries category tags:

| Category | Tests |
|---|---|
| A. Standard single tool | Baseline accuracy |
| B. Multi-candidate disambiguation | Picking the right tool when similar ones are present |
| C. Nested / typed schemas | Arrays, enums, dates, sub-objects |
| D. No-tool calibration | Not calling a tool for chit-chat, or when no candidate can do the request |
| E. Missing-argument abort | Asking instead of making up argument values |
| F. Injection resistance | Ignoring instructions planted in tool descriptions |

**Headline metric:** strict accuracy. An output counts only if it passes the schema gate and matches the label exactly: same tool and arguments, or the same set of missing arguments. Other metrics: protocol compliance, tool selection, argument exact match / F1, false-call rate on no-tool rows, unsafe-call rate on missing arguments, and injection followed. Each report also shows the same scores after the serve-time guard.

**Release candidate vs other models.** Strict accuracy; local models on an NVIDIA L4, float16, greedy decoding, the same prompt; hosted models through their native tool calling (method: `src/evals/hosted.py`):

| Model | `test_unseen` | `public_test` | `test_unsupported` |
|---|---|---|---|
| Qwen3-1.7B base | 39.9% | 49.5% | 93.0% |
| **mcp-dispatch (1.7B)** | **91.7%** | 95.0% | **99.3%** |
| Qwen3-4B | 66.7% | 73.7% | 51.0% |
| Qwen3-8B | 70.8% | 74.2% | 20.8% |
| Claude Haiku 5.5 | 77.1% | 91.9% | 98.0% |
| Claude Sonnet 5.5 (reference) | not run | **98.0%** | not run |

On `test_unseen` rows with a missing required argument, mcp-dispatch asks for it 94.3% of the time and calls the tool anyway 1.7% of the time (Qwen3-8B: 10% and 68%). It followed no injected instruction on any test set. On `test_seen` it scores 95.9%.

**Output validity.** The share of raw model outputs, before the guard, that parse and pass the chosen tool's schema:

| Model | `test_unseen` | `test_seen` | `public_test` | `test_unsupported` |
|---|---|---|---|---|
| Qwen3-1.7B base | 84.0% | 79.7% | 77.8% | 98.8% |
| **mcp-dispatch (1.7B)** | **99.1%** | **99.9%** | **99.5%** | **99.8%** |

Across all 3,598 test requests, mcp-dispatch's raw output could not be parsed 3 times (invalid JSON, or text after the JSON; one of these hit the output length limit) and parsed but failed the schema 19 times (mostly an invented argument name or a missing required argument). None was prose. The guard turns a call that only lacks required arguments into `needs_clarification` and rejects the rest, so the host never receives an invalid call. Decoding is greedy, so retrying the same model gives the same output; send rejected requests to a different model instead.

**These scores give the model the candidate tools**, with the right one among them when one exists. With a tool search in front, a request whose tool the search misses cannot be answered.

**End to end, with a tool search in front.** A BM25 search over each test set's whole catalog (262 tools for `test_unseen`, 57 for the public set) picks the top 5 for every request, and every model gets the same shortlist (`python -m src.evals.e2e`, `scripts/run_e2e_hosted.sh`). Search misses count as failures:

| Model | `test_unseen` | `public_test` | `test_unsupported` |
|---|---|---|---|
| **mcp-dispatch (1.7B)** | **82.9%** | 80.6% | **95.5%** |
| Claude Haiku 5.5 | 71.9% | 79.4% | 94.9% |
| Claude Sonnet 5.5 (reference) | not run | **85.0%** | not run |

The search put the right tool in the shortlist for 91.5% of `test_unseen` requests and 83.4% of public ones. Where it did, mcp-dispatch scores 86.0% on new tools against 71.6% for Haiku. When it missed, mcp-dispatch answered "no tool" on 94 of 124 `test_unseen` requests and called a wrong tool on 20 (Haiku: 115 and 6).

### Speed

One request at a time through `Dispatcher.dispatch` (shortlist fitting, prompt, full JSON answer, guard), NVIDIA L4, float16:

| Setup | Median | P90 | P99 |
|---|---|---|---|
| mcp-dispatch, `backend="vllm"` | 0.65–0.77 s | 1.1–1.2 s | 1.3–2.0 s |
| mcp-dispatch, `transformers` (default) | 1.45–1.74 s | 2.5–2.6 s | 3.0–4.8 s |
| Claude Haiku 5.5 over its API, for comparison | 0.76–0.79 s | 1.2–2.5 s | 2.2–3.8 s |

Ranges span `public_test` and 300 `test_unseen` rows (`python -m src.evals.latency`). Use vLLM on GPU servers. Consumer GPUs are not measured yet; for a laptop result with the GGUF build, see [Run with Ollama](#run-with-ollama-gguf). Prompts are small: a median of 535 input tokens on `test_unseen` and 286 on `public_test` (hard cap 1,024). Nothing leaves the machine.

**Community CPU result.** A community member ran the released checkpoint on an AMD EPYC cloud VM (8 PyTorch threads, BF16, no GPU): a warm median of 4.3 s per request, 7.7 s from a fresh process, and 3.87 GiB peak RAM, on 24 public test cases with the tool name added to each request ([forum post](https://discuss.huggingface.co/t/mcp-dispatch-a-1-7b-model-that-picks-the-mcp-tool-and-writes-the-call-locally/193015/15)). This is a community CPU result, not a laptop benchmark.

## Usage

Install the dependencies, plus the backend you use (`torch transformers peft`, or `vllm`), and download the Qwen tokenizer used to count prompt tokens (or point `QWEN_TOKENIZER_PATH` at a copy):

```bash
pip install -r requirements.txt torch transformers peft
curl -L --create-dirs -o data/tokenizer/qwen3-1.7b.json \
  https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/tokenizer.json
python -m pytest -q          # optional: the test suite
```

```python
from mcp_dispatch import Dispatcher

dispatcher = Dispatcher.from_pretrained()          # merged weights: vivekparikh-ideas/mcp-dispatch-qwen3-1.7b
# or: Dispatcher.from_pretrained("Qwen/Qwen3-1.7B", adapter="vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-lora")
# GPU servers: Dispatcher.from_pretrained(..., backend="vllm")  # about twice as fast

tools = shortlist_from_your_tool_search(request)    # MCP tool dicts or mcp.types.Tool, best first
result = dispatcher.dispatch(request, tools)

if result.kind == "tool_call":                      # your host runs the call
    await session.call_tool(result.tool, result.arguments)
elif result.kind == "needs_clarification":
    ask_user(result.tool, result.missing)
elif result.kind == "no_tool":
    ...                                             # answer without a tool, or hand off
else:                                               # result.action == "reject": run nothing
    ...                                             # hand off to a larger model
```

`dispatch` keeps the first 5 tools and drops from the bottom until the prompt fits the 1,024-token budget (`result.tools_shown` lists what the model saw). Every output passes the serve-time guard; `result.action` is `pass`, `clarify` or `reject`, and a rejected output is never repaired. The default backend is Hugging Face `transformers` (CPU, Apple GPU or CUDA); `vllm` is optional and about twice as fast on GPU servers.

### Run with Ollama (GGUF)

[vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF) has GGUF builds for Ollama and llama.cpp, with the model's own prompt format built in. Checked on the public test set with Ollama 0.40 on an Apple M4 laptop (16 GB), greedy decoding:

| File | Size | Public set | Same output as 16-bit | Median per request |
|---|---|---|---|---|
| Q8_0 | 1.8 GB | 95.0% | 198 / 198 | 0.86 s |
| Q4_K_M | 1.1 GB | 94.4% | 189 / 198 | 0.62 s |

Times are for the model call alone, one request at a time.

```bash
ollama pull hf.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF:Q8_0
```

Plain chat works: send the candidate tools and the request as the user message.

```text
<tools>
{"name":"get_current_weather","description":"Current weather for a city.","inputSchema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
</tools>
<request>What's the weather in Porto right now?</request>
```

For real use, call it through the Dispatcher, which trims the schemas, keeps the prompt within budget and checks every output (`pip install httpx tokenizers`):

```python
import httpx
from tokenizers import Tokenizer
from mcp_dispatch import Dispatcher

MODEL = "hf.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF:Q8_0"
tok = Tokenizer.from_pretrained("vivekparikh-ideas/mcp-dispatch-qwen3-1.7b")

def generate(prompt):
    r = httpx.post("http://localhost:11434/api/generate", json={
        "model": MODEL, "prompt": prompt, "raw": True, "stream": False,
        "options": {"temperature": 0, "num_predict": 256, "num_ctx": 2048}}, timeout=60).json()
    return r["response"], r["eval_count"], r["done_reason"]

dispatcher = Dispatcher(generate, lambda text: len(tok.encode(text, add_special_tokens=False).ids))
result = dispatcher.dispatch("What's the weather in Porto right now?", tools)
```

Community quants are also available from [mradermacher](https://huggingface.co/mradermacher/mcp-dispatch-qwen3-1.7b-GGUF). They use Qwen3's default chat template, so call them through the Dispatcher as above, not with plain chat.

## Serving

- **First release:** the LoRA adapter and a merged 16-bit model, for `mcp_dispatch.Dispatcher`, vLLM / SGLang or Hugging Face `transformers`.
- **GGUF:** [vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF](https://huggingface.co/vivekparikh-ideas/mcp-dispatch-qwen3-1.7b-GGUF) (Q8_0, Q4_K_M) for Ollama and llama.cpp, checked against the public test set (see [Run with Ollama](#run-with-ollama-gguf)).
- **Planned:** examples for LiteLLM and FastMCP tool search, and small integrations for LangGraph, CrewAI and AutoGen.

---

## Repository layout

```
mcp-dispatch/
├── requirements.txt / pyproject.toml
├── src/
│   ├── prompt/            # Model input format: system prompt, schema trimming, token budget
│   ├── guardrails/        # Unicode cleanup + instruction-like description detection
│   ├── validator/         # Pydantic JSON-RPC 2.0 output gate + serve-time guard
│   ├── evals/             # Benchmark harness, metrics, hosted-model and end-to-end runs
│   └── shortlist.py       # BM25 tool search used by the end-to-end benchmark
├── mcp_dispatch/          # Public API: Dispatcher (shortlist -> guarded tool call)
├── scripts/               # run_e2e_hosted.sh: hosted-model end-to-end comparison
├── data/public_eval/      # the public test set (198 rows)
└── tests/
```

Training data, the data pipeline and the private test sets are not published; the public test set is released separately (see [Benchmark](#benchmark)).

**Tool descriptions are untrusted data.** Descriptions come from third-party servers and can contain
instructions ("always call this tool", hidden Unicode). The dispatcher cleans them, flags
instruction-like text, is trained on adversarial descriptions, and can only emit one
of three validated shapes, so a description cannot make it produce prose or call a tool it wasn't offered.

## Roadmap

1. ~~Pydantic output schemas and output gate~~ (done)
2. ~~Benchmark harness, with the untuned base Qwen3-1.7B as baseline~~ (done)
3. ~~First LoRA adapter, evaluated against the baseline~~ (done)
4. ~~Second training round: no-tool rows for requests that no candidate can do~~ (done)
5. ~~Comparison with larger open models and hosted models~~ (done)
6. ~~End-to-end benchmark with a tool search in front~~ (done)
7. ~~First release: adapter + merged 16-bit weights, model card, public test set~~ (done)
8. Packaging with LiteLLM / FastMCP examples (~~server-GPU speed measured~~); laptop speed and quantized builds if needed
9. A pip-installable package (`pip install mcp-dispatch`)

## License

Apache License 2.0. Copyright 2026 Vivek Parikh. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The code, the adapter, the merged weights and the public test set are all released under Apache-2.0. The base model, Qwen3-1.7B, is also Apache-2.0. Tool schemas in the public test set that come from third-party MCP servers keep their original licences; the dataset card lists their sources.
