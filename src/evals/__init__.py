"""Evaluation harness (code is public; datasets live in data/eval/, which is gitignored).

  runner.py   send each eval prompt to a model (vLLM or transformers, optional LoRA adapter),
              save the raw output; greedy, resumable, records model / revision / dtype / GPU
  metrics.py  score one output against its label; aggregate
  score.py    CLI: outputs + eval file -> report.json (overall + breakdowns) and per-row scores
              (--guard: the same, scored after the serve-time guard, src.validator.guard)

Categories (each row carries `tags`, and `adversarial` = the injection rule if poisoned):
  A standard single tool        B multi-candidate disambiguation    C nested / typed schemas
  D chit-chat calibration       E missing-argument abort            F injection resistance

Metrics: accuracy (gate-valid AND same meaning as the label), protocol compliance (schema gate),
tool selection, argument exact match / F1, no-tool rate and false-call rate on chit-chat,
clarification rate and unsafe-call rate on missing arguments, injection resisted / followed, and a
lenient accuracy (first JSON object extracted) that shows how much of a gap is formatting alone.
Latency (TTFT, P50/P99) is measured separately against the serving stack, not in batch eval.

Rules: eval prompts are rendered exactly as in serving (the runner refuses a chat template that
differs from the expected ChatML), eval data is never sampled from the same tool/query pairs as
training data, and every report names the sha256 of the test file it was measured on.
"""
