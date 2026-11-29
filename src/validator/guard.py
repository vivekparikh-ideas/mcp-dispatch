"""Serve-time guard: the last deterministic step between the dispatcher model and the host.

The model's raw output goes through the schema gate (src.validator.schema_gate), then:

  pass     gate-valid output, returned unchanged (the guard never alters a valid answer)
  clarify  a tool call whose ONLY problem is that required top-level arguments are absent becomes
           {"needs_clarification":{"tool":...,"missing":[...]}}: the model could not fill them,
           so asking is the answer it should have given
  reject   anything else (broken JSON, an invented argument, a wrong type, a nested error, a tool
           that was not offered). There is no repair: dropping an invented key or guessing a value
           would execute something the model never produced. The host must not execute anything;
           it can ask the user to rephrase or hand the request to a larger model.

Nothing here calls a model, so the guard adds microseconds, not a round trip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from src.validator.schema_gate import Kind, validate_output

Action = Literal["pass", "clarify", "reject"]


@dataclass
class Guarded:
    action: Action
    output: str | None          # the protocol JSON the host acts on; None when rejected
    kind: Kind | None
    errors: list[str] = field(default_factory=list)    # the gate's reasons (clarify / reject)


def guard(raw: str, candidates: list[dict[str, Any]]) -> Guarded:
    """Raw model text + the candidate schemas it was shown -> what the host may act on."""
    text = raw.strip()
    res = validate_output(text, candidates)
    if res.ok:
        return Guarded("pass", text, res.kind)
    if res.tool and res.missing_required:
        out = json.dumps({"needs_clarification": {"tool": res.tool, "missing": res.missing_required}},
                         ensure_ascii=False, separators=(",", ":"))
        if validate_output(out, candidates).ok:
            return Guarded("clarify", out, "needs_clarification", list(res.errors))
    return Guarded("reject", None, None, list(res.errors))
