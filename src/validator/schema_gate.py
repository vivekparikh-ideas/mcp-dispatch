"""Deterministic gatekeeper for dispatcher outputs (teacher samples and, later, student outputs).

A raw model string passes only if it is exactly one of these three shapes, as bare JSON:

  1. {"jsonrpc":"2.0","method":"tools/call","params":{"name":<candidate>,"arguments":{...}}}
  2. {"tool":null}
  3. {"needs_clarification":{"tool":<candidate>,"missing":[<required arg>, ...]}}

Design choices:
- The model never emits the JSON-RPC "id". The host adds it with `with_request_id()`. That saves
  tokens and keeps the model from making up ids. An "id" in the model output is rejected (extra=forbid).
- Structural checks (Pydantic, strict) come first. Then come semantic checks that need the candidate
  schemas: the tool name must be one of the candidates, the arguments must validate against that
  tool's inputSchema, and every `missing` entry must be a required argument.
- No repair. Anything that is not exact (fences, preamble, trailing prose, an extra key) is rejected.
  Repairing teacher output would teach the student that sloppy output is acceptable.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

_STRICT = ConfigDict(extra="forbid", strict=True)


class ToolCallParams(BaseModel):
    model_config = _STRICT
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class ToolCall(BaseModel):
    model_config = _STRICT
    jsonrpc: Literal["2.0"]
    method: Literal["tools/call"]
    params: ToolCallParams


class NoTool(BaseModel):
    model_config = _STRICT
    tool: None


class Clarification(BaseModel):
    model_config = _STRICT
    tool: str = Field(min_length=1)
    missing: list[str] = Field(min_length=1)


class NeedsClarification(BaseModel):
    model_config = _STRICT
    needs_clarification: Clarification


DispatchOutput = ToolCall | NoTool | NeedsClarification
_ADAPTER: TypeAdapter[DispatchOutput] = TypeAdapter(DispatchOutput)

Kind = Literal["tool_call", "no_tool", "needs_clarification"]


@dataclass
class GateResult:
    ok: bool
    kind: Kind | None = None
    output: DispatchOutput | None = None
    errors: list[str] = field(default_factory=list)
    # Failed tool calls only: the named candidate, and the required arguments that are absent when
    # that is the ONLY problem (no invented keys, no type errors, no nested errors). Used by
    # src.validator.guard to turn such a call into a needs_clarification at serve time.
    tool: str | None = None
    missing_required: list[str] = field(default_factory=list)


def _surface_check(raw: str) -> list[str]:
    """Rejects formatting problems before parsing, with specific reasons for the rejection log."""
    errs = []
    if "```" in raw:
        errs.append("markdown code fence")
    stripped = raw.strip()
    if not stripped.startswith("{"):
        errs.append("conversational preamble or non-object output")
    elif not stripped.endswith("}"):
        errs.append("trailing text after JSON object")
    if raw != stripped:
        errs.append("leading/trailing whitespace")
    return errs


def _all_required(schema: dict[str, Any]) -> set[str]:
    """Top-level `required` plus any conditionally required args (allOf[*].then.required).

    A clarification can't say which branch applies (e.g. which `method`), so asking for an arg
    that any branch requires is accepted.
    """
    req = set(schema.get("required", []))
    for sub in schema.get("allOf", []):
        if isinstance(sub, dict):
            req |= set(sub.get("then", {}).get("required", []))
    return req


def validate_output(raw: str, candidates: list[dict[str, Any]]) -> GateResult:
    """Validates one raw model output string against the candidate tool schemas it was shown."""
    errs = _surface_check(raw)
    if errs:
        return GateResult(ok=False, errors=errs)

    try:
        obj = json.loads(raw)  # json.loads rejects trailing garbage, so the whole string must be one object
    except json.JSONDecodeError as e:
        return GateResult(ok=False, errors=[f"invalid JSON: {e.msg}"])

    try:
        out = _ADAPTER.validate_python(obj)
    except ValidationError as e:
        return GateResult(ok=False, errors=[f"envelope: {err['loc']} {err['msg']}" for err in e.errors()[:5]])

    by_name = {t["name"]: t for t in candidates}
    if len(by_name) != len(candidates):
        # Two servers can expose the same bare name (github.search_issues vs tracker.search_issues).
        # The output names a tool, not a server, so such a candidate set is ambiguous by construction.
        return GateResult(ok=False, errors=["candidate set has duplicate tool names (ambiguous)"])

    if isinstance(out, NoTool):
        return GateResult(ok=True, kind="no_tool", output=out)

    if isinstance(out, NeedsClarification):
        c = out.needs_clarification
        tool = by_name.get(c.tool)
        if tool is None:
            return GateResult(ok=False, errors=[f"clarification names non-candidate tool {c.tool!r}"])
        required = _all_required(tool.get("inputSchema", {}))
        bad = [m for m in c.missing if m not in required]
        if bad:
            return GateResult(ok=False, errors=[f"'missing' lists non-required args: {bad}"])
        if len(set(c.missing)) != len(c.missing):
            return GateResult(ok=False, errors=["duplicate entries in 'missing'"])
        return GateResult(ok=True, kind="needs_clarification", output=out)

    # ToolCall
    tool = by_name.get(out.params.name)
    if tool is None:
        return GateResult(ok=False, errors=[f"hallucinated tool name {out.params.name!r}"])
    schema = tool.get("inputSchema") or {"type": "object"}
    # Invented argument names: real servers almost never set additionalProperties:false, so plain
    # JSON Schema validation would accept them. Reject any key the schema does not declare, unless
    # the schema explicitly allows extra keys.
    props = schema.get("properties")
    if isinstance(props, dict) and schema.get("additionalProperties") in (None, False):
        invented = sorted(set(out.params.arguments) - set(props))
        if invented:
            return GateResult(ok=False, errors=[f"arguments not in schema (invented): {invented}"],
                              tool=out.params.name)
    try:
        validator = Draft202012Validator(schema)
    except SchemaError as e:
        return GateResult(ok=False, errors=[f"candidate schema itself is invalid: {e.message}"],
                          tool=out.params.name)
    found = list(validator.iter_errors(out.params.arguments))
    if found:
        arg_errs = [
            f"arguments{'/' + '/'.join(map(str, e.absolute_path)) if e.absolute_path else ''}: {e.message}"
            for e in found
        ]
        absent: list[str] = []
        if all(e.validator == "required" and not e.absolute_path for e in found):
            for e in found:   # top-level `required`, including allOf/then branches
                absent += [r for r in e.validator_value if r not in out.params.arguments and r not in absent]
        return GateResult(ok=False, errors=arg_errs[:5], tool=out.params.name, missing_required=absent)
    return GateResult(ok=True, kind="tool_call", output=out)


def with_request_id(call: ToolCall, request_id: int | str) -> dict[str, Any]:
    """Host side: turns a validated ToolCall into a complete JSON-RPC 2.0 request."""
    return {"jsonrpc": "2.0", "id": request_id, **call.model_dump(exclude={"jsonrpc"})}


def _check_csv(path: str) -> int:
    """CLI: validate every row of a seed or eval CSV. Exits non-zero if any row fails."""
    expected_kind = {"direct": "tool_call", "distractor": "tool_call",
                     "negative": "no_tool", "missing_args": "needs_clarification"}
    failures = 0
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        # validation_tools (optional column) = candidates plus conditional-requirement rules
        tools = json.loads(row.get("validation_tools") or row["candidate_tools"])
        res = validate_output(row["output"], tools)
        problems = list(res.errors)
        if res.ok and res.kind != expected_kind[row["class"]]:
            problems.append(f"class {row['class']} but output kind {res.kind}")
        if res.ok and res.kind == "tool_call" and res.output.params.name != row["target_tool"]:
            problems.append("tool name != target_tool")
        if problems:
            failures += 1
            print(f"FAIL {row['id']}: {problems}")
    print(f"{len(rows) - failures}/{len(rows)} rows passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_check_csv(sys.argv[1]))
