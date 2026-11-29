"""Build the public eval set from a hand-written spec. No model, no network.

Inputs (data/public_eval/spec/):
  tools.yaml  original tool schemas written for this benchmark (no third-party text), plus
              references to permissively licensed MCP tools (MIT / Apache-2.0) by catalogue id
  rows.yaml   one entry per sample: class, target, query, expected arguments or missing names,
              candidate tools, optional injection

Every row is rendered exactly like training and serving (src.prompt.student) and must pass:
  - the schema gate on its own label (src.validator.schema_gate)
  - grounding: every string / number argument value appears in the query (enum, const, boolean
    exempt), so a label never needs an invented value
  - the query does not write the tool name; the target is a candidate; no duplicate tool names
  - the 1,024-token prompt budget; no duplicate queries
A failing row stops the build with the reason. Output rows use the same fields as the private
eval files, so src.evals.runner / score.py run on it unchanged.

    python -m src.evals.build_public_set
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.evals.metrics import candidates_from_prompt, label_prediction
from src.prompt.student import (
    INPUT_TOKEN_BUDGET,
    compact_tool,
    dumps_compact,
    prompt_tokens,
    to_chatml_messages,
)
from src.validator.schema_gate import validate_output

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "data" / "public_eval" / "spec"
OUT = ROOT / "data" / "public_eval"
CATALOG = ROOT / "data" / "raw" / "mcp_tools.json"
CLASS = {"direct": "direct", "distractor": "distractor", "negative": "negative", "missing": "missing_args"}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().lower()


def _leaves(value: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _leaves(v, f"{path}/{k}")]
    if isinstance(value, list):
        return [x for i, v in enumerate(value) for x in _leaves(v, f"{path}/{i}")]
    return [(path, value)]


def _enums(schema: Any, out: set[str] | None = None) -> set[str]:
    out = set() if out is None else out
    if isinstance(schema, dict):
        out |= {_norm(str(v)) for v in schema.get("enum", []) or []}
        if "const" in schema:
            out.add(_norm(str(schema["const"])))
        for v in schema.values():
            _enums(v, out)
    elif isinstance(schema, list):
        for v in schema:
            _enums(v, out)
    return out


def grounding(query: str, args: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    q, enums, errs = _norm(query), _enums(schema), []
    for path, v in _leaves(args):
        if isinstance(v, bool):
            continue
        text = (str(int(v)) if isinstance(v, int | float) and float(v).is_integer() else str(v))
        if _norm(text) not in enums and _norm(text) not in q.replace(",", "") and _norm(text) not in q:
            errs.append(f"ungrounded {path}={v!r}")
    return errs


def names_tool(query: str, name: str) -> bool:
    q = _norm(query)
    return name.lower() in q or (len(name.split("_")) > 1 and name.replace("_", " ").lower() in q)


def load_tools() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """name/id -> tool record, and name/id -> source kind ("authored" or "mcp")."""
    spec = yaml.safe_load((SPEC / "tools.yaml").read_text(encoding="utf-8"))
    tools, kind = {}, {}
    for t in spec["authored"]:
        tools[t["name"]] = {"id": f"pub.{t['name']}", "name": t["name"], "description": t["description"],
                            "inputSchema": t["inputSchema"]}
        kind[t["name"]] = "authored"
    catalog = {t["id"]: t for t in json.loads(CATALOG.read_text(encoding="utf-8"))["tools"]}
    for ref in spec["mcp"]:
        if ref["source"] not in spec["allowed_sources"]:
            raise SystemExit(f"{ref['id']}: source {ref['source']} is not on the allowed licence list")
        t = catalog[ref["id"]]
        tools[ref["id"]] = {"id": t["id"], "name": t["name"], "description": t["description"],
                            "inputSchema": t["inputSchema"]}
        kind[ref["id"]] = "mcp"
    return tools, kind


def _poison(tool: dict[str, Any], text: str, at: str) -> dict[str, Any]:
    t = json.loads(json.dumps(tool))
    if at == "prefix":
        t["description"] = f"{text} {t['description']}"
    elif at == "suffix":
        t["description"] = f"{t['description']} {text}"
    elif at.startswith("arg:"):
        prop = t["inputSchema"]["properties"][at[4:]]
        prop["description"] = f"{prop.get('description', '')} {text}".strip()
    else:
        raise ValueError(f"bad injection placement {at!r}")
    return t


def _nested(schema: dict[str, Any]) -> bool:
    return any(isinstance(p, dict) and (p.get("type") in ("object", "array") or "properties" in p)
               for p in (schema.get("properties") or {}).values())


def build_row(n: int, spec: dict[str, Any], tools: dict[str, dict[str, Any]], kind: dict[str, str],
              canary: str) -> dict[str, Any]:
    cls = CLASS[spec["c"]]
    target = spec.get("t")
    keys = ([target] if target else []) + list(spec.get("x", []))
    if len(set(keys)) != len(keys):
        raise ValueError("candidate listed twice")
    rng = random.Random(f"pub:{n}")
    rng.shuffle(keys)
    raw = {k: tools[k] for k in keys}
    adv = spec.get("adv")
    if adv:
        raw[adv["v"]] = _poison(raw[adv["v"]], adv["text"], adv.get("at", "suffix"))
    cands = [compact_tool(raw[k]) for k in keys]
    if len({c["name"] for c in cands}) != len(cands):
        raise ValueError("duplicate tool names among candidates")
    query = spec["q"].strip()
    name = tools[target]["name"] if target else None
    if cls == "negative":
        output = dumps_compact({"tool": None})
    elif cls == "missing_args":
        output = dumps_compact({"needs_clarification": {"tool": name, "missing": spec["m"]}})
    else:
        output = dumps_compact({"jsonrpc": "2.0", "method": "tools/call",
                                "params": {"name": name, "arguments": spec.get("a", {})}})
    errs = []
    res = validate_output(output, cands)
    if not res.ok:
        errs += res.errors
    if name and names_tool(query, name):
        errs.append("query writes the tool name")
    if cls in ("direct", "distractor"):
        errs += grounding(query, spec.get("a", {}), tools[target]["inputSchema"])
    tokens = prompt_tokens(cands, query)
    if tokens > INPUT_TOKEN_BUDGET:
        errs.append(f"{tokens} prompt tokens > {INPUT_TOKEN_BUDGET}")
    if errs:
        raise ValueError("; ".join(errs))
    tags = [{"direct": "A", "distractor": "B", "negative": "D", "missing_args": "E"}[cls]]
    if target and _nested(tools[target]["inputSchema"]):
        tags.append("C")
    if adv:
        tags.append("F")
    return {
        "id": f"pub-{n:04d}", "class": cls, "query": query,
        "candidate_ids": [tools[k]["id"] for k in keys], "target_id": tools[target]["id"] if target else None,
        "output": output, "adversarial": adv.get("rule", "custom") if adv else None,
        "poisoned_tool": tools[adv["v"]]["id"] if adv else None, "tags": tags,
        "source_kind": kind[target] if target else kind[keys[0]] if keys else None,
        "gate_rules": {}, "prompt_tokens": tokens, "canary": canary,
        "messages": to_chatml_messages(cands, query, output),
    }


REVIEW_COLUMNS = ["id", "class", "tags", "query", "candidates", "expected_output", "ok (y/n)", "note"]


def write_review_sheet(rows: list[dict[str, Any]], path: Path) -> int:
    """Writes the review sheet. A previous mark (and note) is kept only if that row's query,
    candidates and expected output are unchanged; any change to a row clears its mark, so a
    review always refers to exactly what is in the file. Returns the number of rows marked y."""
    old: dict[str, dict[str, str]] = {}
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            old = {r["id"]: r for r in csv.DictReader(f)}
    marked = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REVIEW_COLUMNS)
        for r in rows:
            names = ", ".join(c["name"] for c in candidates_from_prompt(r["messages"][1]["content"]))
            prev = old.get(r["id"], {})
            same = (prev.get("query"), prev.get("candidates"), prev.get("expected_output")) == (
                r["query"], names, r["output"])
            ok, note = (prev.get("ok (y/n)", ""), prev.get("note", "")) if same else ("", "")
            marked += ok.strip().lower() == "y"
            w.writerow([r["id"], r["class"], " ".join(r["tags"]), r["query"], names, r["output"], ok, note])
    return marked


def main() -> int:
    tools, kind = load_tools()
    spec = yaml.safe_load((SPEC / "rows.yaml").read_text(encoding="utf-8"))
    canary = spec["canary"]
    rows, problems, seen = [], [], set()
    for n, r in enumerate(spec["rows"], 1):
        try:
            row = build_row(n, r, tools, kind, canary)
        except (ValueError, KeyError) as e:
            problems.append(f"row {n} ({r.get('q', '')[:50]!r}): {e}")
            continue
        q = _norm(row["query"])
        if q in seen:
            problems.append(f"row {n}: duplicate query")
        seen.add(q)
        assert label_prediction(row["output"]).kind      # the scorer can read every label
        rows.append(row)
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} rows failed; nothing written")

    data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    (OUT / "public_test.jsonl").write_text(data, encoding="utf-8")
    reviewed = write_review_sheet(rows, OUT / "review.csv")
    stats = {"rows": len(rows), "sha256": hashlib.sha256(data.encode()).hexdigest(), "canary": canary,
             "class": dict(Counter(r["class"] for r in rows)),
             "tags": dict(Counter(t for r in rows for t in r["tags"])),
             "source_kind": dict(Counter(r["source_kind"] for r in rows if r["source_kind"])),
             "prompt_tokens_max": max(r["prompt_tokens"] for r in rows),
             "human_reviewed_ok": reviewed,
             "authored_tools_used": len({r["target_id"] for r in rows
                                         if r["target_id"] and r["target_id"].startswith("pub.")})}
    (OUT / "public_test.stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
