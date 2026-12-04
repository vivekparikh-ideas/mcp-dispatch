"""Score a runner output file against its eval file. No model, no network; runs anywhere.

    python -m src.evals.score --test data/eval/test_unseen.jsonl \\
        --outputs data/eval/runs/base-3b/test_unseen.jsonl

Writes <outputs>.report.json (overall + breakdowns) and <outputs>.rows.jsonl (one score per row,
for error analysis). The report names the test file's sha256 and, if the runner's meta file is
next to the outputs, the model and settings, so every number traces back to one frozen file and
one configuration. A row with no output counts as wrong (missing), never as skipped.

--guard scores what the HOST receives after the serve-time guard (src.validator.guard) instead of
the raw model text, and writes <outputs>.guarded.report.json / .guarded.rows.jsonl next to the
plain files. The plain report is the model's number; the guarded report is the system's number.
A rejected output stays wrong (non-compliant) but is never executed.

--tools catalog.json validates against the ORIGINAL schemas of each row's candidate_ids (a JSON
list of tools with "id", "name", "description", "inputSchema"), as the released Dispatcher does,
and writes <outputs>.full.* files. Without it, the trimmed schemas in the prompt are used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from src.evals.metrics import gate_candidates, report, row_record, score_row
from src.evals.runner import read_rows, sha256_file
from src.validator.guard import guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true",
                    help="score only rows that have an output (smoke tests); default: missing = wrong")
    ap.add_argument("--guard", action="store_true",
                    help="score the output after the serve-time guard (writes *.guarded.* files)")
    ap.add_argument("--tools", type=Path, default=None,
                    help="tool catalog: validate against original schemas (writes *.full.* files)")
    args = ap.parse_args(argv)
    tools = ({t["id"]: t for t in json.loads(args.tools.read_text(encoding="utf-8"))}
             if args.tools else None)

    rows = read_rows(args.test)
    outputs = {o["id"]: o for o in read_rows(args.outputs)}
    if args.allow_partial:
        rows = [r for r in rows if r["id"] in outputs]
    missing = sum(r["id"] not in outputs for r in rows)
    scores, actions = [], {}
    for r in rows:
        o = outputs.get(r["id"], {"raw": "", "gen_tokens": None, "finish": "missing"})
        raw = o["raw"]
        if args.guard:
            g = guard(raw, gate_candidates(r, tools))
            actions[r["id"]] = g.action
            raw = g.output if g.output is not None else raw
        scores.append(score_row(r, raw, o.get("gen_tokens"), o.get("finish") == "length", tools))

    meta_path = args.outputs.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    test_sha = sha256_file(args.test)
    if meta.get("test_sha256") and meta["test_sha256"] != test_sha:
        raise SystemExit("the outputs were generated for a different version of the test file")
    rep = {"test": str(args.test), "test_sha256": test_sha, "missing_outputs": missing,
           "partial": args.allow_partial, "schemas": "original" if tools else "prompt",
           "run": {k: meta.get(k) for k in ("model", "revision", "adapter", "backend", "dtype")}
           | {"gpu": meta.get("environment", {}).get("gpu")},
           **report(scores)}
    if args.guard:
        rep["guard_actions"] = dict(Counter(actions.values()))
        rep["guard_actions_by_class"] = {
            c: dict(Counter(actions[r["id"]] for r in rows if r["class"] == c))
            for c in sorted({r["class"] for r in rows})}
    base = args.outputs.with_suffix("")
    if tools:
        base = base.with_name(base.name + ".full")
    if args.guard:
        base = base.with_name(base.name + ".guarded")
    Path(f"{base}.report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    with open(f"{base}.rows.jsonl", "w", encoding="utf-8") as f:
        for s in scores:
            rec = row_record(s)
            if args.guard:
                rec["guard_action"] = actions[s.id]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"overall": rep["overall"], "missing_outputs": missing}
                     | ({"guard_actions": rep["guard_actions"]} if args.guard else {}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
