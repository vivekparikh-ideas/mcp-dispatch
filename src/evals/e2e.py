"""End-to-end evaluation: tool search picks the shortlist, then mcp-dispatch routes.

The frozen test sets hand mcp-dispatch the candidate tools (the right tool is always among them
when one exists). In use, a tool search picks the candidates from the host's whole catalog. This
module measures that combination:

1. Pool: every tool offered anywhere in a test file becomes one catalog (a host with that many
   tools connected). Tools are taken from rows where they are not poisoned.
2. Search: each request is searched against the whole pool (`--search`): `bm25` is this
   repository's fallback (src.shortlist); `keyword` re-implements LiteLLM's default MCP tool
   search (count of query words found as substrings of name + description; docs.litellm.ai,
   "MCP Tool Search").
3. Recall@k: how often the labelled tool is in the top k.
4. Rows for the model: the top-k tools, dropped from the bottom until the prompt fits the
   1,024-token budget, replace each row's candidates. The label is unchanged, so a row whose
   tool the search missed can only be answered wrongly: end-to-end accuracy counts search misses
   as failures. Adversarial rows are left out (their poisoned tool belongs to that row only).

    python -m src.evals.e2e --test data/eval/test_unseen.jsonl --out data/eval/e2e/test_unseen.bm25.jsonl

Run the written file through src.evals.runner and src.evals.score like any test file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.evals.metrics import candidates_from_prompt
from src.prompt.student import INPUT_TOKEN_BUDGET, prompt_tokens, to_chatml_messages
from src.shortlist import ToolIndex

Searcher = Callable[[str, int], list[str]]          # (query, k) -> tool ids, best first


def build_pool(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """tool id -> compacted tool, from the first row in which that tool is not poisoned."""
    pool: dict[str, dict[str, Any]] = {}
    for r in rows:
        tools = candidates_from_prompt(r["messages"][1]["content"])
        for tid, tool in zip(r["candidate_ids"], tools, strict=True):
            if tid not in pool and tid != r.get("poisoned_tool"):
                pool[tid] = tool
    return pool


def bm25_searcher(pool: dict[str, dict[str, Any]]) -> Searcher:
    ids = list(pool)
    index = ToolIndex([pool[i] for i in ids])
    pos = {id(t): i for i, t in zip(ids, index.tools, strict=True)}

    def search(query: str, k: int) -> list[str]:
        return [pos[id(t)] for t in index.search(query, k)]
    return search


def keyword_searcher(pool: dict[str, dict[str, Any]]) -> Searcher:
    """LiteLLM's default ranking: lowercase, split on whitespace, count query tokens that occur as
    substrings of lowercased `name + "\\n" + description`; drop zeros; ties keep catalog order."""
    texts = [(tid, (t["name"] + "\n" + t.get("description", "")).lower()) for tid, t in pool.items()]

    def search(query: str, k: int) -> list[str]:
        toks = query.lower().split()
        scored = [(sum(tok in text for tok in toks), i, tid) for i, (tid, text) in enumerate(texts)]
        return [tid for s, _, tid in sorted((x for x in scored if x[0] > 0), key=lambda x: (-x[0], x[1]))[:k]]
    return search


SEARCHERS = {"bm25": bm25_searcher, "keyword": keyword_searcher}


def recall_at(rows: list[dict[str, Any]], search: Searcher,
              ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, Any]:
    targets = [r for r in rows if r.get("target_id")]
    if not targets:
        return {"rows": 0}
    top = max(ks)
    hits = {k: 0 for k in ks}
    for r in targets:
        found = search(r["query"], top)
        for k in ks:
            hits[k] += r["target_id"] in found[:k]
    return {"rows": len(targets), **{f"recall@{k}": round(hits[k] / len(targets), 4) for k in ks}}


def shortlist_row(row: dict[str, Any], pool: dict[str, dict[str, Any]], search: Searcher, k: int,
                  budget: int = INPUT_TOKEN_BUDGET) -> dict[str, Any]:
    ids, names = [], set()
    for tid in search(row["query"], k):
        if pool[tid]["name"] not in names:                 # the prompt shows bare names: keep the first
            ids.append(tid)
            names.add(pool[tid]["name"])
    while ids and prompt_tokens([pool[i] for i in ids], row["query"]) > budget:
        ids.pop()
    tools = [pool[i] for i in ids]
    msgs = to_chatml_messages(tools, row["query"], row["output"])
    target = row.get("target_id")
    return {**row, "candidate_ids": ids, "messages": msgs,
            "prompt_tokens": prompt_tokens(tools, row["query"]),
            "e2e": {"target_in_shortlist": (target in ids) if target else None, "shortlist_size": len(ids)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="write the end-to-end rows here")
    ap.add_argument("--search", choices=sorted(SEARCHERS), default="bm25")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in args.test.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = build_pool(rows)
    print(f"{args.test.name}: {len(rows)} rows, catalog of {len(pool)} tools")
    for name, make in SEARCHERS.items():
        print(f"  {name:8s}", json.dumps(recall_at(rows, make(pool))))
    if not args.out:
        return 0
    search = SEARCHERS[args.search](pool)
    out = [shortlist_row(r, pool, search, args.k) for r in rows if not r.get("adversarial")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    args.out.write_text(text, encoding="utf-8")
    inside = [r["e2e"]["target_in_shortlist"] for r in out if r["e2e"]["target_in_shortlist"] is not None]
    stats = {"source": args.test.name, "search": args.search, "k": args.k, "rows": len(out),
             "catalog_tools": len(pool),
             "target_in_shortlist": round(sum(inside) / len(inside), 4) if inside else None,
             "sha256": hashlib.sha256(text.encode()).hexdigest()}
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
