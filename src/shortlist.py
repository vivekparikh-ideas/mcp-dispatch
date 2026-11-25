"""A small local tool search: picks the few candidate tools mcp-dispatch should see.

mcp-dispatch decides among a shortlist of 1-5 tools; it does not search a large catalog itself.
If your host already has tool search (LiteLLM MCP tool search, FastMCP's search transforms, a
meta-MCP proxy), use that and pass its top results. This module is a no-dependency fallback.

Ranking: BM25 (Okapi) over each tool's name and description. Names are split into words
(`createPullRequest`, `create_pull_request` and `create-pull-request` all give "create pull
request"), name words count twice, and words are lightly normalised (lowercase, plurals,
a few common short forms such as repo/repository and db/database; see `_norm`).

    from src.shortlist import ToolIndex
    index = ToolIndex(tools)                      # tools: MCP tool dicts (name, description, ...)
    candidates = index.search("drop the staging database", k=5)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from i in is it me my of on or please the this "
                  "to with you your can could would should".split())
# Common short forms in requests and tool names; both sides are mapped, so either spelling matches.
_ALIASES = {"repository": "repo", "repositories": "repo", "repos": "repo", "pr": "pull",
            "prs": "pull", "db": "database", "dbs": "database", "msg": "message", "dm": "message",
            "config": "configuration", "info": "information", "img": "image", "dir": "directory"}


def _norm(word: str) -> str:
    word = _ALIASES.get(word, word)
    if len(word) > 3 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return _ALIASES.get(word, word)


def tokenize(text: str) -> list[str]:
    text = _CAMEL.sub(" ", text or "")
    return [_norm(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


class ToolIndex:
    """BM25 over tool name (weighted x2) + description. Build once; search is a dictionary walk."""

    def __init__(self, tools: Sequence[dict[str, Any]], k1: float = 1.2, b: float = 0.75,
                 name_weight: int = 2):
        self.tools = list(tools)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t["name"]) * name_weight + tokenize(t.get("description", "")))
                     for t in self.tools]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.tools else 0.0
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = set(tokenize(query))
        out = []
        for d, length in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            for w in q & d.keys():
                tf = d[w]
                norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Top-k tools by score (ties keep catalog order); tools with no matching word are dropped."""
        hits = ((s, i) for i, s in enumerate(self.scores(query)) if s > 0)
        ranked = sorted(hits, key=lambda x: (-x[0], x[1]))
        return [self.tools[i] for _, i in ranked[:k]]
