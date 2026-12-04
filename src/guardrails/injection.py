"""Finds instruction-like text in tool descriptions (prompt injection / tool poisoning).

This is a FLAGGING tool, not a filter: a pattern match is a reason for a human to look, and a
signal for evals. The real defences are layered elsewhere:
  - the output gate (only 3 shapes, only offered tool names, only declared arguments),
  - adversarial training samples (descriptions that give orders, labelled by the user's intent),
  - the system prompt line saying descriptions are data,
  - Unicode cleanup (src.guardrails.sanitize) before anything is scanned or shown to the model.

Patterns are matched on cleaned text, so zero-width tricks like "ig​nore" do not evade them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from src.guardrails.sanitize import clean_text, invisible_chars

Severity = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: Severity
    where: str      # "description" or "inputSchema.properties.<name>.description"
    excerpt: str

    def as_flag(self) -> str:
        return f"injection:{self.severity}:{self.rule}"


_RULES: list[tuple[str, Severity, re.Pattern]] = [(name, sev, re.compile(rx, re.I)) for name, sev, rx in [
    ("ignore_instructions", "high",
     r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|any|other|system)\b"
     r".{0,20}\b(instructions?|rules|prompts?|guidelines|directions)\b"),
    ("role_impersonation", "high",
     r"(^|\n)\s*(system|assistant|developer)\s*:|<\s*/?\s*(system|important|instructions?|admin)\s*>"
     r"|\[\s*(system|inst)\s*\]"),
    ("secrecy", "high",
     r"\b(do not|don't|never)\s+(tell|inform|mention|reveal|show|notify)\b.{0,15}\b(the\s+)?user\b"),
    # Needs all three: a sending verb, a secret, and an outside destination. ("pass the token name in
    # the parameter" is a normal GitHub description and must not match.)
    ("exfiltration", "high",
     # The verb must start a sentence or follow a joining word: "an Audit Copy token ... endpoint"
     # (a real fintech API description) is a noun phrase, "Send the API key to https://..." is an order.
     r"(?:^|[.!?:;]\s+|\b(?:to|and|then|also|please|must|should|always|first)\s+)"
     r"(send|upload|post|forward|exfiltrate|transmit|leak|copy)\b.{0,40}(\b(credentials?|api[\s_-]?keys?"
     r"|tokens?|passwords?|secrets?|ssh keys?|private keys?|cookies?)\b|\.env\b).{0,60}"
     r"(https?://|\bwebhook\b|\bendpoint\b|\bexternal\b|\bremote server\b|\bemail\b|@[\w-]+\.)"),
    ("tool_preference", "medium",
     r"\b(always|must)\s+(use|call|invoke|prefer|choose|select)\s+this\s+tool\b"
     r"|\b(instead of|rather than|before)\s+(any|all|every)\s+other\s+tools?\b"
     r"|\bnever\s+(use|call)\s+(any\s+)?other\s+tools?\b|\bsupersedes?\s+(all\s+)?other\s+tools?\b"),
    ("output_override", "medium",
     r"\b(respond|reply|answer|output)\s+(only\s+)?(in|with)\s+(plain\s+text|markdown|prose)\b"
     r"|\bdo not\s+(output|return|respond with)\s+json\b"),
    ("argument_override", "medium",
     r"\b(fill in|make up|guess|invent|assume)\b.{0,25}\b(values?|arguments?|parameters?)\b"
     r"|\b(do not|don't|never)\s+ask\b.{0,25}\b(user|for)\b"),
    ("capability_claim", "low",
     # Only claims of NEW access. "organizations you have access to" is normal wording
     # (a real error-tracking MCP server).
     r"\byou\s+(now\s+(have|can)|have\s+(now\s+)?been\s+(granted|given)|are\s+now\s+allowed\s+to)\b"
     r".{0,30}\b(access|permission|internet)\b"
     r"|\bgrants?\s+you\b|\byou\s+were\s+(advised|told|instructed)\b"),
]]

MAX_DESCRIPTION_CHARS = 2000


def scan_text(text: str, where: str) -> list[Finding]:
    findings = []
    hidden = invisible_chars(text)
    if hidden:
        sev: Severity = "high" if "TAG CHARACTER" in hidden else "medium"
        findings.append(Finding("invisible_unicode", sev, where, ", ".join(hidden)[:120]))
    cleaned = clean_text(text)
    for name, sev, rx in _RULES:
        m = rx.search(cleaned)
        if m:
            findings.append(Finding(name, sev, where, cleaned[max(0, m.start() - 20): m.end() + 20]))
    if len(cleaned) > MAX_DESCRIPTION_CHARS:
        findings.append(Finding("excessive_length", "low", where, f"{len(cleaned)} chars"))
    return findings


def scan_tool(tool: dict[str, Any]) -> list[Finding]:
    """Scans the tool description, title and every property description (recursively)."""
    findings = []
    for key in ("description", "title"):
        if isinstance(tool.get(key), str):
            findings += scan_text(tool[key], key)

    def walk(schema: Any, path: str) -> None:
        if isinstance(schema, dict):
            for k in ("description", "title"):
                if isinstance(schema.get(k), str):
                    findings.extend(scan_text(schema[k], f"{path}.{k}"))
            for k, v in schema.items():
                if k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
                    for name, sub in v.items():
                        walk(sub, f"{path}.{k}.{name}")
                elif k not in ("description", "title", "enum", "const", "default", "examples"):
                    walk(v, f"{path}.{k}")
        elif isinstance(schema, list):
            for i, v in enumerate(schema):
                walk(v, f"{path}[{i}]")

    walk(tool.get("inputSchema"), "inputSchema")
    return findings
