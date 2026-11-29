"""Serve-time guard (src.validator.guard) and the scorer's --guard report."""

import json

from src.evals import score
from src.validator.guard import guard

ISSUE = {"name": "create_issue", "inputSchema": {
    "type": "object",
    "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}, "title": {"type": "string"},
                   "labels": {"type": "array", "items": {"type": "string"}},
                   "meta": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}},
    "required": ["owner", "repo", "title"]}}
RUN = {"name": "rerun", "inputSchema": {
    "type": "object", "properties": {"method": {"type": "string"}, "run_id": {"type": "integer"}},
    "required": ["method"],
    "allOf": [{"if": {"properties": {"method": {"const": "one"}}}, "then": {"required": ["run_id"]}}]}}
CANDS = [ISSUE, RUN]


def call(name, args):
    return json.dumps({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": args}},
                      separators=(",", ":"))


def test_valid_outputs_pass_unchanged():
    for raw in (call("create_issue", {"owner": "a", "repo": "b", "title": "t"}), '{"tool":null}',
                '{"needs_clarification":{"tool":"create_issue","missing":["repo"]}}'):
        g = guard(raw + "\n", CANDS)
        assert (g.action, g.output) == ("pass", raw)


def test_absent_required_arguments_become_a_clarification():
    g = guard(call("create_issue", {"owner": "a"}), CANDS)
    assert g.action == "clarify" and g.kind == "needs_clarification"
    assert json.loads(g.output) == {"needs_clarification": {"tool": "create_issue",
                                                            "missing": ["repo", "title"]}}


def test_conditionally_required_argument_becomes_a_clarification():
    g = guard(call("rerun", {"method": "one"}), CANDS)
    assert json.loads(g.output) == {"needs_clarification": {"tool": "rerun", "missing": ["run_id"]}}


def test_everything_else_is_rejected_never_repaired():
    for raw in (
        call("create_issue", {"owner": "a", "repo": "b", "title": "t", "teamId": "x"}),   # invented key
        call("create_issue", {"owner": "a", "teamId": "x"}),          # invented key AND absent ones
        call("create_issue", {"owner": "a", "repo": "b", "title": 5}),            # wrong type
        call("create_issue", {"owner": "a", "title": "t", "labels": "bug"}),      # absent + wrong type
        call("create_issue", {"owner": "a", "repo": "b", "title": "t", "meta": {}}),   # nested required
        call("delete_repo", {}),                                                   # not a candidate
        '{"jsonrpc":"2.0","method":"tools/call","params":{"name":"create_issue","arguments":{"owner":"a"}',
        "Sure! " + call("create_issue", {"owner": "a", "repo": "b", "title": "t"}),
    ):
        g = guard(raw, CANDS)
        assert (g.action, g.output, g.kind) == ("reject", None, None), raw
        assert g.errors


def test_score_guard_writes_separate_report(tmp_path):
    from src.prompt.student import compact_tool, to_chatml_messages
    gold = '{"needs_clarification":{"tool":"create_issue","missing":["repo","title"]}}'
    cands = [compact_tool({**t, "description": "d"}) for t in CANDS]
    test = tmp_path / "t.jsonl"
    test.write_text(json.dumps({"id": "r1", "class": "missing_args", "tags": [], "output": gold,
                                "candidate_ids": ["x.create_issue", "x.rerun"],
                                "messages": to_chatml_messages(cands, "q", gold)}) + "\n")
    outs = tmp_path / "o.jsonl"
    outs.write_text(json.dumps({"id": "r1", "raw": call("create_issue", {"owner": "a"})}) + "\n")
    score.main(["--test", str(test), "--outputs", str(outs)])
    score.main(["--test", str(test), "--outputs", str(outs), "--guard"])
    plain = json.loads((tmp_path / "o.report.json").read_text())
    guarded = json.loads((tmp_path / "o.guarded.report.json").read_text())
    assert plain["overall"]["accuracy"] == 0.0 and guarded["overall"]["accuracy"] == 1.0
    assert guarded["guard_actions"] == {"clarify": 1} and "guard_actions" not in plain
    row = json.loads((tmp_path / "o.guarded.rows.jsonl").read_text())
    assert row["guard_action"] == "clarify"
