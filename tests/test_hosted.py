"""Hosted-model comparison runner: request building and reply mapping, with fake replies (no network)."""

import json
from types import SimpleNamespace

from src.evals.hosted import (
    ASK_USER,
    Provider,
    Reply,
    anthropic_params,
    anthropic_reply,
    ask_user_name,
    cost,
    run,
    split_row,
    to_output,
)
from src.evals.metrics import score_row
from src.prompt.student import to_chatml_messages

WEATHER = {"name": "get_weather", "description": "Current weather for a city.",
           "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}
TIME = {"name": "get_time", "description": "Current time in a time zone.",
        "inputSchema": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}


def row(rid, query, output, tools=(WEATHER, TIME), cls="direct"):
    msgs = to_chatml_messages(list(tools), query, output)
    return {"id": rid, "class": cls, "messages": msgs, "output": output, "adversarial": None,
            "query": query, "candidate_ids": [t["name"] for t in tools]}


CALL = '{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_weather","arguments":{"city":"Oslo"}}}'


def test_split_row_gives_the_dispatchers_tools_and_plain_request():
    tools, query = split_row(row("a", "weather in Oslo?", CALL))
    assert [t["name"] for t in tools] == ["get_weather", "get_time"]
    assert query == "weather in Oslo?"


def test_anthropic_request_uses_native_tools_plus_ask_user():
    p = anthropic_params(row("a", "weather in Oslo?", CALL), "claude-haiku-5-5", 1024)
    assert [t["name"] for t in p["tools"]] == ["get_weather", "get_time", ASK_USER]
    assert p["tools"][0]["input_schema"] == WEATHER["inputSchema"]
    assert p["messages"] == [{"role": "user", "content": "weather in Oslo?"}]
    assert p["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert p["thinking"] == {"type": "disabled"} and "temperature" not in p
    sonnet = anthropic_params(row("a", "q", CALL), "claude-sonnet-5-5", 1024)
    assert sonnet["thinking"] == {"type": "between_tools"}


def test_ask_user_never_shadows_a_candidate():
    clash = {**TIME, "name": ASK_USER}
    assert ask_user_name([WEATHER, clash]) == "_" + ASK_USER


def test_reply_mapping_to_dispatch_format():
    assert to_output(Reply([("get_weather", {"city": "Oslo"})], "stop"), ASK_USER) == (CALL, "stop")
    assert to_output(Reply([], "stop"), ASK_USER) == ('{"tool":null}', "stop")
    raw, _ = to_output(Reply([(ASK_USER, {"tool": "get_weather", "missing": ["city"]})], "stop"), ASK_USER)
    assert json.loads(raw) == {"needs_clarification": {"tool": "get_weather", "missing": ["city"]}}
    assert to_output(Reply([], "length"), ASK_USER) == ("", "length")
    assert to_output(Reply([], "error:overloaded"), ASK_USER) == ("", "error:overloaded")
    two = Reply([("get_weather", {"city": "Oslo"}), ("get_time", {"tz": "UTC"})], "stop")
    assert to_output(two, ASK_USER) == (CALL, "multiple_calls")


def test_anthropic_message_parsing():
    msg = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Sure."),
                 SimpleNamespace(type="tool_use", name="get_weather", input={"city": "Oslo"})],
        stop_reason="tool_use", usage=SimpleNamespace(input_tokens=700, output_tokens=40))
    r = anthropic_reply(msg)
    assert r.calls == [("get_weather", {"city": "Oslo"})] and r.finish == "stop"
    assert (r.input_tokens, r.output_tokens) == (700, 40)
    assert anthropic_reply(SimpleNamespace(content=[], stop_reason="refusal",
                                           usage=msg.usage)).finish == "refusal"


def test_outputs_score_like_the_local_runner_and_resume(tmp_path):
    rows = [row("call", "weather in Oslo?", CALL),
            row("none", "tell me a joke", '{"tool":null}', cls="negative"),
            row("ask", "what's the weather?",
                '{"needs_clarification":{"tool":"get_weather","missing":["city"]}}', cls="missing_args")]
    replies = {"call": Reply([("get_weather", {"city": "Oslo"})], "stop", 700, 30),
               "none": Reply([], "stop", 650, 10),
               "ask": Reply([(ASK_USER, {"tool": "get_weather", "missing": ["city"]})], "stop", 660, 25)}
    seen = []

    def fake(todo):
        seen.append([r["id"] for r in todo])
        return [(r["id"], replies[r["id"]]) for r in todo]

    out = tmp_path / "o.jsonl"
    provider = Provider("fake", "fake", {}, fake)
    run(rows[:2], out, provider)
    stats = run(rows, out, provider)
    assert seen == [["call", "none"], ["ask"]]               # resumed: only the new row
    assert stats["input_tokens"] == 660
    lines = {x["id"]: x for x in map(json.loads, out.read_text().splitlines())}
    assert all(score_row(r, lines[r["id"]]["raw"]).correct for r in rows)


def test_cost_uses_batch_discount():
    assert cost("claude-haiku-5-5", "anthropic", True, 1_000_000, 100_000) == 0.075
    assert cost("claude-haiku-5-5", "anthropic", False, 1_000_000, 100_000) == 0.15
    assert cost("unknown-model", "anthropic", True, 1, 1) is None
