"""Public Dispatcher API, with a fake model (no weights needed)."""

import pytest
from mcp.types import Tool

from mcp_dispatch import Dispatcher, ToolTooLargeError, as_tool_dict
from src.prompt.student import STUDENT_SYSTEM_PROMPT, count_tokens, render_prompt, to_chatml_messages

WEATHER = {"name": "get_weather", "description": "Current weather for a city.",
           "inputSchema": {"type": "object", "properties": {"city": {"type": "string"},
                                                            "units": {"type": "string",
                                                                      "enum": ["metric", "imperial"]}},
                           "required": ["city"]}}
TIME = {"name": "get_time", "description": "Current time in a time zone.",
        "inputSchema": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}


def fake(answer):
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return answer, 12, "stop"
    return generate, prompts


def make(answer, **kw):
    generate, prompts = fake(answer)
    return Dispatcher(generate, count_tokens, **kw), prompts


def test_tool_call_passes_unchanged():
    d, prompts = make('{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_weather",'
                      '"arguments":{"city":"Porto"}}}')
    r = d.dispatch("weather in Porto?", [WEATHER, TIME])
    assert (r.action, r.kind, r.tool, r.arguments) == ("pass", "tool_call", "get_weather", {"city": "Porto"})
    assert r.missing is None and r.tools_shown == ["get_weather", "get_time"] and r.errors == []
    assert 0 < r.prompt_tokens <= 1024 and r.gen_tokens == 12


def test_prompt_is_byte_identical_to_training_format():
    d, prompts = make('{"tool":null}')
    d.dispatch("weather in Porto?", [WEATHER, TIME])
    msgs = to_chatml_messages([d.fit("x", [WEATHER])[0], d.fit("x", [TIME])[0]], "weather in Porto?")
    assert prompts == [render_prompt(STUDENT_SYSTEM_PROMPT, msgs[1]["content"])]


def test_compacted_tools_are_used_as_they_are():
    d, prompts = make('{"tool":null}')
    once = d.fit("x", [{**WEATHER, "description": "word " * 400}])
    assert once[0]["description"].endswith("…")
    assert d.fit("x", once, compacted=True) == once          # not trimmed a second time
    assert d.fit("x", once) != once                          # re-trimming is not a no-op ("…" -> "...")


def test_missing_required_argument_becomes_a_clarification():
    d, _ = make('{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_weather","arguments":{}}}')
    r = d.dispatch("what's the weather?", [WEATHER])
    assert (r.action, r.kind, r.tool) == ("clarify", "needs_clarification", "get_weather")
    assert r.missing == ["city"]


def test_invalid_output_is_rejected_not_repaired():
    d, _ = make('{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_weather",'
                '"arguments":{"city":"Porto","invented":1}}}')
    r = d.dispatch("weather in Porto?", [WEATHER])
    assert (r.action, r.kind, r.output, r.tool) == ("reject", None, None, None) and r.errors
    d, _ = make('{"jsonrpc":"2.0","method":"tools/call","params":{"name":"delete_all","arguments":{}}}')
    assert d.dispatch("weather?", [WEATHER]).action == "reject"         # a tool that was not offered


def test_no_tool_and_empty_shortlist():
    d, _ = make('{"tool":null}')
    r = d.dispatch("tell me a joke", [WEATHER])
    assert (r.action, r.kind, r.tool) == ("pass", "no_tool", None)
    assert d.dispatch("tell me a joke", []).kind == "no_tool"


def test_accepts_mcp_tool_objects_and_input_schema_dicts():
    t = Tool(name="get_time", description="Current time.", inputSchema=TIME["inputSchema"])
    assert as_tool_dict(t)["inputSchema"] == TIME["inputSchema"]
    anth = {"name": "get_time", "input_schema": TIME["inputSchema"]}
    assert as_tool_dict(anth) == {"name": "get_time", "description": "", "inputSchema": TIME["inputSchema"]}
    with pytest.raises(TypeError):
        as_tool_dict({"description": "no name"})


def big_tool(i, n_props):
    props = {f"field_{j}": {"type": "string", "description": f"Value number {j} of tool {i}."}
             for j in range(n_props)}
    return {"name": f"tool_{i}", "description": f"Tool {i}.", "inputSchema": {"type": "object",
                                                                             "properties": props}}


def test_shortlist_cut_to_five_then_to_the_token_budget():
    d, _ = make('{"tool":null}')
    many = [{**TIME, "name": f"get_time_{i}"} for i in range(8)]
    assert d.dispatch("time?", many).tools_shown == [f"get_time_{i}" for i in range(5)]
    large = [big_tool(i, 12) for i in range(5)]
    r = d.dispatch("fill tool 0", large)
    assert 0 < len(r.tools_shown) < 5 and r.tools_shown[0] == "tool_0" and r.prompt_tokens <= 1024
    with pytest.raises(ToolTooLargeError):
        d.dispatch("x", [big_tool(0, 400)])
    with pytest.raises(ValueError):
        d.dispatch("x", [TIME, TIME])


ITEM = {"name": "lookup_item", "description": "Read one item by its identifier.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["item_id"],
                        "properties": {"item_id": {"type": "string", "format": "uri",
                                                   "pattern": "^urn:inventory:[0-9]+$"}}}}


def call(name, args):
    import json
    return json.dumps({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": args}})


def test_guard_checks_the_original_schema_not_the_trimmed_one():
    d, prompts = make(call("lookup_item", {"item_id": "https://example.org/item"}))
    assert "pattern" not in prompts and "urn:inventory" not in d.fit("x", [ITEM])[0]["inputSchema"].__repr__()
    r = d.dispatch("look up the item", [ITEM])
    assert r.action == "reject" and r.errors                  # the dropped pattern is still enforced
    d, _ = make(call("lookup_item", {"item_id": "urn:inventory:42"}))
    assert d.dispatch("look up urn:inventory:42", [ITEM]).action == "pass"


def test_tools_cut_from_the_prompt_cannot_be_called():
    d, _ = make(call("get_time_6", {"tz": "UTC"}))
    many = [{**TIME, "name": f"get_time_{i}"} for i in range(8)]
    r = d.dispatch("time in UTC?", many)
    assert "get_time_6" not in r.tools_shown and r.action == "reject"
    large = [big_tool(i, 12) for i in range(5)]
    d, _ = make(call("tool_4", {}))
    r = d.dispatch("fill tool 4", large)
    assert "tool_4" not in r.tools_shown and r.action == "reject"
