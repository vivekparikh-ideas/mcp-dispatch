import json

from src.validator.schema_gate import validate_output

TOOL = {"name": "create_issue", "inputSchema": {
    "type": "object", "additionalProperties": False,
    "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}, "title": {"type": "string"}},
    "required": ["owner", "repo", "title"]}}
GOOD = ('{"jsonrpc":"2.0","method":"tools/call",'
        '"params":{"name":"create_issue","arguments":{"owner":"a","repo":"b","title":"t"}}}')


def ok(raw):
    return validate_output(raw, [TOOL]).ok


def test_accepts_three_shapes():
    assert ok(GOOD)
    assert ok('{"tool":null}')
    assert ok('{"needs_clarification":{"tool":"create_issue","missing":["title"]}}')


def test_rejects_formatting():
    assert not ok(f"```json\n{GOOD}\n```")
    assert not ok(f"Sure! Here is the call: {GOOD}")
    assert not ok(GOOD + " Let me know if you need anything else.")
    assert not ok(" " + GOOD)


def test_rejects_envelope_errors():
    d = json.loads(GOOD)
    for mutate in (lambda x: x.update(jsonrpc="1.0"), lambda x: x.update(method="tools/list"),
                   lambda x: x.update(id=1), lambda x: x["params"].pop("arguments"),
                   lambda x: x["params"].update(arguments="{}")):
        bad = json.loads(GOOD)
        mutate(bad)
        assert not ok(json.dumps(bad)), bad
    assert d  # sanity


def test_rejects_semantic_errors():
    assert not ok(GOOD.replace("create_issue", "open_issue"))                     # tool not a candidate
    assert not ok(GOOD.replace(',"title":"t"', ""))                               # required arg missing
    assert not ok(GOOD.replace('"title":"t"', '"title":"t","priority":"P1"'))     # invented arg
    assert not ok('{"needs_clarification":{"tool":"create_issue","missing":["body"]}}')  # not required
    assert not ok('{"tool":"create_issue"}')


def test_rejects_invented_args_even_without_additional_properties_false():
    # Real harvested schemas almost never set additionalProperties:false.
    open_tool = {**TOOL, "inputSchema": {k: v for k, v in TOOL["inputSchema"].items()
                                         if k != "additionalProperties"}}
    invented = GOOD.replace('"title":"t"', '"title":"t","priority":"P1"')
    assert validate_output(GOOD, [open_tool]).ok
    res = validate_output(invented, [open_tool])
    assert not res.ok and "invented" in res.errors[0]
    explicit_open = {**TOOL, "inputSchema": {**open_tool["inputSchema"], "additionalProperties": True}}
    assert validate_output(invented, [explicit_open]).ok


def test_conditional_required_via_allof_if_then():
    tool = {"name": "issue_write", "inputSchema": {
        "type": "object", "required": ["method", "owner", "repo"],
        "properties": {"method": {"enum": ["create", "update"]}, "owner": {"type": "string"},
                       "repo": {"type": "string"}, "title": {"type": "string"},
                       "issue_number": {"type": "number"}},
        "allOf": [{"if": {"properties": {"method": {"const": "create"}}, "required": ["method"]},
                   "then": {"required": ["title"]}}]}}

    def call(args):
        return ('{"jsonrpc":"2.0","method":"tools/call","params":{"name":"issue_write","arguments":'
                + json.dumps(args, separators=(",", ":")) + "}}")

    base = {"method": "create", "owner": "a", "repo": "b"}
    assert not validate_output(call(base), [tool]).ok                       # create without title
    assert validate_output(call({**base, "title": "t"}), [tool]).ok
    assert validate_output(call({**base, "method": "update"}), [tool]).ok   # rule is per-method
    ask = '{"needs_clarification":{"tool":"issue_write","missing":["title"]}}'
    assert validate_output(ask, [tool]).ok                                  # conditionally required
    assert not validate_output(ask.replace("title", "issue_numberx"), [tool]).ok


def test_rejects_ambiguous_candidate_sets():
    other_server = {**TOOL, "inputSchema": {"type": "object", "properties": {"org": {"type": "string"}}}}
    res = validate_output(GOOD, [TOOL, other_server])
    assert not res.ok and "duplicate tool names" in res.errors[0]
