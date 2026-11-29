"""Latency harness: timing summary, scoring and reference comparison, with a fake Dispatcher."""

import json

from mcp_dispatch import Dispatcher
from src.evals import latency
from src.prompt.student import count_tokens, to_chatml_messages

TOOL = {"name": "get_time", "description": "Current time in a time zone.",
        "inputSchema": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}
CALL = '{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_time","arguments":{"tz":"UTC"}}}'


def test_percentile():
    assert latency.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert latency.percentile([5], 0.99) == 5


def test_latency_run_scores_and_compares(tmp_path, monkeypatch):
    rows = [{"id": f"r{i}", "class": "direct", "query": "time in UTC?", "output": CALL, "adversarial": None,
             "messages": to_chatml_messages([TOOL], "time in UTC?", CALL)} for i in range(4)]
    test = tmp_path / "t.jsonl"
    test.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref = tmp_path / "ref.jsonl"
    raws = {r["id"]: CALL for r in rows} | {"r3": '{"tool":null}'}
    ref.write_text("".join(json.dumps({"id": i, "raw": raw}) + "\n" for i, raw in raws.items()))
    fake = Dispatcher(lambda prompt: (CALL, 20, "stop"), count_tokens)
    monkeypatch.setattr(Dispatcher, "from_pretrained", classmethod(lambda cls, *a, **k: fake))
    out = tmp_path / "lat.json"
    args = ["--test", str(test), "--out", str(out), "--warmup", "1", "--reference", str(ref)]
    assert latency.main(args) == 0
    rep = json.loads(out.read_text())
    assert rep["requests"] == 4 and rep["strict_accuracy"] == 1.0 and rep["gen_tokens_median"] == 20
    assert rep["identical_to_reference"] == {"rows": 4, "identical": 3}
    assert set(rep["seconds"]) == {"p50", "p90", "p99", "mean"}
