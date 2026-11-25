"""Eval runner with a fake backend (no GPU, no model download)."""

import json

import pytest

from src.evals.runner import check_meta, expected_chatml, run
from src.prompt.student import STUDENT_SYSTEM_PROMPT


def rows(n):
    return [{"id": f"r{i}", "messages": [{"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                                         {"role": "user", "content": f"<request>q{i}</request>"},
                                         {"role": "assistant", "content": "{}"}]} for i in range(n)]


def fake(prompts):
    return [('{"tool":null}', 5, "stop") for _ in prompts]


def test_run_writes_outputs_and_resumes(tmp_path):
    out = tmp_path / "o.jsonl"
    calls = []

    def gen(prompts):
        calls.append(len(prompts))
        return fake(prompts)

    run(rows(5)[:3], out, gen, expected_chatml, batch_size=2, log=lambda _: None)
    run(rows(5), out, gen, expected_chatml, batch_size=2, log=lambda _: None)
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert [x["id"] for x in lines] == ["r0", "r1", "r2", "r3", "r4"]
    assert calls == [2, 1, 2]                      # second run only did r3, r4


def test_run_refuses_a_different_chat_template(tmp_path):
    with pytest.raises(SystemExit, match="chat template"):
        run(rows(2), tmp_path / "o.jsonl", fake, lambda m: "wrong", log=lambda _: None)


def test_resume_with_other_settings_is_refused(tmp_path):
    meta = tmp_path / "o.meta.json"
    base = {"model": "m", "revision": None, "adapter": None, "backend": "vllm", "dtype": "auto",
            "max_new_tokens": 256, "test_sha256": "abc"}
    meta.write_text(json.dumps(base))
    check_meta(meta, base, resuming=True)
    with pytest.raises(SystemExit, match="different settings"):
        check_meta(meta, base | {"adapter": "/lora"}, resuming=True)
