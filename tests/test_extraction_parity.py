"""
design2_1/extraction.py vs the training notebook's cell 28, with the network faked.

The prompt, required fields, parser and retry schedule are claimed verbatim; the
port's only additions are `_attempts` / `_sleep_s` on every result. Every path is
compared: success, row_id fix-up, list joining, missing fields, parse failures,
rate limits, server errors, and Claude's thinking-only response.
"""

from __future__ import annotations

import json
import re
import time

import pytest
import requests

import design2_1.extraction as mx
from design2_1.config import RuntimeConfig
from notebook_src import load

CELL28_DEFS = ["_build_prompt", "_parse_llm_response", "_call_api", "_call_local",
               "_supports_temperature", "_call_claude", "_extract_one_message"]
SETTINGS = {
    "API": dict(LLM_API_KEY="k1", LLM_API_URL="https://api.example/chat", LLM_API_MODEL="deepseek/deepseek-chat-v3-0324"),
    "CLAUDE": dict(CLAUDE_API_KEY="k2", CLAUDE_MODEL="claude-opus-4-6", CLAUDE_API_URL="https://claude.example/v1",
                   CLAUDE_API_VERSION="2023-06-01"),
    "LOCAL": dict(LLM_LOCAL_URL="http://localhost:11434/api/chat", LLM_LOCAL_MODEL="llama3"),
}


def notebook_ns(method: str) -> dict:
    globs = {"json": json, "re": re, "time": time, "requests": requests, "LLM_METHOD": method,
             "LLM_API_KEY": "", "LLM_API_URL": "", "LLM_API_MODEL": "", "LLM_LOCAL_URL": "", "LLM_LOCAL_MODEL": "",
             "CLAUDE_API_KEY": "", "CLAUDE_MODEL": "", "CLAUDE_API_URL": "", "CLAUDE_API_VERSION": ""}
    globs.update(SETTINGS[method])
    return load(28, CELL28_DEFS, ["MAX_RETRIES", "_FEATURE_CLASS_BLOCK", "_REQUIRED_FIELDS"], namespace=globs)


def port_settings(method: str) -> mx.ExtractorSettings:
    base = dict(LLM_METHOD=method, LLM_API_KEY="", LLM_API_URL="", LLM_API_MODEL="", LLM_LOCAL_URL="",
                LLM_LOCAL_MODEL="", CLAUDE_API_KEY="", CLAUDE_MODEL="", CLAUDE_API_URL="", CLAUDE_API_VERSION="")
    return mx.ExtractorSettings(**{**base, **SETTINGS[method]})


class _Resp:
    def __init__(self, status: int, data: dict):
        self.status_code, self._data = status, data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return self._data


GOOD = {f: "0" for f in mx._REQUIRED_FIELDS} | {"row_id": 5, "original_sms_text": "t",
                                                "phishing_keywords": ["free", "prize"],
                                                "llm_score": "0.9", "llm_class": "SPAM"}


def ok(method: str, text: str) -> _Resp:
    if method == "CLAUDE":
        return _Resp(200, {"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": text}],
                           "usage": {"input_tokens": 3, "output_tokens": 4}})
    if method == "LOCAL":
        return _Resp(200, {"message": {"content": f"  {text} "}})
    return _Resp(200, {"choices": [{"message": {"content": text}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 4}})


SCENARIOS = {
    "success in code block": lambda m: [ok(m, "```json\n" + json.dumps(GOOD) + "\n```")],
    "row_id fix-up and list join": lambda m: [ok(m, json.dumps(GOOD | {"row_id": 99}))],
    "missing fields then success": lambda m: [ok(m, json.dumps({"a": 1})), ok(m, json.dumps(GOOD))],
    "parse failure x3": lambda m: [ok(m, "no json here")] * 3,
    "rate limited x3": lambda m: [_Resp(429, {})] * 3,
    "server error then success": lambda m: [_Resp(500, {}), ok(m, json.dumps(GOOD))],
}


def _run(fn, method: str, scenario, settings=None):
    responses, calls, slept = iter(scenario(method)), [], []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json, timeout))
        return next(responses)

    orig_post, orig_sleep = requests.post, time.sleep
    requests.post, time.sleep = fake_post, slept.append
    try:
        out = fn(5, "t") if settings is None else fn(5, "t", settings)
    finally:
        requests.post, time.sleep = orig_post, orig_sleep
    timing = out.pop("_timing", None)
    return out, sorted((timing or {}).keys()), calls, slept


def test_prompt_and_constants_verbatim():
    ns = notebook_ns("API")
    assert mx._FEATURE_CLASS_BLOCK == ns["_FEATURE_CLASS_BLOCK"]
    assert mx._REQUIRED_FIELDS == ns["_REQUIRED_FIELDS"]
    assert mx.MAX_RETRIES == ns["MAX_RETRIES"]
    for row_id, text in [(0, "hello"), (6635, "Claim your £100 prize now! http://x.co"), ("evt-1", "")]:
        assert mx._build_prompt(row_id, text) == ns["_build_prompt"](row_id, text)


def test_parser_and_temperature_rule_verbatim():
    ns = notebook_ns("API")
    for text in ['{"a": 1}', '```json\n{"a": 1}\n```', '```json\n{bad\n```', "nothing"]:
        assert mx._parse_llm_response(text) == ns["_parse_llm_response"](text)
    for name in ["claude-opus-4-6", "claude-opus-4-7", "claude-sonnet-5", "claude-opus-4-5-20251101",
                 "claude-3-5-sonnet", "fable-5", "mythos-x", "weird"]:
        assert mx._supports_temperature(name) == ns["_supports_temperature"](name)


@pytest.mark.parametrize("method", ["API", "CLAUDE", "LOCAL"])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_extract_one_message_matches_cell28(method, scenario):
    nb_out, nb_timing, nb_calls, nb_slept = _run(notebook_ns(method)["_extract_one_message"], method,
                                                 SCENARIOS[scenario])
    py_out, py_timing, py_calls, py_slept = _run(mx._extract_one_message, method, SCENARIOS[scenario],
                                                 port_settings(method))
    attempts, sleep_s = py_out.pop("_attempts"), py_out.pop("_sleep_s")   # the port's additive keys
    assert py_out == nb_out
    assert py_timing == nb_timing
    assert py_calls == nb_calls            # identical URLs, headers, payloads and timeouts
    assert py_slept == nb_slept            # identical retry schedule, including the 30 s rate-limit sleep
    assert attempts == len(py_calls) and sleep_s == sum(py_slept)


def test_claude_thinking_only_response_matches_cell28():
    thinking_only = lambda m: [_Resp(200, {"content": [{"type": "thinking"}]})] * 3
    nb = _run(notebook_ns("CLAUDE")["_extract_one_message"], "CLAUDE", thinking_only)
    py = _run(mx._extract_one_message, "CLAUDE", thinking_only, port_settings("CLAUDE"))
    py[0].pop("_attempts"), py[0].pop("_sleep_s")
    assert py == nb


def test_settings_from_config_reads_named_env_vars(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-env")
    s = mx.ExtractorSettings.from_config(RuntimeConfig(gate_scope="non_whitelisted", llm_method="API"))
    assert s.LLM_API_KEY == "from-env" and s.LLM_METHOD == "API"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError):
        mx.ExtractorSettings.from_config(RuntimeConfig(gate_scope="non_whitelisted", llm_method="CLAUDE"))
