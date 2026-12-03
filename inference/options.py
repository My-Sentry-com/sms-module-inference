"""
Every setting that only accepts a value from a fixed list, with EVERY accepted value and what it
does, in one place (D2_1i-21).

Why this file exists: the notebook's GATE_SCOPE showed one value with no hint that a second one
existed. To stop that happening again:

  * PipelineSettings.validate() checks each of these settings against the keys below, so a value
    that is accepted is always a value that is documented here;
  * the command-line flags take their `choices=` from here (inference/batch.py, inference/single.py);
  * tests/test_options.py fails when
      - a list here differs from the runtime's or the service's own list
        (design2_1/config.py VALID_GATE_SCOPES / VALID_LLM_METHODS, service/settings.py POLICIES),
      - the notebook's Section 2 configuration cell does not name every accepted value,
      - a file suffix accepted by inference/dataset.py is missing here.

When you add a value: add it here with its meaning, add it to the notebook's Section 2 comment
(tools/build_notebook.py), then rebuild the notebook. The test tells you if you forgot one.

Booleans are not listed: each one's True and False are explained where it is defined
(inference/settings.py and the notebook's Section 2).
"""

from __future__ import annotations

# ── GATE_SCOPE / gate_scope — how far URL Hard Override #1 reaches ───────────
# Same list as design2_1/config.py VALID_GATE_SCOPES and url_verdict_v2_1.VALID_GATE_SCOPES.
GATE_SCOPES = {
    "non_whitelisted": "Fail-closed: ANY URL domain not on the whitelist forces a fraud verdict "
                       "(an unknown domain is treated like a blacklisted one). What the v3 training "
                       "notebook runs, so the bundle's figures assume it. DEFAULT.",
    "blacklisted_only": "Only a blacklisted domain forces the verdict; an unknown domain reaches the "
                        "voters as a weighted signal instead. url_verdict's own default (pre-v3).",
}
DEFAULT_GATE_SCOPE = "non_whitelisted"

# ── LLM_METHOD / llm_method — which extractor the service calls ──────────────
# The runtime and the stand-alone service accept CLAUDE, API (OpenRouter/DeepSeek) and LOCAL
# (Ollama). THIS PIPELINE accepts CLAUDE only (D2_1i-21): its key handling, the CLAUDE_MODEL
# setting, the spend estimate and the extractor check against the bundle are all built for Claude.
# API and LOCAL would only half-work here (no setting for their model; LOCAL needs no key but
# the pipeline would demand one), so they are refused rather than silently mis-reported.
LLM_METHODS = {
    "CLAUDE": "Anthropic Messages API, model CLAUDE_MODEL, key from EXTRACTOR_KEY_ENV. DEFAULT; the only "
              "value this pipeline accepts.",
}
RUNTIME_ONLY_LLM_METHODS = {
    "API": "OpenRouter (deepseek/deepseek-chat-v3-0324), key LLM_API_KEY. Runtime / service only.",
    "LOCAL": "A local Ollama server. Runtime / service only.",
}
DEFAULT_LLM_METHOD = "CLAUDE"

# ── EXTRACTION_FAILURE_POLICY / extraction_failure_policy — a failed Claude call (D2-18, D2_1i-06) ──
# Same list as service/settings.py POLICIES.
POLICIES = {
    "fail_closed_vote": "Override fired -> 200 with the override verdict and reasons, vote fields "
                        "removed, coverage 'degraded'. No override -> 503 extraction_unavailable "
                        "(no verdict). DEFAULT.",
    "fail_closed": "Any failed extraction -> 503 extraction_unavailable, override or not.",
    "degraded": "Override fired -> as fail_closed_vote. No override -> 200 with verdict null "
                "(decision_path 'deterministic_only').",
    "design1_parity": "200 with the vote computed on empty indicators, as the design 1 benchmark "
                      "does. Benchmark comparisons only; never for production.",
}
DEFAULT_POLICY = "fail_closed_vote"

# ── DATASET_PATH / SINGLE_MESSAGE_FILE — accepted input files (D2_1i-12, D2_1i-22) ──
# Chosen by the file's suffix (case-insensitive). All are read as UTF-8 (a leading BOM is ignored).
FILE_TYPES = {
    ".csv": "Headered CSV, one message per row. Columns named by SENDER_COLUMN, MESSAGE_COLUMN, "
            "COUNTRY_COLUMN (required) and ID_COLUMN, LABEL_COLUMN (optional).",
    ".json": "One JSON object, or an array of objects, one per message. Keys named like the CSV "
             "columns; the sender/message/country keys are required (their value may be null).",
    ".txt": "Plain text, one message per non-blank line (a message with line breaks needs .csv or "
            ".json). Carries the message only: sender and country come from TXT_SENDER / "
            "TXT_COUNTRY (batch) or SINGLE_SENDER / SINGLE_COUNTRY (single); there are no labels "
            "(single: SINGLE_LABEL); event_id is the line number.",
}

# ── SINGLE_SOURCE / single_source — where the single message comes from (D2_1i-22) ──
SINGLE_SOURCES = {
    "text": "SINGLE_MESSAGE (typed in Block H), with SINGLE_SENDER, SINGLE_COUNTRY, SINGLE_LABEL. DEFAULT.",
    "file": "SINGLE_MESSAGE_FILE (.csv, .json or .txt), which must hold exactly ONE message; more "
            "than one stops with the count and a pointer to batch mode.",
}
DEFAULT_SINGLE_SOURCE = "text"

# Setting name (as in PipelineSettings / Section 2) -> its accepted values, for validation and tests.
CHOICE_SETTINGS = {
    "gate_scope": GATE_SCOPES,
    "llm_method": LLM_METHODS,
    "extraction_failure_policy": POLICIES,
}


def check(name: str, value, options: dict) -> list:
    """[] when `value` is accepted, else one message naming every accepted value and its meaning."""
    if value in options:
        return []
    lines = "\n      ".join(f"{k!r}: {v}" for k, v in options.items())
    return [f"{name} must be one of {tuple(options)}, got {value!r}. Accepted values:\n      {lines}"]


def describe(options: dict) -> str:
    """'a | b | c' — for --help text."""
    return " | ".join(options)
