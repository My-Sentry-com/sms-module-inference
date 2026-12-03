"""
LLM extraction (D-10, §B.4) — ported from notebook cell 28.

The prompt, the three callers, the parser and the retry schedule are
verbatim. Departures, each additive or structural:

1. Notebook globals (LLM_METHOD, keys, URLs, models) arrive as an
   `ExtractorSettings` built from `RuntimeConfig`; keys come from env vars.
2. `row_id` is the caller's event id.
3. Every result carries `_attempts` and `_sleep_s`. The retry loop sleeps
   30 s on a rate-limit error even after the last attempt (ported as-is);
   recording the sleep makes that time visible instead of hiding it inside
   the extraction stage.
4. `prompt_version()` — the notebook has no prompt identifier. This is a
   hash of the rendered template with placeholder arguments, so any change
   to the prompt text or the feature block changes it.
5. Null mode: reachable only through `RuntimeConfig(null_extraction=True)`.
   It returns the notebook's failure-sentinel shape with
   `_error="NULL_EXTRACTION_MODE"`, so every downstream rule scores 0.0 and
   the record says why.

Caveat (D-10): if the model is nondeterministic, field values differ between
runs. Temperature 0.1 mitigates; it affects verdict comparability, not timing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Optional

import requests

from .config import RuntimeConfig

MAX_RETRIES = 3
NULL_MODE_ERROR = "NULL_EXTRACTION_MODE"

# Feature class definitions injected into every prompt.
_FEATURE_CLASS_BLOCK = """\
suspicious_sender_ids: Portion of text indicating a suspicious or spoofed sender identity.
phishing_keywords: Keywords or phrases commonly associated with phishing attempts.
urgent_or_threatening_language: Urgent or threatening phrases designed to pressure the recipient.
suspicious_links_or_urls: Suspicious URLs, shortened links, or click-here directives.
unusual_sender_behavior: Indicators of unusual or anomalous sender behavior.
emotional_or_manipulative_language: Language designed to manipulate emotions or exploit trust.
suspicious_financial_language: Financial fraud indicators such as prize claims or cash offers.
spammy_phrases_and_punctuation: Spam phrases, excessive punctuation, or ALL-CAPS patterns.
unverifiable_contact_information: Contact details that cannot be verified or are clearly fake.
red_flags_in_timestamp_and_location_data: Timestamp or location inconsistencies."""


def _build_prompt(row_id: int, sms_text: str) -> str:
    """
    Construct the LLM extraction prompt for one SMS message.
    Prompt structure matches the original feature extractor notebook.
    No RAG context injected — large-parameter LLM used directly.
    """
    return f"""You are an SMS spam analyst API capable of analyzing text messages to detect fraudulent characteristics.
You are provided with:
1. A list of SMS fraud feature classes extracted from prior research.
2. A dataset of SMS messages (each row represents a separate message).

**Task:**
- Review the content of the message.
- Determine whether any features from the provided feature classes are present in the message.
- If present, extract the portion of the message that matches these features.
- If absent, return "0".
- For each input message, use the EXACT same row_id number provided with it in your output JSON under the key "row_id".
- Provide a probability estimate of the likelihood of the message being SPAM based on these features.
- Decide whether the message is SPAM or HAM based on these features.
- "llm_score" and "llm_class" must be derived solely from the features extracted above.
  If all feature fields are "0", "llm_score" must be below 0.5 and "llm_class" must be "HAM".
- Output your findings in JSON format strictly following the output format.

**CRITICAL REQUIREMENTS:**
1. You MUST return the EXACT row_id provided in the input: {row_id}
2. You MUST include ALL required fields in the output.
3. If you cannot process the message, still return the row_id and original_sms_text
   with other fields set to "0" and llm_class set to "UNKNOWN".

**Output format:**
Return a JSON object with the following fields:
- "original_sms_text": The original SMS text
- "row_id": The unique index number {row_id} (MUST match input)
- "suspicious_sender_ids": Portion of text indicating suspicious sender (or "0" if none)
- "phishing_keywords": Keywords that suggest phishing (or "0" if none)
- "urgent_or_threatening_language": Urgent/threatening phrases (or "0" if none)
- "suspicious_links_or_urls": Suspicious URLs found (or "0" if none)
- "unusual_sender_behavior": Indicators of unusual behavior (or "0" if none)
- "emotional_or_manipulative_language": Emotional manipulation phrases (or "0" if none)
- "suspicious_financial_language": Financial fraud indicators (or "0" if none)
- "spammy_phrases_and_punctuation": Spam phrases and punctuation (or "0" if none)
- "unverifiable_contact_information": Unverifiable contact info (or "0" if none)
- "red_flags_in_timestamp_and_location_data": Timestamp/location issues (or "0" if none)
- "llm_score": Probability of message being SPAM from features above.
  Must be below 0.5 if all feature fields are "0".
- "llm_class": "SPAM" or "HAM" based on features above (or "UNKNOWN" if cannot process).
  Must be "HAM" if all feature fields are "0".
  Must be "SPAM" only if at least one feature field is non-zero.

**Important:** Return ONLY the JSON object wrapped in a Markdown code block:
```json
{{"your": "json_object_here"}}
```

**Example JSON output:**
```json
{{
    "original_sms_text": "Claim your free prize now at http://spamlink.com",
    "row_id": {row_id},
    "suspicious_sender_ids": "0",
    "phishing_keywords": "free prize",
    "urgent_or_threatening_language": "Claim now",
    "suspicious_links_or_urls": "http://spamlink.com",
    "unusual_sender_behavior": "0",
    "emotional_or_manipulative_language": "0",
    "suspicious_financial_language": "0",
    "spammy_phrases_and_punctuation": "0",
    "unverifiable_contact_information": "0",
    "red_flags_in_timestamp_and_location_data": "0",
    "llm_score": "0.94",
    "llm_class": "SPAM"
}}
```

FEATURE CLASSES:
{_FEATURE_CLASS_BLOCK}

MESSAGE TO ANALYZE:
Row ID: {row_id}
Text: {sms_text}
"""


_REQUIRED_FIELDS = [
    "original_sms_text", "row_id",
    "suspicious_sender_ids", "phishing_keywords",
    "urgent_or_threatening_language", "suspicious_links_or_urls",
    "unusual_sender_behavior", "emotional_or_manipulative_language",
    "suspicious_financial_language", "spammy_phrases_and_punctuation",
    "unverifiable_contact_information", "red_flags_in_timestamp_and_location_data",
    "llm_score", "llm_class",
]


def prompt_version() -> str:
    """Hash of the rendered prompt template; changes whenever the prompt text does."""
    rendered = _build_prompt("<ROW_ID>", "<SMS_TEXT>")  # type: ignore[arg-type]
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ExtractorSettings:
    """The notebook's cell-4 globals, as one object."""
    LLM_METHOD: str
    LLM_API_KEY: str
    LLM_API_URL: str
    LLM_API_MODEL: str
    LLM_LOCAL_URL: str
    LLM_LOCAL_MODEL: str
    CLAUDE_API_KEY: str
    CLAUDE_MODEL: str
    CLAUDE_API_URL: str
    CLAUDE_API_VERSION: str

    @classmethod
    def from_config(cls, cfg: RuntimeConfig) -> "ExtractorSettings":
        s = cls(
            LLM_METHOD=cfg.effective_llm_method,
            LLM_API_KEY=os.environ.get(cfg.llm_api_key_env, ""),
            LLM_API_URL=cfg.llm_api_url,
            LLM_API_MODEL=cfg.llm_api_model,
            LLM_LOCAL_URL=cfg.llm_local_url,
            LLM_LOCAL_MODEL=cfg.llm_local_model,
            CLAUDE_API_KEY=os.environ.get(cfg.claude_api_key_env, ""),
            CLAUDE_MODEL=cfg.claude_model,
            CLAUDE_API_URL=cfg.claude_api_url,
            CLAUDE_API_VERSION=cfg.claude_api_version,
        )
        if s.LLM_METHOD == "API" and not s.LLM_API_KEY:
            raise ValueError(f"LLM_METHOD='API' but env var {cfg.llm_api_key_env} is empty")
        if s.LLM_METHOD == "CLAUDE" and not s.CLAUDE_API_KEY:
            raise ValueError(f"LLM_METHOD='CLAUDE' but env var {cfg.claude_api_key_env} is empty")
        if s.LLM_METHOD == "LOCAL" and not s.LLM_LOCAL_MODEL:
            raise ValueError("LLM_METHOD='LOCAL' but llm_local_model is empty")
        return s


def _parse_llm_response(response_text: str) -> tuple:
    """
    Extract the JSON object from the LLM response text.
    Tries direct JSON parse first (Ollama format), then extracts from
    markdown code block (OpenRouter/API format).
    Returns (parsed_dict, error_string).
    """
    # Direct JSON (Ollama)
    try:
        return json.loads(response_text), None
    except json.JSONDecodeError:
        pass
    # Markdown code block (API)
    match = re.search(r"```json\s*(.+?)\s*```", response_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip()), None
        except json.JSONDecodeError:
            return None, "JSON in code block failed to parse"
    return None, "No valid JSON found in response"


def _call_api(prompt: str, s: ExtractorSettings) -> tuple:
    """[LLM_METHOD = "API"] Single attempt. Returns (response_text, timing_partial, token_dict, error)."""
    t0 = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {s.LLM_API_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       s.LLM_API_MODEL,
        "messages":    [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens":  1024,
        "stream":      False,
    }
    t1 = time.perf_counter()

    try:
        response      = requests.post(s.LLM_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        response_data = response.json()
    except requests.exceptions.RequestException as e:
        return None, None, None, f"API error: {e}"

    t2 = time.perf_counter()

    response_text  = response_data["choices"][0]["message"]["content"]
    usage          = response_data.get("usage", {})
    prompt_tok     = usage.get("prompt_tokens", 0)
    completion_tok = usage.get("completion_tokens", 0)

    timing_partial = {
        "pre_proc_ms": round((t1 - t0) * 1000, 3),
        "api_rtt_ms":  round((t2 - t1) * 1000, 3),
        "_t2":         t2,
    }
    tokens = {
        "prompt_tokens":     prompt_tok,
        "completion_tokens": completion_tok,
        "token_cost":        prompt_tok + completion_tok,
    }
    return response_text, timing_partial, tokens, None


def _call_local(prompt: str, s: ExtractorSettings) -> tuple:
    """[LLM_METHOD = "LOCAL"] Single attempt. Returns (response_text, timing_dict, None, error)."""
    t0 = time.perf_counter()
    headers = {"Content-Type": "application/json"}
    payload = {
        "model":    s.LLM_LOCAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream":   False,
        "format":   "json",
        "options":  {"temperature": 0.1},
    }
    try:
        response      = requests.post(s.LLM_LOCAL_URL, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        response_data = response.json()
    except requests.exceptions.RequestException as e:
        return None, None, None, f"Local API error: {e}"

    t1            = time.perf_counter()
    response_text = response_data["message"]["content"].strip()
    timing        = {"end_to_end_ms": round((t1 - t0) * 1000, 3)}
    return response_text, timing, None, None


def _supports_temperature(model_name: str) -> bool:
    """
    True if `model_name` is Claude 4.6-series or earlier (accepts temperature).
    False for Claude 4.7+ and the 5-series, which use output_config.effort.
    A name pattern match, not a live capability check (cell 28).
    """
    name = model_name.lower()
    if re.search(r"[a-z]-5(\.\d+)?(?:-|$)", name) or "mythos" in name or "fable" in name:
        return False
    m = re.search(r"-(\d+)-(\d+)(?:-|$)", name)
    if m:
        major, minor = int(m.group(1)), int(m.group(2))
        if major == 4:
            return minor <= 6
        return major < 4
    return True


def _call_claude(prompt: str, s: ExtractorSettings) -> tuple:
    """[LLM_METHOD = "CLAUDE"] Single attempt against the Anthropic Messages API."""
    t0 = time.perf_counter()
    headers = {
        "x-api-key":         s.CLAUDE_API_KEY,
        "anthropic-version": s.CLAUDE_API_VERSION,
        "Content-Type":      "application/json",
    }
    payload = {
        "model":      s.CLAUDE_MODEL,
        "max_tokens": 1024,
        "messages":   [{"role": "user", "content": prompt}],
    }
    if _supports_temperature(s.CLAUDE_MODEL):
        payload["temperature"] = 0.1
    else:
        payload["output_config"] = {"effort": "low"}
    t1 = time.perf_counter()

    try:
        response      = requests.post(s.CLAUDE_API_URL, headers=headers,
                                      json=payload, timeout=60)
        response.raise_for_status()
        response_data = response.json()
    except requests.exceptions.RequestException as e:
        return None, None, None, f"Claude API error: {e}"

    t2 = time.perf_counter()

    response_text = next(
        (block["text"] for block in response_data.get("content", [])
         if block.get("type") == "text"),
        None,
    )
    if response_text is None:
        _seen_types = [b.get("type") for b in response_data.get("content", [])]
        return None, None, None, (
            f"Claude API error: no text block found in response content "
            f"(block types seen: {_seen_types})"
        )

    usage          = response_data.get("usage", {})
    prompt_tok     = usage.get("input_tokens", 0)
    completion_tok = usage.get("output_tokens", 0)

    timing_partial = {
        "pre_proc_ms": round((t1 - t0) * 1000, 3),
        "api_rtt_ms":  round((t2 - t1) * 1000, 3),
        "_t2":         t2,
    }
    tokens = {
        "prompt_tokens":     prompt_tok,
        "completion_tokens": completion_tok,
        "token_cost":        prompt_tok + completion_tok,
    }
    return response_text, timing_partial, tokens, None


def _sentinel(row_id, sms_text: str, error: str) -> dict:
    return {
        "original_sms_text": sms_text,
        "row_id":   row_id,
        **{f: "0" for f in _REQUIRED_FIELDS
           if f not in ("original_sms_text", "row_id", "llm_score", "llm_class")},
        "llm_score":  None,
        "llm_class":  "UNKNOWN",
        "_timing":    None,
        "_tokens":    None,
        "_error":     error,
    }


def _extract_one_message(row_id, sms_text: str, s: ExtractorSettings) -> dict:
    """
    Send one SMS to the LLM with retry logic (cell 28, verbatim control flow).
    Never raises — failed messages return a sentinel with llm_class=UNKNOWN.
    """
    prompt = _build_prompt(row_id, sms_text)
    attempts = 0
    slept = 0.0

    def _sleep(seconds: float) -> None:
        nonlocal slept
        time.sleep(seconds)
        slept += seconds

    for attempt in range(MAX_RETRIES):
        attempts += 1
        if s.LLM_METHOD == "API":
            response_text, timing_partial, tokens, err = _call_api(prompt, s)
        elif s.LLM_METHOD == "CLAUDE":
            response_text, timing_partial, tokens, err = _call_claude(prompt, s)
        else:
            response_text, timing_partial, tokens, err = _call_local(prompt, s)

        if err:
            if "429" in str(err) or "rate" in str(err).lower():
                _sleep(30)
            elif attempt < MAX_RETRIES - 1:
                _sleep(2 * (attempt + 1))
            continue

        parsed, parse_err = _parse_llm_response(response_text)
        if parsed is None:
            if attempt < MAX_RETRIES - 1:
                _sleep(1 * (attempt + 1))
            continue

        missing = [f for f in _REQUIRED_FIELDS if f not in parsed]
        if missing:
            if attempt < MAX_RETRIES - 1:
                _sleep(1 * (attempt + 1))
            continue

        if parsed.get("row_id") != row_id:
            parsed["row_id"] = row_id

        for field in _REQUIRED_FIELDS:
            if isinstance(parsed.get(field), list):
                parsed[field] = ", ".join(str(v) for v in parsed[field])

        if s.LLM_METHOD in ("API", "CLAUDE") and timing_partial:
            t3 = time.perf_counter()
            timing = {
                "pre_proc_ms":  timing_partial["pre_proc_ms"],
                "api_rtt_ms":   timing_partial["api_rtt_ms"],
                "post_proc_ms": round((t3 - timing_partial["_t2"]) * 1000, 3),
            }
        else:
            timing = timing_partial

        parsed["_timing"] = timing
        parsed["_tokens"] = tokens
        parsed["_attempts"] = attempts
        parsed["_sleep_s"] = slept
        return parsed

    out = _sentinel(row_id, sms_text, f"Failed after {MAX_RETRIES} attempts")
    out["_attempts"] = attempts
    out["_sleep_s"] = slept
    return out


class Extractor:
    """One configured extractor for the life of the process."""

    def __init__(self, cfg: RuntimeConfig):
        self.null_mode = cfg.null_extraction
        self.method = cfg.effective_llm_method
        self.model = cfg.extractor_model
        self.prompt_version = prompt_version()
        self._settings: Optional[ExtractorSettings] = None
        if not self.null_mode:
            self._settings = ExtractorSettings.from_config(cfg)

    def describe(self) -> dict:
        return {"llm_method": self.method, "model": self.model,
                "prompt_version": self.prompt_version, "null_extraction": self.null_mode,
                "temperature": 0.1, "max_retries": MAX_RETRIES}

    def extract(self, row_id, sms_text: str) -> dict:
        if self.null_mode:
            out = _sentinel(row_id, sms_text, NULL_MODE_ERROR)
            out["_attempts"] = 0
            out["_sleep_s"] = 0.0
            return out
        return _extract_one_message(row_id, sms_text, self._settings)
