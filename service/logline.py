"""
One structured JSON line per request (D-23 as modified by D2-11).

Design 1's record carries content taken from the message: extracted fields, the
owner domain, the URL verdict reason (which names the domain), the sender, and
a raw URL sample in the mutation descriptor. Shipped centrally, that would put
message-derived content in front of everyone who can read the logs — the people
D2-12's heartbeat exists to serve without content. So by default a line carries
codes, booleans, timings, versions and `event_id`, and nothing taken from the
message. `full_trace_log` adds the whole record, and is refused unless the
service is bound to loopback (settings.py).

Destination: stdout (the shape a log shipper collects), or — for the benchmark —
one file per process in `log_dir`, so workers never interleave partial lines.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

from . import contract


def content_free(record: Optional[Mapping[str, Any]], response: Mapping[str, Any]) -> dict:
    """Fields that carry no message-derived content."""
    line = {
        "event_id": response.get("event_id"),
        "checked_at": response.get("checked_at"),
        "decision_path": response.get("decision_path"),
        "coverage": response.get("coverage"),
        "verdict": response.get("verdict"),
        "reason_codes": response.get("reason_codes"),
        "override_fired": response.get("override_fired"),
        "sender_verdict": response.get("sender_verdict"),
        "server_internal_ms": response.get("server_internal_ms"),
        "model_version": response.get("model_version"),
        "blocklist_version": response.get("blocklist_version"),
        # D2_1i-07: calibrated values are numbers, not message content
        "calibrated_score": response.get("calibrated_score"),
        "calibrated_shadow_score": response.get("calibrated_shadow_score"),
        "calibrated_vote_agree": response.get("calibrated_vote_agree"),
        "calibrated_risk_band": response.get("calibrated_risk_band"),
        "calibration_version": response.get("calibration_version"),
    }
    if record is not None:
        extraction = record.get("extraction") or {}
        line.update({
            "url_verdict": record.get("url_verdict"),            # enum: NO_URL | CLEARED | SUSPICIOUS | BLACKLISTED
            "override_arms": record.get("override_arms"),        # booleans
            "extraction_failed": contract.extraction_failed(record),
            "extraction_attempts": extraction.get("attempts"),
            "extraction_sleep_s": extraction.get("sleep_s"),
            "fired_rule": record.get("fired_rule"),            # enum: combination.py rule ids (D2_1i-23)
            "url_class": (record.get("rule_evidence") or {}).get("url_class"),  # enum: combination.URL_CLASSES
            "timing_ns": record.get("timing_ns"),
        })
    return line


class LogWriter:
    """Thread-safe line writer: stdout, or `<log_dir>/requests_<pid>.jsonl`."""

    def __init__(self, log_dir: Optional[str]):
        self._lock = threading.Lock()
        self.path: Optional[Path] = None
        if log_dir is None:
            self._stream = sys.stdout
        else:
            self.path = Path(log_dir) / f"requests_{os.getpid()}.jsonl"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = open(self.path, "a", encoding="utf-8", buffering=1)

    def write(self, obj: Mapping[str, Any]) -> None:
        text = json.dumps(obj, default=str) + "\n"
        with self._lock:
            self._stream.write(text)
            self._stream.flush()

    def close(self) -> None:
        if self.path is not None:
            with self._lock:
                self._stream.close()
