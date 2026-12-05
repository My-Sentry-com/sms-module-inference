"""
Service settings — every knob of the Design 2_1 service in one validated object.

A uvicorn worker is a separate process that imports the app on its own
(`--workers` spawns), so settings cannot be handed over as a Python object.
They travel as JSON in one environment variable, `DESIGN2_1_SERVICE_SETTINGS`,
which `__main__` sets before starting uvicorn and every worker reads back.

`llm_method` keeps design 1's rule: no default (D2-13). It is validated by
building the runtime's own `RuntimeConfig`, so there is one setting, not two.
`gate_scope` is retired (D2_1i-24); settings that still carry it are refused
with the reason (design2_1/config.py RETIRED_SETTINGS).

The API key is never a setting: the service reads it from the environment
variable named by `api_key_env` and refuses to start without it (D2-15). The
inference pipeline generates a random key per run (D2_1i-02).

Changes from Design 2's settings (design2_1_inference):
    * policy `fail_closed_vote`, the default (D2_1i-06);
    * `require_calibrators` / `require_extractor_match` reach the runtime (D2_1i-05);
    * `claude_model` reaches the runtime, so the extractor check compares against
      the model actually called;
    * optional reference-data paths (D2_1i-01). None keeps the runtime's default
      file name, resolved against DATA_DIR (the service chdirs there).
The shared folders themselves (DATA_DIR, URL_VERDICT_DIR, MODULES_DIR) are not
settings here: they must be known before the runtime is imported, so they come
from environment variables read by design2_1/_paths.py.
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

from design2_1.config import RuntimeConfig, refuse_retired

from . import placeholders as ph

SETTINGS_ENV = "DESIGN2_1_SERVICE_SETTINGS"

# D2-18 policies, plus D2_1i-06's `fail_closed_vote`:
#   degraded          failed extraction -> 200; override verdict kept, vote fields removed;
#                     no override -> 200 with verdict null (decision_path deterministic_only)
#   fail_closed       failed extraction -> 503, whatever happened
#   design1_parity    failed extraction -> 200 with the vote on empty indicators (benchmark only)
#   fail_closed_vote  failed extraction -> override fired: 200 as `degraded`;
#                     no override: 503 extraction_unavailable          (DEFAULT here)
POLICIES = ("degraded", "fail_closed", "design1_parity", "fail_closed_vote")
DEFAULT_POLICY = "fail_closed_vote"

# Optional reference-data overrides, passed straight to RuntimeConfig when not None.
_REFERENCE_PATH_FIELDS = ("whitelist_path", "blacklist_path", "brand_canonical_map_path",
                          "curated_domains_path", "senderid_db_path")


@dataclass(frozen=True)
class ServiceSettings:
    llm_method: Optional[str]
    null_extraction: bool = False
    bundle_path: str = "output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl"   # the calibrated bundle in DATA_DIR
    require_calibrators: bool = False                   # D2_1i-05 (the pipeline sets True)
    require_extractor_match: bool = False               # D2_1i-05 (the pipeline sets True)
    claude_model: Optional[str] = None                  # None = the runtime's default model

    # D2_1i-01: reference data. None = the runtime default name, resolved against DATA_DIR.
    whitelist_path: Optional[str] = None
    blacklist_path: Optional[str] = None
    brand_canonical_map_path: Optional[str] = None
    curated_domains_path: Optional[str] = None
    senderid_db_path: Optional[str] = None

    host: str = "127.0.0.1"
    port: int = 8000
    workers: int = 1                                    # D2-01, D2_1i-11: one worker
    threadpool_size: int = ph.THREADPOOL_SIZE           # D2-06
    max_body_bytes: int = ph.MAX_BODY_BYTES             # D2-03
    max_message_chars: int = ph.MAX_MESSAGE_CHARS       # D2-03
    extraction_failure_policy: str = DEFAULT_POLICY     # D2-18, D2_1i-06
    blacklist_lock: bool = True                         # D2-08
    timeout_graceful_shutdown: Optional[float] = None   # uvicorn's drain limit; None = wait (D2-14)

    api_key_env: str = "DESIGN2_1_SERVICE_API_KEY"      # D2-15
    log_dir: Optional[str] = None       # None = one JSON line per request on stdout (D2-11)
    full_trace_log: bool = False        # adds the full 45-key record; loopback only (D2-11, D2_1i-08)
    mutation_dump_dir: Optional[str] = None   # blacklist mutations + memory at shutdown (D2_1i-10)
    stub_data: bool = False             # framework baseline: imports only, no data (D2-10)

    def __post_init__(self) -> None:
        if self.extraction_failure_policy not in POLICIES:
            raise ValueError(f"extraction_failure_policy must be one of {POLICIES}, "
                             f"got {self.extraction_failure_policy!r}")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.threadpool_size < 1:
            raise ValueError("threadpool_size must be at least 1")
        if self.max_body_bytes < 1 or self.max_message_chars < 1:
            raise ValueError("size limits must be positive")
        if self.full_trace_log and not _is_loopback(self.host):
            raise ValueError("full_trace_log puts message-derived content in the log; it is "
                             "refused unless the service is bound to loopback (D2-11)")
        self.runtime_config()           # validates llm_method / null_extraction

    def runtime_config(self) -> RuntimeConfig:
        kwargs = {name: getattr(self, name) for name in _REFERENCE_PATH_FIELDS
                  if getattr(self, name) is not None}
        if self.claude_model is not None:
            kwargs["claude_model"] = self.claude_model
        return RuntimeConfig(llm_method=self.llm_method,
                             null_extraction=self.null_extraction, bundle_path=self.bundle_path,
                             require_calibrators=self.require_calibrators,
                             require_extractor_match=self.require_extractor_match, **kwargs)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ServiceSettings":
        data = json.loads(text)
        refuse_retired(data, "service settings")
        return cls(**data)

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        text = os.environ.get(SETTINGS_ENV)
        if not text:
            raise RuntimeError(f"{SETTINGS_ENV} is not set; start the service with "
                               f"`python -m service ...`, which sets it for every worker")
        return cls.from_json(text)

    def manifest(self) -> dict:
        """Provenance snapshot: names the key variable, never its value."""
        return {**asdict(self), "runtime": self.runtime_config().to_manifest()}


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
