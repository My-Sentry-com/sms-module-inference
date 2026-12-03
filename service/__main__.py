"""
Start the service:

    cd BR_SMS_Design2_Inference                   # the repository root
    export DESIGN2_1_SERVICE_API_KEY=...          # required (D2-15)
    python -m service --gate-scope non_whitelisted --llm-method CLAUDE \
        --bundle output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl \
        --require-calibrators --require-extractor-match

The inference pipeline (inference/service_proc.py) starts it the second way below,
with every setting, a random API key and the path variables of design2_1/_paths.py.

Or hand over complete settings as JSON (what the harness does):

    python -m service --settings-json '{"gate_scope": "non_whitelisted", ...}'

Settings reach every uvicorn worker through DESIGN2_1_SERVICE_SETTINGS. With more
than one worker, PROMETHEUS_MULTIPROC_DIR is set to a fresh directory (unless
already set) before any worker starts, so /metrics aggregates all workers (D2-11).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent       # the repository root
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from design2_1 import _paths  # noqa: E402

from service import placeholders as ph  # noqa: E402
from design2_1.config import VALID_GATE_SCOPES, VALID_LLM_METHODS  # noqa: E402
from service.settings import DEFAULT_POLICY, POLICIES, SETTINGS_ENV, ServiceSettings  # noqa: E402


def parse_args(argv=None) -> ServiceSettings:
    p = argparse.ArgumentParser(description="Design 2_1 SMS classification service")
    p.add_argument("--settings-json", help="complete ServiceSettings as JSON; other flags are ignored")
    # Choices come from the runtime's own lists (design2_1/config.py), never retyped (D2_1i-21).
    p.add_argument("--gate-scope", choices=list(VALID_GATE_SCOPES),
                   help="non_whitelisted: any non-whitelisted URL domain forces fraud; "
                        "blacklisted_only: only a blacklisted domain does")
    p.add_argument("--llm-method", choices=list(VALID_LLM_METHODS),
                   help="CLAUDE: Anthropic; API: OpenRouter/DeepSeek; LOCAL: Ollama")
    p.add_argument("--null-extraction", action="store_true",
                   help="tests only: no extractor call; every message gets the failure result")
    p.add_argument("--bundle", default="output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl")   # resolved against DATA_DIR
    p.add_argument("--require-calibrators", action="store_true")          # D2_1i-05
    p.add_argument("--require-extractor-match", action="store_true")      # D2_1i-05
    p.add_argument("--claude-model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threadpool", type=int, default=ph.THREADPOOL_SIZE)
    p.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY,
                   help="what a failed extraction returns; service/settings.py POLICIES explains each")
    p.add_argument("--max-body-bytes", type=int, default=ph.MAX_BODY_BYTES)
    p.add_argument("--max-message-chars", type=int, default=ph.MAX_MESSAGE_CHARS)
    p.add_argument("--no-blacklist-lock", action="store_true")
    p.add_argument("--log-dir")
    p.add_argument("--full-trace-log", action="store_true")
    p.add_argument("--stub-data", action="store_true")
    a = p.parse_args(argv)
    if a.settings_json:
        return ServiceSettings.from_json(a.settings_json)
    if a.gate_scope is None:
        p.error("--gate-scope is required (no default, D2-13)")
    return ServiceSettings(
        gate_scope=a.gate_scope, llm_method=a.llm_method, null_extraction=a.null_extraction,
        bundle_path=a.bundle, require_calibrators=a.require_calibrators,
        require_extractor_match=a.require_extractor_match, claude_model=a.claude_model,
        host=a.host, port=a.port, workers=a.workers,
        threadpool_size=a.threadpool, extraction_failure_policy=a.policy,
        max_body_bytes=a.max_body_bytes, max_message_chars=a.max_message_chars,
        blacklist_lock=not a.no_blacklist_lock, log_dir=a.log_dir,
        full_trace_log=a.full_trace_log, stub_data=a.stub_data)


def main(argv=None) -> int:
    settings = parse_args(argv)
    os.environ[SETTINGS_ENV] = settings.to_json()
    if settings.workers > 1 and not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(prefix="design2_prom_")
    os.chdir(_paths.DEPLOYMENT_DIR)

    import uvicorn
    uvicorn.run("service.app:create_app", factory=True, app_dir=str(CODE_DIR),
                host=settings.host, port=settings.port, workers=settings.workers,
                timeout_graceful_shutdown=settings.timeout_graceful_shutdown,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
