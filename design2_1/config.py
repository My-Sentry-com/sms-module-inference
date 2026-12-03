"""
Runtime configuration for Design 2_1's runtime (a copy of Design 1_1's).

Two fields have NO default, deliberately:

* `gate_scope` — `url_verdict_v2_1.py` defaults to "blacklisted_only", which
  is not what the notebook runs. The notebook reaches "non_whitelisted" only
  by passing it on every call (§5). A runtime that inherits a default runs a
  different gate from every recorded figure, so the value must be stated.
* `llm_method` — which extractor ran is part of what a figure means (the
  bundle was trained on DeepSeek extractions via "API"), so it is stated per
  run rather than inherited. Not required when `null_extraction=True`.

API keys are read from environment variables named here; their values are
never stored on the config or written to any record.

Design 1_1 adds `require_calibrators` (D1_1-01). The default bundle is still
today's v2 bundle, which carries no calibrators, so the runtime loads and its
calibrated fields are null. A run that is meant to report calibrated scores
sets `require_calibrators=True` and points `bundle_path` at a bundle from
`mode1_2_production_notebook_hybridA_v3.ipynb`; loading then fails instead of
silently producing null calibrated fields.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import _paths

# Blacklist (D2_1i-01, amended 2026-12-03): r1 is the blacklist the calibrated bundle was trained with
# (its manifest records blacklist_v1.1_r1). It is the default when DATA_DIR holds it; otherwise r0.
BLACKLIST_PREFERRED = "blacklist_v1.1_r1.json"
BLACKLIST_FALLBACK = "blacklist_v1.1_r0.json"


def default_blacklist_path() -> Path:
    """blacklist_v1.1_r1.json if DATA_DIR holds it, else blacklist_v1.1_r0.json (a name, Path(".") convention).

    Checked against DATA_DIR (design2_1/_paths.py), the folder the service and the tests load reference
    data from. An explicit blacklist_path is used as given: the fallback applies to the default only.
    """
    if (_paths.DEPLOYMENT_DIR / BLACKLIST_PREFERRED).is_file():
        return Path(BLACKLIST_PREFERRED)
    return Path(BLACKLIST_FALLBACK)


# Every accepted value, and what it does (D2_1i-21; the inference pipeline's own list with the
# same meanings is inference/options.py, and tests/test_options.py holds the two equal):
#   gate_scope  "non_whitelisted"   fail-closed: ANY URL domain not on the whitelist forces a fraud
#                                   verdict. What the v3 training notebook runs.
#               "blacklisted_only"  only a blacklisted domain forces it; an unknown domain reaches the
#                                   voters as a weighted signal. url_verdict's own default (pre-v3).
#   llm_method  "CLAUDE"  Anthropic Messages API (claude_model, key claude_api_key_env)
#               "API"     OpenRouter (llm_api_model, key llm_api_key_env)
#               "LOCAL"   a local Ollama server (llm_local_url, llm_local_model)
#               None      allowed only with null_extraction=True (no extractor at all)
VALID_GATE_SCOPES = ("blacklisted_only", "non_whitelisted")
VALID_LLM_METHODS = ("API", "LOCAL", "CLAUDE")


@dataclass(frozen=True)
class RuntimeConfig:
    gate_scope: str
    llm_method: Optional[str]
    null_extraction: bool = False

    # Model bundle (D-02) — a parameter, one bundle per run. The default is the calibrated
    # bundle in DATA_DIR (the repository root). The v3 training notebook writes bundles to
    # outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_<RUN_STAMP>.pkl,
    # RUN_STAMP = <dataset prefix>_<LLM model>_<date> (e.g. hybrid_claude-opus-4-6_02DEC2026).
    bundle_path: Path = Path("output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl")
    # D1_1-01: fail the load when the bundle has no `calibrators` key.
    require_calibrators: bool = False
    # D2_1i-05: fail the load when the calibrators' recorded extractor model is absent or differs
    # from `extractor_model` below. Calibrated values are only valid for the extractor they were
    # fitted with. Off by default here; the inference pipeline turns it on.
    require_extractor_match: bool = False

    # Reference data (§3.1), Path(".") convention.
    whitelist_path: Path = Path("Whitelist_v1.4.json")
    blacklist_path: Path = field(default_factory=default_blacklist_path)   # r1, or r0 if r1 is absent
    brand_canonical_map_path: Path = Path("brand_canonical_map_v12.json")
    curated_domains_path: Path = Path("curated_legitimate_domains_v14.json")
    senderid_db_path: Path = Path("SenderID_Database_full.json")
    senderid_db_variant: str = "full"

    # Extractor settings — values from notebook cell 4.
    llm_api_url: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_api_model: str = "deepseek/deepseek-chat-v3-0324"
    llm_api_key_env: str = "LLM_API_KEY"
    llm_local_url: str = "http://localhost:11434/api/chat"
    llm_local_model: str = ""
    claude_api_url: str = "https://api.anthropic.com/v1/messages"
    claude_model: str = "claude-opus-4-6"
    claude_api_version: str = "2023-06-01"
    claude_api_key_env: str = "ANTHROPIC_API_KEY"

    output_dir: Path = Path("outputs")                           # relative to DATA_DIR (the repository root)

    def __post_init__(self) -> None:
        if self.gate_scope not in VALID_GATE_SCOPES:
            raise ValueError(
                f"gate_scope must be passed explicitly as one of {VALID_GATE_SCOPES}, "
                f"got {self.gate_scope!r}. There is no default: url_verdict's own "
                f"default ('blacklisted_only') is not the gate the notebook runs."
            )
        if not isinstance(self.require_calibrators, bool):
            raise TypeError("require_calibrators must be a bool")
        if not isinstance(self.require_extractor_match, bool):
            raise TypeError("require_extractor_match must be a bool")
        if not isinstance(self.null_extraction, bool):
            raise TypeError("null_extraction must be a bool — null mode is reachable only "
                            "behind an explicit flag (D-10)")
        if not self.null_extraction and self.llm_method not in VALID_LLM_METHODS:
            raise ValueError(
                f"llm_method must be passed explicitly as one of {VALID_LLM_METHODS}, "
                f"got {self.llm_method!r}. Null extraction is a separate explicit flag "
                f"(null_extraction=True), never a fallback for an unrecognised method."
            )
        for name in ("bundle_path", "whitelist_path", "blacklist_path",
                     "brand_canonical_map_path", "curated_domains_path",
                     "senderid_db_path", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))

    @property
    def effective_llm_method(self) -> str:
        return "NULL" if self.null_extraction else str(self.llm_method)

    @property
    def extractor_model(self) -> Optional[str]:
        return {
            "API": self.llm_api_model,
            "LOCAL": self.llm_local_model,
            "CLAUDE": self.claude_model,
        }.get(self.effective_llm_method)

    def to_manifest(self) -> dict[str, Any]:
        """Provenance snapshot. Names the key env vars, never their values."""
        out = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}
        out["effective_llm_method"] = self.effective_llm_method
        out["extractor_model"] = self.extractor_model
        return out


def is_missing(value: Any) -> bool:
    """None, NaN, or a whitespace-only string — the three shapes a missing field arrives in."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()
