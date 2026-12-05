"""
Runtime configuration for Design 2_1's runtime (a copy of Design 1_1's).

One field has NO default, deliberately:

* `llm_method` — which extractor ran is part of what a figure means (the
  bundle was trained on DeepSeek extractions via "API"), so it is stated per
  run rather than inherited. Not required when `null_extraction=True`.

API keys are read from environment variables named here; their values are
never stored on the config or written to any record.

`gate_scope` is retired (D2_1i-24). It set how far URL Hard Override #1
reached; the combination table (combination.py, D2_1i-23) now fixes what
every kind of link does, so there is nothing left to choose. Passing it is
refused with that explanation (RETIRED_SETTINGS), not ignored.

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
#   llm_method  "CLAUDE"  Anthropic Messages API (claude_model, key claude_api_key_env)
#               "API"     OpenRouter (llm_api_model, key llm_api_key_env)
#               "LOCAL"   a local Ollama server (llm_local_url, llm_local_model)
#               None      allowed only with null_extraction=True (no extractor at all)
VALID_LLM_METHODS = ("API", "LOCAL", "CLAUDE")

# Settings that existed once and were removed on purpose. A caller still passing one is told why,
# rather than having it silently ignored or failing with a bare "unexpected keyword".
RETIRED_SETTINGS = {
    "gate_scope": ("gate_scope was retired (D2_1i-24): the combination table "
                   "(design2_1/combination.py, D2_1i-23) decides what every kind of link does. "
                   "Remove it. Its old 'non_whitelisted' behaviour is what the table does."),
}


def refuse_retired(settings: dict, where: str) -> None:
    """Raise ValueError naming every retired setting in `settings`."""
    found = [k for k in settings if k in RETIRED_SETTINGS]
    if found:
        raise ValueError(f"{where}: " + " ".join(RETIRED_SETTINGS[k] for k in found))


@dataclass(frozen=True)
class RuntimeConfig:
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
