"""
brand_matching.py — shared brand/domain vocabulary seam
=======================================================

v1.0 — created as part of the Section 8c lift.

WHAT THIS MODULE IS
-------------------
A *named facade*. Every function and constant exported here is implemented in
`url_verdict_v2_1.py` and is re-exported unchanged. This module adds no logic,
no copies, and no behaviour of its own.

WHY IT EXISTS
-------------
`url_verdict_v2_1.py` is two things wearing one name:

  1. a brand/domain *vocabulary* layer — 8 members, used by BOTH the URL
     verdict pipeline and the SenderID verdict layer (Section 8c);
  2. a URL verdict *pipeline* — `extract_first_url`, `process_one`,
     `process_batch`, `BARE_DOMAIN_TLDS`, `VERDICT_CODES`, gate-scope
     constants — used by the URL layer only.

The lifted `senderid_verdict` module consumes 7 of the 8 vocabulary members
and NONE of the pipeline members. Importing them from a module named for URLs
would read as an accidental dependency. This facade gives the vocabulary a
module named for what it is.

WHY url_verdict_v2_1.py IS NOT MODIFIED
---------------------------------------
Moving the implementations out would change the module that is the
authoritative behavioural source for the URL layer, with no regression suite
to prove the move was behaviour-neutral — during the same delivery that is
supposed to *measure* as-built behaviour. The facade keeps the measured file
byte-identical while still giving the vocabulary a single owner and a single
name. Architectural decisions 10 and 38 (brand matching stays single-sourced)
are satisfied: there is exactly one implementation, and it has not moved.

FOLLOW-ON (deferred, recorded deliberately)
-------------------------------------------
Promote this facade to the real implementation by moving the 8 members out of
`url_verdict_v2_1.py` and having that module import them back from here.
Prerequisite: a regression check that runs both module versions over the full
corpus and diffs the verdict outputs. With that in place the move is safe; the
import sites in this facade's consumers do not change at all.

TRAP FOR WHOEVER DOES THAT MOVE
-------------------------------
`resolve_owner_domain` and `BARE_DOMAIN_TLDS` sit adjacent in
`url_verdict_v2_1.py` but belong on OPPOSITE sides of the split:

  * `resolve_owner_domain` IS vocabulary — Section 8c Check A uses it to
    resolve a sender's eTLD+1. It is re-exported here.
  * `BARE_DOMAIN_TLDS` is URL-extraction only — it gates whether a bare
    domain in message text counts as a URL. It is deliberately NOT
    re-exported here.

Do not move them together.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__version__ = "1.0"

# Candidate module names, in resolution order. The notebook binds
# `url_verdict_v2_1` as `url_verdict`; a standalone runtime may have either
# name importable. Both are tried so this facade works in either namespace.
_SOURCE_MODULE_CANDIDATES = ("url_verdict_v2_1", "url_verdict")

# The vocabulary layer. Every name here must exist in the source module.
_VOCABULARY_MEMBERS = (
    "build_brand_index",
    "compile_brand_matchers",
    "match_brands",
    "tokenize_sender_text",
    "match_brands_in_sender",
    "resolve_owner_domain",
    "build_domain_map",
    "DEFAULT_SENDER_TEXT_STOPLIST",
)

# Members added in url_verdict v2.0. Their absence means a pre-2.0 module is
# on the path, which cannot serve Section 8c's Check B. Section 3 of the
# notebook fails fast on the same condition; this mirrors it so a runtime that
# never executes the notebook gets the same protection.
_V2_REQUIRED_MEMBERS = ("match_brands_in_sender", "tokenize_sender_text")


def _resolve_source_module() -> ModuleType:
    """
    Import the module that owns the vocabulary implementations.

    Fails closed, with the attempted names in the message, rather than
    degrading to a partial import — a missing brand matcher means brand
    mismatch overrides silently never fire, which is a quiet fraud-coverage
    gap behind an apparently successful run (the same reasoning
    `build_domain_map` gives for its fail-fast on malformed entries).
    """
    errors: list[str] = []
    for name in _SOURCE_MODULE_CANDIDATES:
        try:
            return importlib.import_module(name)
        except ImportError as exc:  # noqa: PERF203 - few candidates, clarity wins
            errors.append(f"{name}: {exc}")
    raise ImportError(
        "brand_matching could not import the module that owns the brand "
        "vocabulary. Tried: "
        + ", ".join(_SOURCE_MODULE_CANDIDATES)
        + ". Place url_verdict_v2_1.py on sys.path (the notebook convention is "
        "the working directory). Underlying errors -> "
        + " | ".join(errors)
    )


_source = _resolve_source_module()

_missing_v2 = [m for m in _V2_REQUIRED_MEMBERS if not hasattr(_source, m)]
if _missing_v2:
    raise ImportError(
        f"{_source.__name__} is missing url_verdict v2.0 sender-text members: "
        f"{_missing_v2}. Section 8c Check B (whole-token sender brand matching) "
        f"cannot run against a pre-2.0 module, and running without it would "
        f"disable brand-mismatch detection with no other symptom. Blocking "
        f"fail-closed — see architectural decisions 10 / 38."
    )

# Section 3 of the notebook "blocks fail-closed on a pre-2.1 module". A v2.0
# module has match_brands_in_sender and so would pass the check above, which is
# weaker than the notebook's. Guard on the declared version too, so a stale
# `url_verdict.py` sitting on sys.path alongside (or instead of) the v2.1 file
# cannot be silently picked up by the candidate resolution order.
_MINIMUM_SOURCE_VERSION = (2, 1)


def _parse_version(raw: str) -> tuple:
    parts = []
    for chunk in str(raw).split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


_source_version_raw = getattr(_source, "__version__", None)
if _source_version_raw is None:
    raise ImportError(
        f"{_source.__name__} declares no __version__. brand_matching requires "
        f">= {'.'.join(map(str, _MINIMUM_SOURCE_VERSION))} and cannot verify an "
        f"undeclared module. Blocking fail-closed."
    )
if _parse_version(_source_version_raw) < _MINIMUM_SOURCE_VERSION:
    raise ImportError(
        f"{_source.__name__} is v{_source_version_raw}; brand_matching requires "
        f">= {'.'.join(map(str, _MINIMUM_SOURCE_VERSION))}. Running the SenderID "
        f"layer against a pre-2.1 vocabulary would change brand-matching "
        f"behaviour with no other symptom. Blocking fail-closed."
    )

_missing = [m for m in _VOCABULARY_MEMBERS if not hasattr(_source, m)]
if _missing:
    raise ImportError(
        f"{_source.__name__} is missing required vocabulary members: {_missing}. "
        f"Expected all of: {list(_VOCABULARY_MEMBERS)}."
    )

# ── Re-exports (no wrapping, no adaptation) ──────────────────────────────────
# Bound directly to the source objects so `brand_matching.match_brands is
# url_verdict_v2_1.match_brands` holds True. Wrapping would add a stack frame
# to a function called once per brand per message, and would put this module
# inside the measured hot path for no benefit.

build_brand_index = _source.build_brand_index
compile_brand_matchers = _source.compile_brand_matchers
match_brands = _source.match_brands
tokenize_sender_text = _source.tokenize_sender_text
match_brands_in_sender = _source.match_brands_in_sender
resolve_owner_domain = _source.resolve_owner_domain
build_domain_map = _source.build_domain_map
DEFAULT_SENDER_TEXT_STOPLIST = _source.DEFAULT_SENDER_TEXT_STOPLIST

# Version of the module that actually owns the implementations. Recorded so a
# run manifest can state which vocabulary produced its brand matches — the
# figures and the verdicts both depend on it.
SOURCE_MODULE_NAME = _source.__name__
SOURCE_MODULE_VERSION = getattr(_source, "__version__", "unknown")

__all__ = [
    *_VOCABULARY_MEMBERS,
    "SOURCE_MODULE_NAME",
    "SOURCE_MODULE_VERSION",
    "__version__",
]
