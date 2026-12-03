"""
senderid_verdict.py — SenderID Verdict layer (Section 8c, lifted)
=================================================================

v1.0 — first module form of the SenderID Verdict layer.

PROVENANCE
----------
Lifted from Section 8c (cells 24-25) of
`mode1_2_production_notebook_hybridA_v2_1.ipynb`. Cell 26 (the teardown) is
deliberately NOT lifted: it writes `output_10b`, rejoins the hybridA side-car
audit columns by position, and runs the six-check day-one acceptance test.
Those are corpus-level reporting concerns with no meaning in a runtime. The
`_sid_null` NaN-coercion helper from cell 24 is likewise excluded — it exists
because pandas coerces None to NaN in a mixed column, which is a DataFrame
serialisation problem this module does not have. Until this module existed,
Section 8c was the single implementation site: `url_verdict_v2_1.py` records
at line 60 that a sibling `senderid_verdict.py` "was never built". It is now
built, and this is that sibling.

The lift is VERBATIM for all decision logic. Steps 0-5 produce byte-identical
verdicts to the notebook cells for the same inputs and the same reference
data. Four things are deliberately NOT verbatim, each flagged inline:

  1. Globals become parameters. `_sid_records`, `_sid_brand_index`,
     `_sid_compiled_matches` and `_sid_domain_map` were notebook globals closed
     over by the helpers. They now arrive in a `SenderIdContext`. This is a
     signature change by design — the module performs no file I/O, matching
     `url_verdict_v2_1.py`'s convention (it contains zero `open()` calls;
     `process_one` takes already-loaded reference data as parameters).
  2. No DataFrame. `_sid_process_one(row)` becomes
     `process_one(sender, message, ctx)`. The notebook's `_SENDERID_SKIP`
     guard keyed on the presence of a `df3["sender"]` COLUMN, which is a
     corpus concern with no meaning in a runtime; `stub_result()` is provided
     for callers that need the stubbed shape.
  3. Per-stage timing is an additive OUTPUT, not a mode. See TIMING below.
  4. Reason codes are additive output. See REASON CODES below.

TIMING
------
`process_one` always records per-stage nanosecond timings into the returned
record under `senderid_timing_ns`. It is an optional *output*, never optional
*behaviour*: there is no flag to turn instrumentation on or off, so no
production path can diverge from the measured one. A caller that does not want
the timings ignores the key. Step 5 is timed as two separate stages
(`step5_extract`, `step5_lookup`) because candidate extraction is unconditional
and uses the costliest primitive in the layer, while candidate lookup is
conditional and near-free — see STEP 5 COST below.

REASON CODES
------------
`reason_codes(result)` derives this layer's contribution to the output
contract's `reason_codes` array. It is a pure read over fields `process_one`
already returns and changes no behaviour. Codes name observable facts, never
conclusions.

CARRIED LIMITATIONS (lifted as-is; do NOT "fix" during a port)
--------------------------------------------------------------
* STEP 4 COLLAPSE. `senderid_r3_score` is 1.0 or 0.0, so three distinct states
  are indistinguishable in the score: checked-and-clean, not-checkable (gated
  sender type), and checked-against-a-table-that-structurally-cannot-contain-
  this-sender (non-NANP). A consumer reading 0.0 as "clean" is drawing a
  conclusion the code does not support. The trace distinguishes all three; the
  score does not. `reason_codes()` emits a coverage code for the gated case so
  the degraded coverage is self-describing in the output.
* STEP 5 REGION HINT is hardcoded "US". `PhoneNumberMatcher(text, "US")`, so a
  non-US local number written in a message body is not extracted.
* STEP 5 COST IS UNOBSERVED. Every Section 8c execution to date ran against a
  `phonenumbers` shim (a single compiled regex) rather than the real library,
  which does leniency-based candidate extraction followed by a full
  parse-and-validate per candidate. Step 5 is the ONLY unconditional stage in
  this layer (Steps 1, 2 and 3 are all gated by sender type) and it uses the
  most expensive primitive. Every recorded Section 8c elapsed figure to date
  is shim time and should be treated as a floor, not an estimate.
* NANP CLASSIFICATION IS UNVERIFIED (open item C8). The
  NANP_VALID / NANP_RESERVED / NON_NANP / UNPARSEABLE assignment in Step 1 has
  never been produced by the real `phonenumbers` library, only by the shim.
* PLACEHOLDER REGEX — `^14[12]0\\d{6}$` is the CORRECTED form (correction C1).
  The original shipped as `^1[412]0\\d{6}$`, a digit transposition producing a
  length-9 pattern tested against a length-10 national number, so it matched
  nothing and `is_known_placeholder_artifact` was permanently False, leaving
  decision 21's suppression gate as dead code. Anyone diffing against an older
  copy will see a difference: the NEWER one is correct. Do not revert it.
* DENYLIST PROVENANCE IS VOICE. Every record in the SenderID Denylist derives
  from US call-complaint data (FTC DNC, FCC unwanted calls, a community
  blocklist), with `cross_channel_assumption: true` on each record unless an
  FCC sighting carries `call_message_type == "Text Message"`. Canadian area
  codes are ~0.39% of records against ~5.5% of NANP area codes, so the sender
  layer's denylist arm is effectively US-only.
* `confidence` IS NEVER CONSULTED. It is null on every record in both the
  prototype and full files. The publisher's own notes state the scoring module
  MUST NOT treat null as 0. Decision 35's presence-based design satisfies that
  by not reading the field at all, which is stronger than reading it and
  handling null — there is no code path to get wrong. `assert_confidence_unset`
  makes that structural rather than conventional.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import phonenumbers  # hard dependency, as Section 3 of the notebook requires

import brand_matching

__version__ = "1.0"

SOURCE_SECTION = "Section 8c cells 24-25 (mode1_2_production_notebook_hybridA_v2_1.ipynb)"

# ── Section 8c constants (lifted verbatim from cell 24) ──────────────────────
# Collection-artifact ID pattern: 10-digit sequential-counter placeholders with
# non-existent NANP area codes 141/142 (e.g. 1410100001 ... 1410200526). Found
# across 14 unrelated brands in SmishTank -> pipeline placeholder, not a fraud
# signal. Suppresses R3 to 0.0 unconditionally (decision 21).
# CORRECTION C1 applied — see CARRIED LIMITATIONS above. Do not revert.
PLACEHOLDER_RE = re.compile(r"^14[12]0\d{6}$")

N11_CODES = frozenset({"211", "311", "411", "511", "611", "711", "811", "911"})

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Region hint for body-contact extraction. Hardcoded in the notebook; kept as a
# named constant here so the limitation is visible rather than buried in a call.
CONTACT_EXTRACTION_REGION = "US"

# The complete set of values `classify_sender` can return. Exported as the
# contract for consumers that switch on sender type, so they do not have to
# rediscover it by reading the classifier.
SENDER_TYPES = ("Phone-Number", "Email-to-Text", "Short-Code", "Alphanumeric", "UNKNOWN")

# Sender types for which the phone-keyed Denylist lookup can run at all.
DENYLIST_EVALUABLE_SENDER_TYPES = frozenset({"Phone-Number"})


# ── Reason codes owned by this layer ─────────────────────────────────────────
# Stable, closed, versioned, never reused. They name observable facts.
# Precedence across the whole module output is owned by the runtime classifier;
# the ordering inside REASON_CODE_PRECEDENCE below is this layer's contribution
# to it, ordered by evidential directness (a lookup against a record outranks
# an inference from two sources disagreeing).
CODE_SENDER_DENYLISTED = "SENDER_DENYLISTED"
CODE_BODY_CONTACT_DENYLISTED = "BODY_CONTACT_DENYLISTED"
CODE_SENDER_BRAND_MISMATCH = "SENDER_BRAND_MISMATCH"
CODE_SENDER_BRAND_MULTIPLICITY = "SENDER_BRAND_MULTIPLICITY"
CODE_SENDER_DENYLIST_NOT_EVALUABLE = "SENDER_DENYLIST_NOT_EVALUABLE"
CODE_SENDER_PLACEHOLDER_SUPPRESSED = "SENDER_PLACEHOLDER_SUPPRESSED"

# PROVISIONAL — these two were added during the lift and have NOT been
# ratified against the output contract's reason-code register. Reason codes are
# specified as closed, finite, versioned and never reused (they are the join key
# across detector, copy table, event store, adjudication and analytics), so
# adding one unilaterally is a decision for whoever owns that register, not for
# this module. Both are in `reason_codes()` output today; ratify or drop before
# anything downstream joins on them.
#   * SENDER_DENYLIST_NOT_EVALUABLE — serves the degraded-coverage requirement
#     (a response must say a check did not run rather than return a thin result
#     that looks complete). Low risk: names an observable fact about coverage.
#   * SENDER_PLACEHOLDER_SUPPRESSED — higher risk. "SUPPRESSED" is internal
#     pipeline language in a field that may leave the building, which the output
#     contract prohibits, and it describes our own processing rather than an
#     observable property of the message. Candidate resolutions: rename to
#     something message-facing, or demote it to trace-only (the trace is audit
#     output, the rendered reason is product output — same event, two artefacts).
PROVISIONAL_REASON_CODES = (
    CODE_SENDER_DENYLIST_NOT_EVALUABLE,
    CODE_SENDER_PLACEHOLDER_SUPPRESSED,
)

REASON_CODE_PRECEDENCE = (
    CODE_SENDER_DENYLISTED,
    CODE_BODY_CONTACT_DENYLISTED,
    CODE_SENDER_BRAND_MISMATCH,
    CODE_SENDER_BRAND_MULTIPLICITY,
    CODE_SENDER_PLACEHOLDER_SUPPRESSED,
    CODE_SENDER_DENYLIST_NOT_EVALUABLE,
)

# Timing stage keys, in execution order.
TIMING_STAGES = (
    "step0_classify_sender",
    "step1_nanp_validity",
    "step2_brand_mismatch",
    "step3_denylist",
    "step4_aggregate",
    "step5_extract",
    "step5_lookup",
    "reason_codes",
    "total",
)

# The 13 verdict fields the notebook's `_sid_process_one` returns, in order.
VERDICT_FIELDS = (
    "sender_type",
    "sender_format_category",
    "country_code",
    "is_known_placeholder_artifact",
    "brand_domain_mismatch_a",
    "brand_domain_mismatch_b",
    "brand_domain_mismatch",
    "sender_brand_multiplicity",
    "feature1_applicable",
    "denylist_hit",
    "senderid_r3_score",
    "ovr_contact_denylist",
    "senderid_trace",
)

# Stubbed shape, lifted from cell 25's `_stub`. For callers with no sender field
# at all. Use `stub_result()` rather than this template directly: the output
# contract requires an IDENTICAL shape for every message classified, so a stub
# must carry the two additive keys as well, or a consumer iterating a mixed
# batch hits a KeyError on exactly the rows that were already degraded.
_STUB_VERDICT: dict[str, Any] = {
    "sender_type": None,
    "sender_format_category": None,
    "country_code": None,
    "is_known_placeholder_artifact": False,
    "brand_domain_mismatch_a": False,
    "brand_domain_mismatch_b": False,
    "brand_domain_mismatch": False,
    "sender_brand_multiplicity": False,
    "feature1_applicable": False,
    "denylist_hit": False,
    "senderid_r3_score": 0.0,
    "ovr_contact_denylist": False,
    "senderid_trace": {"note": "sender unavailable — SenderID layer stubbed"},
}


def stub_result(note: str = "sender unavailable — SenderID layer stubbed") -> dict:
    """
    A fresh stub record with the SAME key set `process_one` returns.

    Timings are zero rather than absent: the stages genuinely did not run, and
    a zero that sits beside a coverage note reads correctly, whereas a missing
    key breaks any consumer that assumes a uniform shape.
    """
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _STUB_VERDICT.items()}
    out["senderid_trace"] = {"note": note}
    out["senderid_timing_ns"] = {stage: 0 for stage in TIMING_STAGES}
    out["senderid_reason_codes"] = [CODE_SENDER_DENYLIST_NOT_EVALUABLE]
    return out


# ── Context ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class SenderIdContext:
    """
    Already-loaded reference data for the SenderID Verdict layer.

    Constructed by the reference-data provider, NOT by this module. The module
    performs no file I/O, decompression, or path resolution — matching
    `url_verdict_v2_1.py`, which contains zero `open()` calls.

    `records` is the UNWRAPPED mapping, i.e. the `["records"]` member of the
    Denylist document, keyed by E.164. Handing over the whole document instead
    would make every consumer repeat that unwrap and would break all of them
    on a schema change. Any object satisfying `Mapping[str, dict]` works: a
    plain dict, a lazy mapping, or a database-backed view — the layer only
    calls `.get(key)`.

    `denylist_metadata` carries the document-level fields that have downstream
    consumers: `record_count` (written into the run config, so it is part of
    every run's provenance), `schema_version` and `generated_at` (how you tell
    which Denylist release a result came from). Also the right place for the
    document's own `notes` and `sources` blocks, which document the eligibility
    semantics and the US-only provenance of the rule this module implements.
    """

    records: Mapping[str, dict]
    brand_index: Mapping[str, str]
    compiled_matchers: Sequence[tuple]
    domain_map: Mapping[str, set]
    stoplist: frozenset = brand_matching.DEFAULT_SENDER_TEXT_STOPLIST
    denylist_metadata: Mapping[str, Any] = field(default_factory=dict)
    denylist_variant: str = "unknown"

    def describe(self) -> dict[str, Any]:
        """Provenance snapshot for a run manifest."""
        return {
            "senderid_verdict_version": __version__,
            "brand_matching_version": brand_matching.__version__,
            "vocabulary_source_module": brand_matching.SOURCE_MODULE_NAME,
            "vocabulary_source_version": brand_matching.SOURCE_MODULE_VERSION,
            "denylist_variant": self.denylist_variant,
            "denylist_records_loaded": len(self.records),
            "denylist_record_count_declared": self.denylist_metadata.get("record_count"),
            "denylist_schema_version": self.denylist_metadata.get("schema_version"),
            "denylist_generated_at": self.denylist_metadata.get("generated_at"),
            "brand_index_variants": len(self.brand_index),
            "brand_index_canonical_brands": len(set(self.brand_index.values())),
            "domain_map_brands": len(self.domain_map),
            "contact_extraction_region": CONTACT_EXTRACTION_REGION,
            "placeholder_pattern": PLACEHOLDER_RE.pattern,
        }


def build_context(
    denylist_document: Mapping[str, Any],
    brand_canonical_map: Mapping[str, Any],
    curated_domains: Mapping[str, Any],
    *,
    denylist_variant: str = "unknown",
    stoplist: Optional[frozenset] = None,
) -> SenderIdContext:
    """
    Build a `SenderIdContext` from already-parsed reference documents.

    Mirrors cell 24's setup: three `brand_matching` calls plus the `["records"]`
    unwrap. Takes parsed documents, never paths — reading and parsing are the
    provider's job, and keeping them out of here is what lets the provider
    swap a plain dict for a lazy mapping without touching this module.

    `build_domain_map` fails fast (ValueError) on a curated-domains entry
    missing `canonical_brand`. That is deliberate and is preserved: a brand
    silently dropped from the domain map means the brand-mismatch override can
    never fire for that brand for the whole run, with no other symptom. Under
    an orchestrator this surfaces as a failed readiness probe rather than a
    quiet fraud-coverage gap behind an apparently healthy pod.
    """
    if "records" not in denylist_document:
        raise KeyError(
            "denylist_document has no 'records' key. Pass the whole Denylist "
            "document (schema v3-aggregated); this function performs the "
            f"unwrap. Keys present: {sorted(denylist_document.keys())}"
        )

    brand_index = brand_matching.build_brand_index(brand_canonical_map)
    compiled = brand_matching.compile_brand_matchers(brand_index)
    domain_map = brand_matching.build_domain_map(curated_domains, brand_canonical_map)

    metadata = {
        k: v for k, v in denylist_document.items() if k != "records"
    }

    return SenderIdContext(
        records=denylist_document["records"],
        brand_index=brand_index,
        compiled_matchers=compiled,
        domain_map=domain_map,
        stoplist=stoplist if stoplist is not None else brand_matching.DEFAULT_SENDER_TEXT_STOPLIST,
        denylist_metadata=metadata,
        denylist_variant=denylist_variant,
    )


def assert_confidence_unset(records: Mapping[str, dict], sample: Optional[int] = None) -> int:
    """
    Load-time guard: assert `confidence` is null on every Denylist record.

    The protection today is documentation plus absence — three comments say do
    not read the field, and nothing reads it. Nothing would fail if a future
    contributor wrote `_rec.get("confidence", 0.0)`, which looks like sensible
    defensive coding and would silently turn "unknown" into "no risk". This
    makes the guarantee structural: the day a Denylist release starts
    populating the field, the run stops and someone reconsiders deliberately
    instead of inheriting a default.

    `sample` caps how many records are checked, for a 438k-record file where a
    full scan at every start-up is not wanted. None checks all.
    Returns the number of records checked.
    """
    checked = 0
    for key in records:
        rec = records[key]
        if rec.get("confidence") is not None:
            raise AssertionError(
                f"Denylist record {key!r} has a non-null 'confidence' "
                f"({rec['confidence']!r}). Decision 35 is presence-based "
                f"specifically because no verifiable scoring methodology "
                f"exists for this field, and the publisher's notes state it "
                f"MUST NOT be treated as 0. A populated confidence field is a "
                f"deliberate decision, not a silent upgrade — stopping."
            )
        checked += 1
        if sample is not None and checked >= sample:
            break
    return checked


def assert_eligibility_fields_agree(
    records: Mapping[str, dict],
    sample: Optional[int] = None,
) -> dict[str, int]:
    """
    Report whether `status == "active"` and `eligible_for_auto_flag` agree.

    They are perfectly correlated in the current snapshot (438,209 active and
    eligible, 205 flagged-for-review and ineligible, zero in either
    off-diagonal cell), but that is a publisher convention, not a schema
    constraint. `eligible_for_auto_flag` encodes evidential provenance —
    government complaint data or an independent confirmation, as against
    spoofing / disputed / unlabelled entries held for manual review — while
    `status` encodes record lifecycle. A future release could keep a disputed
    number active while leaving it ineligible.

    `sample` caps how many records are checked, matching
    `assert_confidence_unset`, so a 438k-record file need not be fully scanned
    at every start-up.

    Counting only; raises nothing. The AND in `lookup_denylist` is the
    protection. This exists so a divergence is visible in the run manifest
    rather than discovered by a reader of the output months later.
    """
    counts = {"active_and_eligible": 0, "active_not_eligible": 0,
              "inactive_but_eligible": 0, "neither": 0, "records_checked": 0}
    for key in records:
        rec = records[key]
        active = rec.get("status") == "active"
        eligible = bool(rec.get("eligible_for_auto_flag", False))
        if active and eligible:
            counts["active_and_eligible"] += 1
        elif active:
            counts["active_not_eligible"] += 1
        elif eligible:
            counts["inactive_but_eligible"] += 1
        else:
            counts["neither"] += 1
        counts["records_checked"] += 1
        if sample is not None and counts["records_checked"] >= sample:
            break
    return counts


# ── Step 0 — Sender Classification (verbatim from cell 25) ───────────────────

def classify_sender(sender: str) -> str:
    """
    Classify raw sender into one of four SenderType categories.
    Order: Email-to-Text (@ unambiguous) -> Short-Code (5-6 digits) ->
    Alphanumeric (contains letters, not phone-pattern) -> Phone-Number (default).
    """
    if not isinstance(sender, str) or not sender.strip():
        return "UNKNOWN"
    s = sender.strip()
    if "@" in s:
        return "Email-to-Text"
    _digits = re.sub(r"[\s\-\(\)\+\.]", "", s)
    if re.fullmatch(r"\d{5,6}", _digits):
        return "Short-Code"
    if re.search(r"[A-Za-z]", s):
        return "Alphanumeric"
    return "Phone-Number"


# ── Step 1 — Feature 4, NANP/Country-Code Validity (verbatim) ────────────────

def classify_phone(sender: str) -> dict:
    """
    Feature 4: validate NANP format using the phonenumbers library (decision 34).
    Categories: NANP_VALID, NANP_RESERVED, NANP_PLACEHOLDER, NON_NANP, UNPARSEABLE.
    Placeholder check runs on raw digits before phonenumbers parsing.

    UNVERIFIED (open item C8): this assignment has only ever been produced by a
    shim, never by the real library.
    """
    _out = {"sender_format_category": "UNPARSEABLE",
            "country_code": None,
            "is_known_placeholder_artifact": False}
    _raw_digits = re.sub(r"[^0-9]", "", sender)
    _national = (_raw_digits[1:] if (_raw_digits.startswith("1") and len(_raw_digits) == 11)
                 else _raw_digits)
    if PLACEHOLDER_RE.fullmatch(_national):
        _out["sender_format_category"] = "NANP_PLACEHOLDER"
        _out["is_known_placeholder_artifact"] = True
        return _out
    _parsed = None
    for _cand in (sender.strip(), f"+{_raw_digits}", f"+1{_national}"):
        try:
            _p = phonenumbers.parse(_cand, None)
            if phonenumbers.is_valid_number(_p):
                _parsed = _p
                break
        except Exception:
            continue
    if _parsed is None:
        return _out
    _out["country_code"] = _parsed.country_code
    if _parsed.country_code != 1:
        _out["sender_format_category"] = "NON_NANP"
        return _out
    _nat_str = str(_parsed.national_number)
    if (_nat_str[:3] if len(_nat_str) >= 3 else "") in N11_CODES:
        _out["sender_format_category"] = "NANP_RESERVED"
        return _out
    _out["sender_format_category"] = "NANP_VALID"
    return _out


# ── Step 2 helper — domain-mismatch check (verbatim; global -> param) ────────

def check_domain_mismatch(brand_name: str, sender_etld1: str, domain_map: Mapping[str, set]) -> bool:
    """
    True if brand IS in domain_map but sender_etld1 is NOT in its verified set.
    False if brand has no domain_map entry (unknown brand — cannot confirm mismatch).
    """
    if brand_name not in domain_map:
        return False
    return sender_etld1 not in domain_map[brand_name]


# ── Step 3 helpers — E.164 normalisation and Denylist lookup (verbatim) ──────

def normalize_e164(sender: str) -> Optional[str]:
    """Normalize Phone-Number sender to E.164 for Denylist lookup. Returns None on failure."""
    _raw = re.sub(r"[^0-9]", "", sender)
    _national = _raw[1:] if (_raw.startswith("1") and len(_raw) == 11) else _raw
    for _cand in (sender.strip(), f"+{_raw}", f"+1{_national}"):
        try:
            _p = phonenumbers.parse(_cand, None)
            if phonenumbers.is_valid_number(_p):
                return phonenumbers.format_number(_p, phonenumbers.PhoneNumberFormat.E164)
        except Exception:
            continue
    return None


def lookup_denylist(key: str, records: Mapping[str, dict]) -> bool:
    """
    O(1) Denylist membership check (decision 35 — presence-based only).
    Requires status == 'active' AND eligible_for_auto_flag == True.

    `confidence` is null on EVERY record in both the prototype and the full
    file and must never be coerced to 0.0 — it is deliberately not consulted
    here. Both conditions are required even though the two fields are
    perfectly correlated in the current snapshot: `eligible_for_auto_flag` is
    the semantically load-bearing gate (evidential provenance),
    `status` is record lifecycle, and the correlation is a publisher
    convention that a future release could break. The redundancy is
    deliberate — do not simplify it to one condition.
    """
    _rec = records.get(key)
    if _rec is None:
        return False
    return (_rec.get("status") == "active"
            and bool(_rec.get("eligible_for_auto_flag", False)))


# ── Step 5 helper — R8 contact extraction (verbatim) ─────────────────────────

def extract_contact_candidates(text: str) -> list:
    """
    R8 pre-LLM: extract all phone numbers (E.164-normalised) and email
    addresses from the message body directly (not from LLM output).
    check-all-worst-wins applied by the caller.

    UNCONDITIONAL — unlike Steps 1-3 there is no sender-type gate and no early
    exit on short messages, and `PhoneNumberMatcher` is the most expensive
    primitive in this layer. This is the stage most likely to dominate
    per-message cost, and its real cost has never been observed.
    """
    _candidates = []
    for _m in phonenumbers.PhoneNumberMatcher(text, CONTACT_EXTRACTION_REGION):
        try:
            _e164 = phonenumbers.format_number(_m.number, phonenumbers.PhoneNumberFormat.E164)
            _candidates.append(_e164)
        except Exception:
            pass
    for _m in EMAIL_RE.finditer(text):
        _candidates.append(_m.group())
    return _candidates


# ── Main per-message entry point ─────────────────────────────────────────────

def process_one(sender: str, message: str, ctx: SenderIdContext) -> dict:
    """
    Apply the full SenderID Verdict pipeline (Steps 0-5) to one message.

    Replaces the notebook's `_sid_process_one(row)`. Takes the two fields the
    iOS contract supplies rather than a DataFrame row; `receiverISOCountryCode`
    is not read by this layer (decision 30 — stub/no-op pass-through) and so is
    not a parameter.

    Side-effect free. Returns the notebook's 13 verdict fields unchanged, plus
    two additive keys: `senderid_timing_ns` and `senderid_reason_codes`.

    Timing note: the stage timers are nanosecond `perf_counter_ns` deltas taken
    inline. They add a fixed handful of nanoseconds per stage, which is
    negligible against `PhoneNumberMatcher` but is NOT negligible against the
    cheapest stages — Step 0 on an empty sender is a string check. Treat the
    cheap stages' figures as upper bounds.
    """
    _t_total_start = time.perf_counter_ns()
    _timing: dict[str, int] = {}

    _sender = str(sender) if sender is not None else ""
    _message = str(message) if message is not None else ""
    _trace: dict[str, Any] = {}

    # Step 0: Sender Classification
    _t = time.perf_counter_ns()
    _stype = classify_sender(_sender)
    _trace["sender_type"] = _stype
    _timing["step0_classify_sender"] = time.perf_counter_ns() - _t

    # Step 1: Feature 4 (Phone-Number only)
    _t = time.perf_counter_ns()
    _format_cat = None
    _country_code = None
    _placeholder = False
    if _stype == "Phone-Number":
        _f4 = classify_phone(_sender)
        _format_cat = _f4["sender_format_category"]
        _country_code = _f4["country_code"]
        _placeholder = _f4["is_known_placeholder_artifact"]
        _trace["feature4"] = _f4
    else:
        _trace["feature4"] = {"note": f"gated: SenderType={_stype!r} — Feature 4 skipped"}
    _timing["step1_nanp_validity"] = time.perf_counter_ns() - _t

    # Step 2: Feature 1 — Brand Mismatch (Email-to-Text only)
    _t = time.perf_counter_ns()
    _bmA = _bmB = _mult = False
    _f1_applicable = (_stype == "Email-to-Text")

    if _f1_applicable:
        # Check A: match_brands(messageBody) vs sender eTLD+1
        _matched_body = brand_matching.match_brands(_message, ctx.compiled_matchers)
        _trace["check_a_matched_brands_body"] = _matched_body
        if _matched_body:
            _sender_domain_raw = _sender.split("@")[-1] if "@" in _sender else _sender
            _sender_etld1 = brand_matching.resolve_owner_domain(f"https://{_sender_domain_raw}")
            _trace["check_a_sender_etld1"] = _sender_etld1
            if _sender_etld1:
                _bmA = any(
                    check_domain_mismatch(_b, _sender_etld1, ctx.domain_map)
                    for _b in _matched_body
                )
            else:
                _bmA = True
                _trace["check_a_note"] = "sender eTLD+1 unresolvable — mismatch assumed"
        _trace["brand_domain_mismatch_a"] = _bmA

        # Check B: whole-token Sender text matching
        _sender_brands_b = brand_matching.match_brands_in_sender(
            _sender, ctx.brand_index, ctx.stoplist)   # decision 16 stoplist applied inside
        _trace["check_b_sender_brands"] = _sender_brands_b
        _count_b = len(_sender_brands_b)
        if _count_b == 0:
            pass   # no signal
        elif _count_b == 1:
            _s_domain_raw = _sender.split("@")[-1] if "@" in _sender else _sender
            _etld1_b = brand_matching.resolve_owner_domain(f"https://{_s_domain_raw}")
            _bmB = check_domain_mismatch(_sender_brands_b[0], _etld1_b or "", ctx.domain_map)
            _trace["check_b_brand_mismatch"] = _bmB
        else:
            _mult = True   # 2+ brands -> multiplicity signal (decision 17 Option C)
            _trace["check_b_note"] = f"{_count_b} brands in Sender text — multiplicity signal"
        _trace["brand_domain_mismatch_b"] = _bmB

    _brand_mismatch = _bmA or _bmB   # straight OR (decision 18)
    _trace["brand_domain_mismatch"] = _brand_mismatch
    _timing["step2_brand_mismatch"] = time.perf_counter_ns() - _t

    # Step 3: SenderID Denylist Check (standalone, phone-keyed)
    _t = time.perf_counter_ns()
    _denylist_hit = False
    if _stype == "Phone-Number":
        _e164 = normalize_e164(_sender)
        if _e164:
            _denylist_hit = lookup_denylist(_e164, ctx.records)
            _trace["denylist_key"] = _e164
            _trace["denylist_hit"] = _denylist_hit
        else:
            _trace["denylist_note"] = "E.164 normalization failed — lookup skipped"
    else:
        _trace["denylist_note"] = (
            f"Denylist is phone-keyed — SenderType={_stype!r} — lookup skipped"
        )
    _timing["step3_denylist"] = time.perf_counter_ns() - _t

    # Step 4: Aggregate -> R3 (senderrule)
    # CARRIED LIMITATION — this collapses three distinct states into 0.0:
    # checked-and-clean, not-checkable (gated sender type), and checked against
    # a table that structurally cannot contain this sender (non-NANP). A
    # consumer reading 0.0 as "clean" draws a conclusion this code does not
    # support. The trace distinguishes all three; the score does not. Under
    # OVR#4 a zero never forces, so no verdict depends on the distinction —
    # only interpretation does.
    _t = time.perf_counter_ns()
    if _placeholder:
        _r3_score = 0.0
        _trace["r3_note"] = "is_known_placeholder_artifact=True -> R3 forced 0.0"
    else:
        _r3_score = 1.0 if (_brand_mismatch or _mult or _denylist_hit) else 0.0
    _timing["step4_aggregate"] = time.perf_counter_ns() - _t

    # Step 5: R8 Contact-Info Pre-LLM -> OVR#3
    # Timed as two stages: extraction is unconditional and expensive, lookup is
    # conditional and near-free. One aggregate would hide which dominates.
    _t = time.perf_counter_ns()
    _contact_candidates = extract_contact_candidates(_message)
    _timing["step5_extract"] = time.perf_counter_ns() - _t
    _trace["contact_candidates"] = _contact_candidates

    _t = time.perf_counter_ns()
    _ovr_contact = False
    if _contact_candidates:
        _ovr_contact = any(lookup_denylist(c, ctx.records) for c in _contact_candidates)
    _trace["ovr_contact_denylist"] = _ovr_contact
    _timing["step5_lookup"] = time.perf_counter_ns() - _t

    _result = {
        "sender_type": _stype,
        "sender_format_category": _format_cat,
        "country_code": _country_code,
        "is_known_placeholder_artifact": _placeholder,
        "brand_domain_mismatch_a": _bmA,
        "brand_domain_mismatch_b": _bmB,
        "brand_domain_mismatch": _brand_mismatch,
        "sender_brand_multiplicity": _mult,
        "feature1_applicable": _f1_applicable,
        "denylist_hit": _denylist_hit,
        "senderid_r3_score": _r3_score,
        "ovr_contact_denylist": _ovr_contact,
        "senderid_trace": _trace,
    }
    # Reason-code derivation is product-level output, not a reporting
    # convenience, so it runs on every message in production and its cost is
    # measured rather than excluded. `total` therefore brackets everything the
    # caller gets, including the record assembly above.
    _t = time.perf_counter_ns()
    _result["senderid_reason_codes"] = reason_codes(_result)
    _timing["reason_codes"] = time.perf_counter_ns() - _t

    _timing["total"] = time.perf_counter_ns() - _t_total_start
    _result["senderid_timing_ns"] = _timing
    return _result


# ── Reason codes (additive; pure read over process_one's output) ─────────────

def reason_codes(result: Mapping[str, Any]) -> list:
    """
    This layer's contribution to the output contract's `reason_codes` array,
    ordered by `REASON_CODE_PRECEDENCE` (evidential directness).

    Codes name observable facts, never conclusions — no code here means "this
    is a scam". Two are honest about their limits: the sender-identity and
    behaviour signals ultimately rest on an extraction model's judgement
    rather than an observation, so they are named for what fired rather than
    for what it proves.

    A coverage code is emitted when the phone-keyed Denylist could not
    meaningfully answer — see `denylist_answered` for the three cases, which
    include a valid non-NANP sender where the lookup runs but the table cannot
    contain it. That makes degraded coverage self-describing in the output
    rather than leaving a consumer to infer it from `sender_type` (which would
    get the non-NANP case wrong), and it does so without adding a schema field
    that would duplicate `feature1_applicable`.
    """
    codes: list[str] = []

    if result.get("denylist_hit"):
        codes.append(CODE_SENDER_DENYLISTED)
    if result.get("ovr_contact_denylist"):
        codes.append(CODE_BODY_CONTACT_DENYLISTED)
    if result.get("brand_domain_mismatch"):
        codes.append(CODE_SENDER_BRAND_MISMATCH)
    if result.get("sender_brand_multiplicity"):
        codes.append(CODE_SENDER_BRAND_MULTIPLICITY)
    if result.get("is_known_placeholder_artifact"):
        codes.append(CODE_SENDER_PLACEHOLDER_SUPPRESSED)
    if not denylist_answered(result):
        codes.append(CODE_SENDER_DENYLIST_NOT_EVALUABLE)

    order = {c: i for i, c in enumerate(REASON_CODE_PRECEDENCE)}
    return sorted(set(codes), key=lambda c: order.get(c, len(order)))


def denylist_answered(result: Mapping[str, Any]) -> bool:
    """
    Did the phone-keyed Denylist meaningfully answer for this sender?

    False in three distinct cases, all of which Step 4 collapses into a 0.0
    score that is indistinguishable from checked-and-clean:

      1. GATED — sender type is not Phone-Number, so Step 3 never ran at all
         (Email-to-Text, Short-Code, Alphanumeric, UNKNOWN).
      2. NOT NORMALISABLE — Phone-Number sender whose E.164 normalisation
         failed, so no key existed to look up.
      3. OUT OF COVERAGE — a valid non-NANP number. The lookup runs and
         misses, but the table is keyed on NANP numbers sourced from US
         complaint bodies, so it structurally cannot hold this sender. A miss
         here is not evidence of anything.

    Case 3 is the one that is easy to get wrong: `sender_type` reads
    "Phone-Number" and a lookup genuinely executed, so a coverage test based
    on sender type alone reports the sender as checked. The trace records
    which of the three applies; this returns the single bit a consumer needs.
    """
    if result.get("sender_type") not in DENYLIST_EVALUABLE_SENDER_TYPES:
        return False
    if result.get("sender_format_category") == "NON_NANP":
        return False
    trace = result.get("senderid_trace") or {}
    return "denylist_key" in trace


def overrides_fired(result: Mapping[str, Any]) -> dict[str, bool]:
    """
    Which override arms this layer raises, by arm, for the runtime's override
    gate and for the per-arm counters.

    OVR#3 comes from Step 5's body scan; OVR#4's three sub-paths come from
    Steps 1-4 over the sender. Kept as distinct arms rather than collapsed to a
    boolean because the counters keep combinations distinct, and because "a
    hard rule said so" and "the ensemble said so" are different evidentiary
    claims that must weight differently in adjudication.

    IMPORTANT — the arms are COUNTERS, not the decision. OVR#4 fires on
    `senderid_r3_score > 0.0`, and Step 4 forces that score to 0.0 whenever
    `is_known_placeholder_artifact` is True, regardless of any arm. So an arm
    can read True while OVR#4 does not fire. `OVR4_fires` is the deciding
    value and is what an override gate must branch on; the arms are for
    per-arm attribution only.

    (In the current corpus that divergence is unreachable: placeholder
    suppression requires a Phone-Number sender, the two brand arms require
    Email-to-Text, and a 141/142 placeholder is not a valid NANP number so it
    cannot normalise to a Denylist key. It is reported anyway because the code
    permits it and a future placeholder pattern might not be invalid.)
    """
    r3 = result.get("senderid_r3_score") or 0.0
    arms = {
        "OVR3_body_contact_denylist": bool(result.get("ovr_contact_denylist")),
        "OVR4a_brand_domain_mismatch": bool(result.get("brand_domain_mismatch")),
        "OVR4b_sender_brand_multiplicity": bool(result.get("sender_brand_multiplicity")),
        "OVR4c_sender_denylist_hit": bool(result.get("denylist_hit")),
    }
    arms["OVR4_fires"] = r3 > 0.0
    arms["OVR4_suppressed_by_placeholder"] = (
        bool(result.get("is_known_placeholder_artifact"))
        and any(arms[k] for k in ("OVR4a_brand_domain_mismatch",
                                  "OVR4b_sender_brand_multiplicity",
                                  "OVR4c_sender_denylist_hit"))
    )
    return arms


def process_many(
    rows: Iterable[tuple],
    ctx: SenderIdContext,
) -> list:
    """
    Convenience batch wrapper: `rows` yields `(sender, message)` pairs.

    Provided so a batch caller does not reimplement the loop, NOT as the
    production path — the runtime designs call `process_one` once per message,
    which is what the per-message latency figures must measure. A batch loop
    amortises warm-up and cache effects across rows and cannot produce a
    per-message distribution.
    """
    return [process_one(s, m, ctx) for s, m in rows]
