"""
url_verdict_v2.py — SMS Fraud Detection: URL Verdict Pre-Pass (Architecture C)
Module version: 2.1. v1.0 shipped with Mode 1.1 as url_verdict.py; v2.0 with
Mode 1.2 as url_verdict_v2.py. v2.1 adds the URL-extraction TLD allowlist,
verdict reason strings on every path, and the fail-closed gate scope.
Filename carries the version so both can sit side by side; import as
`import url_verdict_v2_1 as url_verdict` to keep call sites version-agnostic.
v2.0 is purely ADDITIVE over v1.0: tokenize_sender_text(),
match_brands_in_sender(), DEFAULT_SENDER_TEXT_STOPLIST, _SENDER_TOKEN_DELIMS.
All nine v1.0 functions are byte-identical — Mode 1.1 behaviour is unchanged.

Deterministic, LLM-free URL and brand/entity analysis for one SMS message.
Implements the 5-step URL analysis (regex -> eTLD+1 -> whitelist -> blacklist
-> first-seen) and the brand/entity mismatch check, as specified in
mode1_1_architectural_decisions.md (Section 8b).

Standalone by design: this module has no dependency on the Mode 1.1 training
notebook, pandas, or any LLM client. It is meant to be imported both by the
Mode 1.1 notebook (batch path, via process_batch) and by the sibling
smishing-detector project's real-time classification path (via process_one).

--------------------------------------------------------------------------
SCOPE NOTE — resolved spec gap (documented, not a silent deviation)
--------------------------------------------------------------------------
mode1_1_architectural_decisions.md's documented module interface signature
lists only:
    process_one(message_text: str, whitelist: dict, blacklist: dict) -> dict
    process_batch(messages, whitelist_path: str, blacklist_path: str) -> list[dict]

Brand/entity analysis (matched_brands, brand_named, entity_domain_mismatch —
including Hard Override #2) is an equally load-bearing part of Section 8b,
but the signature above has no parameter for brand_canonical_map or
curated_legitimate_domains data. This is treated here as an incomplete
signature in the spec doc rather than a deliberate scope limit, since without
brand data neither function could produce the fields the rest of the
pipeline (Section 9, Section 15's Hard Override #2) depends on.
Resolution: both functions take the brand/domain reference data as
additional required parameters. See mode1_1_README.md ("As-built deviations
from the original spec") for the equivalent note in the project record.

--------------------------------------------------------------------------
Mutation model
--------------------------------------------------------------------------
process_one() is side-effect-free: it never mutates the `blacklist` dict
passed to it. Instead, it returns a `blacklist_mutation` instruction
(an increment or a new-record dict, or None on a CLEARED verdict). The
caller decides whether/when to persist that — process_batch() applies
mutations to its own local working copy (see below) so that a domain
first seen as SUSPICIOUS earlier in the same batch is correctly seen as
BLACKLISTED if it recurs later in the same run; a production real-time
caller would instead apply the mutation to a live datastore per the
Mode 1.1 README's documented "flat JSON -> shared store" production gap.

--------------------------------------------------------------------------
Mode 1.2 addition — Sender-text brand matching (Feature 1, Check B)
--------------------------------------------------------------------------
match_brands_in_sender() / tokenize_sender_text() were added for the
SenderID Verdict layer, which lives in Section 8c of
mode1_2_production_notebook.ipynb (no separate module — an earlier draft
of this note referred to a sibling `senderid_verdict.py` that was never
built; Section 8c is the single implementation site).

They are kept HERE rather than inline in Section 8c so that brand-matching
stays single-sourced per architectural decision 10 (SenderID Verdict
imports url_verdict.py's brand-matching directly rather than maintaining a
second copy). They reuse the same brand_index built by build_brand_index().

This is a genuinely different matching strategy from match_brands() above:
match_brands() does a word-boundary regex scan suited to free-text message
bodies; match_brands_in_sender() does whole-token comparison suited to
short, often-opaque Sender strings (architectural decision 16) — the two
are not interchangeable and are intentionally kept as separate functions
rather than one parameterized one.

Both return sorted(), matching match_brands()'s existing contract, so the
`check_b_sender_brands` audit field in output_10b is order-stable across
runs.
"""
from __future__ import annotations

__version__ = "2.1"

import re
from datetime import date, datetime
from typing import Optional

try:
    import tldextract
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "url_verdict.py requires tldextract (pip install tldextract). "
        "It resolves the eTLD+1 owner domain using the real Public Suffix "
        "List, including the private-domains section, matching the domain "
        "extraction used to build Whitelist_v1.4 and Blacklist_v1.1."
    ) from e


# ── Verdict codes (Section 8b spec) ──────────────────────────────────────────
VERDICT_CODES = {"NO_URL": 0, "CLEARED": -1, "SUSPICIOUS": 1, "BLACKLISTED": 2}

# ── URL detection ─────────────────────────────────────────────────────────────
# Deliberately conservative: catches scheme://, www., and bare domain+TLD
# patterns. Multi-URL handling (extract all, worst verdict wins) is parked
# for v1.2 per the architectural decisions doc — this extracts the FIRST
# match only, matching the documented v1.1 scope.
# ── URL extraction (v2.1) ────────────────────────────────────────────────────
# v2.0 accepted ANY bare domain whose suffix was 2+ letters. Because .you, .it,
# .so, .im, .love, .now and .xxx are all live TLDs, a PSL validity check cannot
# reject them — so missing-space typos were extracted as URLs. Measured on
# hybrid_sms_dataset.csv: 1,305 rows matched, 637 of them bare-domain, and the
# bare matches were overwhelmingly typos — `dinner.msg`, `Tmorrow.pls`,
# `i.ll`, `great.bye`, `tonite.busy`, `k.good`, `calling.Forgot`. 205 HAM rows
# received a spurious URL, which under a fail-closed gate (BLACKLIST_GATE_SCOPE)
# would each become a forced fraud verdict.
#
# v2.1 keeps scheme-bearing and www.-prefixed matches unconditionally, and
# restricts BARE-domain matching to an explicit common-TLD allowlist. Measured
# effect on the same corpus: 1,305 -> 972 matches, dropping 193 HAM and 140
# SPAM. Post-fix distribution is 958 SPAM / 14 HAM.
#
# BARE_DOMAIN_TLDS is deliberately conservative and deliberately a module
# constant rather than a config flag — a message body is not a browser address
# bar, and an SMS that means to send you to a domain almost always writes the
# scheme or the www. A domain on a legitimate but unusual TLD reached without a
# scheme is a miss this trades for a large false-positive reduction. Extend the
# set rather than widening the pattern.
BARE_DOMAIN_TLDS = frozenset({
    # Generic TLDs a legitimate SMS link realistically uses.
    "com", "net", "org", "edu", "gov", "mil", "int",
    "io", "me", "info", "biz", "app", "dev", "tv", "cc", "xyz",
    # NANP deployment markets only.
    "us", "ca",
})
# DELIBERATELY EXCLUDED, with reasons:
#   "co"    — a live TLD, but also the tail of common missing-space typos and
#             one keystroke from ".com", which makes it a favoured lookalike.
#             A genuine .co shortener in SMS almost always carries http://,
#             which _URL_SCHEME_PATTERN catches regardless of this allowlist.
#   "it", "so", "im", "love", "now", "you"
#           — live TLDs that are also English words. These produced the
#             measured false positives ("pain.it", "hello.how", "2.im").
#   ".ng", ".za", ".in", ".sg", ".uk", ".au" and their second-level forms
#           — out of the NANP deployment scope. NOTE: if a non-NANP corpus
#             (e.g. ExAIS) ever re-enters TRAINING, its links would stop being
#             extracted, so the URL layer would see different input in training
#             than in deployment. Not an issue for hybrid_sms_dataset.csv.
#
# Scoped to a NANP US/CA deployment. Widen deliberately, not by loosening the
# pattern — the pattern is what keeps typos out.

_URL_SCHEME_PATTERN = re.compile(
    r"(?:https?://[^\s]+)"
    r"|(?:www\.[^\s]+)",
    re.IGNORECASE,
)

_URL_BARE_PATTERN = re.compile(
    r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}\b(?:/[^\s]*)?",
    re.IGNORECASE,
)

# Retained for backward compatibility with any caller that imported it directly.
# NOT used by extract_first_url() in v2.1 — see the two patterns above.
_URL_PATTERN = re.compile(
    _URL_SCHEME_PATTERN.pattern + "|" + _URL_BARE_PATTERN.pattern,
    re.IGNORECASE,
)


# ── Verdict reasons (v2.1, item 6) ──────────────────────────────────────────
# v2.0 populated a reason only for the override path, and only when an override
# fired — so a CLEARED or NO_URL verdict arrived at the per-message record with
# no explanation of why. Every path now returns url_verdict_reason. Templates
# are module constants so the wording is consistent across callers and greppable
# from an output file back to the code path that produced it.
_REASONS = {
    "NO_URL_NONE_FOUND":  "No URL-like substring in message body",
    "NO_URL_UNRESOLVABLE": "Extracted '{url}' but owner domain could not be resolved",
    "CLEARED":            "Owner domain '{domain}' on whitelist (source: {source})",
    "SUSPICIOUS_FIRST_SEEN": "Owner domain '{domain}' on neither list — first seen {date}",
    "SUSPICIOUS_REPEAT":  "Owner domain '{domain}' on blacklist, hit count {count} below promotion ceiling",
    "BLACKLISTED":        "Owner domain '{domain}' on blacklist (category: {category}) — hard override",
    "GATE_NON_WHITELISTED": "Owner domain '{domain}' not on whitelist — forced by BLACKLIST_GATE_SCOPE='non_whitelisted'",
}


def _bare_domain_tld_allowed(candidate: str) -> bool:
    """True when a scheme-less candidate's suffix is on BARE_DOMAIN_TLDS.

    Checks the two-label suffix first (co.uk) then the single label (com), so
    multi-part suffixes are matched before their final label is considered.
    """
    host = candidate.split("/")[0].strip(".").lower()
    labels = [l for l in host.split(".") if l]
    if len(labels) < 2:
        return False
    if ".".join(labels[-2:]) in BARE_DOMAIN_TLDS:
        return True
    return labels[-1] in BARE_DOMAIN_TLDS


def extract_first_url(text: str) -> Optional[str]:
    """Step 1 — first URL-like substring, or None.

    v2.1: a scheme-bearing or www.-prefixed match wins outright wherever it
    appears. Otherwise the first bare-domain candidate whose suffix is on
    BARE_DOMAIN_TLDS is returned; bare candidates on any other suffix are
    skipped as probable missing-space typos rather than ending the scan, so a
    real domain later in the message is still found.
    """
    if not text:
        return None

    m_scheme = _URL_SCHEME_PATTERN.search(text)
    if m_scheme is not None:
        return m_scheme.group(0)

    for m in _URL_BARE_PATTERN.finditer(text):
        if _bare_domain_tld_allowed(m.group(0)):
            return m.group(0)
    return None


def _extract_first_url_v2_unrestricted(text: str) -> Optional[str]:
    """v2.0 behaviour, retained for A/B measurement of the item-3 fix only.

    Not called by url_verdict(). Use it to quantify what the TLD allowlist
    excludes on a given corpus before trusting the restriction.
    """
    if not text:
        return None
    m = _URL_PATTERN.search(text)
    return m.group(0) if m else None


def resolve_owner_domain(url: str) -> Optional[str]:
    """
    Step 2 — strip scheme/path/query/port, resolve to eTLD+1 via tldextract
    with the PSL private-domains section enabled (tldextract's default).
    Same library/settings used to build Whitelist_v1.4 and Blacklist_v1.1,
    so a domain that collapses to an already-covered eTLD+1 here (e.g.
    about.netflix.com -> netflix.com) behaves consistently with those files.
    Returns None if the URL has no resolvable registrable domain (e.g. it
    IS a bare public suffix, or is malformed).
    """
    ext = tldextract.extract(url)
    if not ext.domain or not ext.suffix:
        return None
    return f"{ext.domain}.{ext.suffix}".lower()


# ── Brand/entity matching ─────────────────────────────────────────────────────

def build_brand_index(brand_canonical_map: dict) -> dict:
    """
    Reverse-lookup index: normalized variant string (lowercased) -> canonical
    brand name. Reads both canonical_groups and proactively_added_groups from
    brand_canonical_map_v12.json (both contribute to the 135-brand total).
    """
    index: dict = {}
    for canonical, variants in brand_canonical_map.get("canonical_groups", {}).items():
        index[canonical.lower()] = canonical
        for v in variants:
            index[v.lower()] = canonical
    for canonical, info in brand_canonical_map.get("proactively_added_groups", {}).items():
        index[canonical.lower()] = canonical
        for v in info.get("raw_variants", []):
            index[v.lower()] = canonical
    return index


def compile_brand_matchers(brand_index: dict) -> list:
    """
    Compile one case-insensitive, word-boundary regex per variant.
    Longest-first ordering is irrelevant for correctness here (each pattern
    is anchored with \\b on both sides, so "TD" won't spuriously match inside
    "TDBank" as a substring) but is kept for readability of match order.
    """
    variants = sorted(brand_index.keys(), key=len, reverse=True)
    return [
        (re.compile(r"\b" + re.escape(v) + r"\b", re.IGNORECASE), brand_index[v])
        for v in variants
    ]


def match_brands(text: str, compiled_matchers: list) -> list:
    """Return sorted, de-duplicated canonical brand names matched in text."""
    if not text:
        return []
    matched = set()
    for pattern, canonical in compiled_matchers:
        if pattern.search(text):
            matched.add(canonical)
    return sorted(matched)


# ── Sender-text brand matching (Mode 1.2, Feature 1 Check B) ─────────────────
# Token boundaries per architectural decision 16: -, @, ., _, whitespace.
_SENDER_TOKEN_DELIMS = re.compile(r"[\-@._\s]+")

# Generic financial/logistical terms that would otherwise match a brand
# variant string as a false positive when Sender text is tokenized (e.g.
# "card" alone matching inside a canonical variant that happens to be a
# single generic word). Decision 16 — validated against SmishTank: raw
# true-distinct-brand multiplicity 6.1% (14/230 Email-to-Text senders)
# before this stoplist; estimated ~1% after (a projection, not yet a
# computed post-stoplist figure — see mode1_2_architectural_decisions.md).
DEFAULT_SENDER_TEXT_STOPLIST = frozenset({
    "card", "online", "bank", "alert", "inc", "mail",
    "services", "secure", "info", "team",
})


def tokenize_sender_text(sender_text: str) -> list:
    """
    Split a Sender string into whole tokens on -, @, ., _, whitespace.
    Empty tokens (consecutive delimiters, leading/trailing delimiters) are
    dropped. Case is NOT normalized here — callers lowercase per-token when
    comparing against brand_index, which is itself all-lowercase keys.
    """
    if not sender_text:
        return []
    return [t for t in _SENDER_TOKEN_DELIMS.split(sender_text) if t]


def match_brands_in_sender(
    sender_text: str,
    brand_index: dict,
    stoplist: frozenset = DEFAULT_SENDER_TEXT_STOPLIST,
) -> list:
    """
    Feature 1, Check B (Mode 1.2, architectural decision 16) — whole-token
    brand matching against a Sender string, NOT the word-boundary regex scan
    match_brands() uses for message bodies.

    Rationale for a separate strategy: Sender strings are short and often
    opaque gateway addresses (e.g. "bofa-rjt@rjt.craftybrid"), where a
    substring/regex scan risks false positives from generic tokens ("card",
    "bank", "inc", etc.) matching incidentally. Whole-token comparison
    against brand_index — after dropping stoplisted generic tokens — was
    validated as the lower-noise approach (see module-level note above).

    Parameters
    ----------
    sender_text : the raw `sender` field.
    brand_index : from build_brand_index() — {lowercased variant: canonical}.
    stoplist    : lowercased generic tokens to exclude before lookup.

    Returns
    -------
    Sorted, de-duplicated list of canonical brand names. Multiplicity in
    this list (len > 1) is itself a signal (architectural decision 17,
    Option C) — the caller decides how to route on count, this function
    only reports which distinct brands survived the filter.
    """
    matched = set()
    for token in tokenize_sender_text(sender_text):
        token_lower = token.lower()
        if token_lower in stoplist:
            continue
        canonical = brand_index.get(token_lower)
        if canonical:
            matched.add(canonical)
    return sorted(matched)


def build_domain_map(curated_domains: dict, brand_canonical_map: Optional[dict] = None) -> dict:
    """
    canonical brand -> set of verified domains, from curated_legitimate_domains.
    If brand_canonical_map is provided, expands domain pools across
    related_brand_links (parent/flanker, same-company regional, publisher/
    product pairs) so e.g. Telus's allowed-domain set also covers Koodo's,
    and vice versa.

    Fails fast (ValueError) on a malformed entry missing "canonical_brand",
    rather than continuing with an incomplete domain_map. This is a
    deliberate choice, not an oversight: a brand silently dropped from
    domain_map means Hard Override #2 can never fire for that brand's
    impersonation messages for the entire run, with no other symptom — a
    quiet fraud-coverage gap behind an apparently successful run. See
    mode1_1_README.md ("Malformed curated-domains entry: fail-fast vs.
    skip-and-log") for the full reasoning, including why skip-and-log was
    rejected for this pipeline's unattended/event-triggered deployment
    target specifically.
    """
    domain_map: dict = {}
    for i, entry in enumerate(curated_domains.get("entries", [])):
        if "canonical_brand" not in entry:
            raise ValueError(
                f"curated_domains entries[{i}] is missing required key "
                f"'canonical_brand'. Entry keys present: {sorted(entry.keys())}. "
                f"Refusing to build an incomplete domain_map — see "
                f"build_domain_map()'s docstring for why this fails fast "
                f"rather than skipping the entry."
            )
        domain_map[entry["canonical_brand"]] = set(entry.get("verified_domains", []))

    if brand_canonical_map:
        for link in brand_canonical_map.get("related_brand_links", []):
            a, b = link.get("brand_a"), link.get("brand_b")
            if a not in domain_map and b not in domain_map:
                continue
            union = domain_map.get(a, set()) | domain_map.get(b, set())
            if a in domain_map:
                domain_map[a] = union
            if b in domain_map:
                domain_map[b] = union

    return domain_map


def _today_str() -> str:
    return date.today().isoformat()


# ── Core per-message evaluation ───────────────────────────────────────────────

# ── Gate-scope default (v2.1) ────────────────────────────────────────────────
# Both entry points default to "blacklisted_only" — v2.0's behaviour — so an
# un-updated caller keeps its existing semantics and nothing changes silently.
# Fail-closed is opt-in, passed explicitly from the notebook's
# BLACKLIST_GATE_SCOPE config.
DEFAULT_GATE_SCOPE = "blacklisted_only"
VALID_GATE_SCOPES = ("blacklisted_only", "non_whitelisted")


def _validate_gate_scope(gate_scope: str) -> str:
    if gate_scope not in VALID_GATE_SCOPES:
        raise ValueError(
            f"gate_scope must be one of {VALID_GATE_SCOPES}, got {gate_scope!r}. "
            "A typo here would silently fall through to blacklisted_only and "
            "disable fail-closed without warning, so this fails fast."
        )
    return gate_scope


def process_one(
    message_text: str,
    whitelist: dict,
    blacklist: dict,
    compiled_brand_matchers: list,
    domain_map: dict,
    gate_scope: str = DEFAULT_GATE_SCOPE,
) -> dict:
    """
    Evaluate one message against the Section 8b pipeline. Side-effect-free —
    does not mutate `whitelist` or `blacklist`.

    Parameters
    ----------
    message_text : the raw SMS text.
    whitelist    : {domain: record} — Whitelist_v1.4 loaded once by the caller.
    blacklist    : {domain: record} — current blacklist state (see module
                   docstring re: mutation model; callers apply mutations
                   themselves rather than passing an already-mutated dict
                   mid-batch unless they intend that, e.g. process_batch()).
    compiled_brand_matchers : from compile_brand_matchers(build_brand_index(...)).
    domain_map   : from build_domain_map(...).

    Returns
    -------
    dict with keys: url_verdict, url_verdict_code, url_verdict_reason,
    url_hard_override,
    url_owner_domain, brand_named, matched_brands, entity_domain_mismatch,
    url_trace, blacklist_mutation (None | {"type": "increment", ...} |
    {"type": "new_record", ...}).
    """
    gate_scope = _validate_gate_scope(gate_scope)
    url = extract_first_url(message_text)
    matched_brands = match_brands(message_text, compiled_brand_matchers)
    brand_named = bool(matched_brands)

    trace = {
        "extracted_url": url,
        "owner_domain": None,
        "verdict": None,
        "matched_list": None,
        "origin_at_hit": None,
        "counter_at_hit": None,
        "threat_category": None,
        "brand": None,
        "source_type": None,
    }

    # ── Step 1: no URL at all ────────────────────────────────────────────────
    if url is None:
        trace["verdict"] = "NO_URL"
        trace["reason"] = _REASONS["NO_URL_NONE_FOUND"]
        return {
            "url_verdict": "NO_URL",
            "url_verdict_code": VERDICT_CODES["NO_URL"],
            "url_verdict_reason": _REASONS["NO_URL_NONE_FOUND"],
            "url_hard_override": False,
            "url_owner_domain": None,
            "brand_named": brand_named,
            "matched_brands": matched_brands,
            "entity_domain_mismatch": False,  # out of scope with no URL to check
            "url_trace": trace,
            "blacklist_mutation": None,
        }

    # ── Step 2: owner domain resolution ──────────────────────────────────────
    owner_domain = resolve_owner_domain(url)
    trace["owner_domain"] = owner_domain

    if owner_domain is None:
        # Malformed / unresolvable URL — extracted_url stays in the trace for
        # audit visibility, but there is no key to check against either list.
        trace["verdict"] = "NO_URL"
        trace["reason"] = _REASONS["NO_URL_UNRESOLVABLE"].format(url=url)
        return {
            "url_verdict": "NO_URL",
            "url_verdict_code": VERDICT_CODES["NO_URL"],
            "url_verdict_reason": _REASONS["NO_URL_UNRESOLVABLE"].format(url=url),
            "url_hard_override": False,
            "url_owner_domain": None,
            "brand_named": brand_named,
            "matched_brands": matched_brands,
            "entity_domain_mismatch": False,
            "url_trace": trace,
            "blacklist_mutation": None,
        }

    mutation = None

    # ── Step 3: whitelist check ───────────────────────────────────────────────
    wl_record = whitelist.get(owner_domain)
    if wl_record is not None:
        brand_source, source_type = None, None
        for src in wl_record.get("sources", []):
            if src.get("type") == "curated_brand":
                brand_source, source_type = src.get("brand"), "curated_brand"
                break
        if source_type is None and wl_record.get("sources"):
            source_type = wl_record["sources"][0].get("type")

        trace.update({
            "verdict": "CLEARED",
            "matched_list": "whitelist",
            "brand": brand_source,
            "source_type": source_type,
        })
        verdict = "CLEARED"
        trace["reason"] = _REASONS["CLEARED"].format(
            domain=owner_domain, source=(source_type or "unspecified"))

    else:
        # ── Step 4: blacklist check ─────────────────────────────────────────
        bl_record = blacklist.get(owner_domain)
        if bl_record is not None:
            trace.update({
                "verdict": "BLACKLISTED",
                "matched_list": "blacklist",
                "origin_at_hit": bl_record.get("origin"),
                "counter_at_hit": bl_record.get("counter", 0),
                "threat_category": bl_record.get("threat_category"),
            })
            verdict = "BLACKLISTED"
            trace["reason"] = _REASONS["BLACKLISTED"].format(
                domain=owner_domain,
                category=(bl_record.get("threat_category") or "unspecified"))
            mutation = {
                "type": "increment",
                "domain": owner_domain,
                "old_counter": bl_record.get("counter", 0),
                "new_counter": bl_record.get("counter", 0) + 1,
                "date": _today_str(),
            }
        else:
            # ── Step 5: first-time-seen ──────────────────────────────────────
            trace.update({"verdict": "SUSPICIOUS", "matched_list": None})
            verdict = "SUSPICIOUS"
            trace["reason"] = _REASONS["SUSPICIOUS_FIRST_SEEN"].format(
                domain=owner_domain, date=_today_str())
            mutation = {
                "type": "new_record",
                "domain": owner_domain,
                "record": {
                    "domain": owner_domain,
                    "origin": "live_traffic",
                    "counter": 1,
                    "threat_category": "smishing/phishing-adjacent -- unverified (first-seen)",
                    "target_brand": None,
                    "status": "unknown",
                    "first_flagged": _today_str(),
                    "last_flagged": _today_str(),
                    "last_checked": _today_str(),
                    "raw_url_sample": [url],
                    "seed_sources": [],
                },
            }

    url_verdict_code = VERDICT_CODES[verdict]
    url_verdict_reason = trace.get("reason")

    # ── Hard Override #1 — gate scope (v2.1, item 5) ─────────────────────────
    # gate_scope is passed in by the caller from BLACKLIST_GATE_SCOPE (Block
    # C-URL). Two values:
    #
    #   "blacklisted_only"  v2.0 behaviour — only a blacklist hit forces the
    #                       verdict. A first-seen domain scores SUSPICIOUS and
    #                       reaches the classifier as a weighted signal.
    #
    #   "non_whitelisted"   fail-closed — ANY domain not on the whitelist
    #                       forces the verdict, so SUSPICIOUS forces too.
    #                       Decided from purpose, not from corpus tuning: this
    #                       is a senior-facing detector where a missed scam
    #                       costs money and a false warning costs a moment.
    #
    # MUST NOT be enabled before the item-3 URL-extraction fix. Under v2.0's
    # pattern, 193 HAM rows in hybrid_sms_dataset.csv carried a typo extracted
    # as a domain; fail-closed would have turned each into a forced fraud
    # verdict. v2.1's TLD allowlist removes those first — see BARE_DOMAIN_TLDS.
    if gate_scope == "non_whitelisted":
        url_hard_override = (verdict in ("BLACKLISTED", "SUSPICIOUS"))
        if verdict == "SUSPICIOUS":
            url_verdict_reason = _REASONS["GATE_NON_WHITELISTED"].format(
                domain=owner_domain)
            trace["reason"] = url_verdict_reason
    else:
        url_hard_override = (verdict == "BLACKLISTED")
    trace["gate_scope"] = gate_scope

    # ── Brand/entity domain-mismatch check (Hard Override #2) ────────────────
    # Only meaningful when a URL exists — with no URL there is no domain to
    # check a brand mention against (out-of-scope by design, per spec).
    entity_domain_mismatch = False
    if brand_named:
        allowed_domains: set = set()
        for b in matched_brands:
            allowed_domains |= domain_map.get(b, set())
        if allowed_domains and owner_domain not in allowed_domains:
            entity_domain_mismatch = True
        # A matched brand absent from domain_map (unresolved_brands.json gap,
        # documented in the README) contributes no allowed domains and so
        # cannot itself force a mismatch here — an accepted, documented gap,
        # not a silent false negative.

    return {
        "url_verdict": verdict,
        "url_verdict_code": url_verdict_code,
        "url_verdict_reason": url_verdict_reason,
        "url_hard_override": url_hard_override,
        "url_owner_domain": owner_domain,
        "brand_named": brand_named,
        "matched_brands": matched_brands,
        "entity_domain_mismatch": entity_domain_mismatch,
        "url_trace": trace,
        "blacklist_mutation": (mutation if verdict != "CLEARED" else None),
    }


def process_batch(
    messages,
    whitelist: dict,
    blacklist: dict,
    brand_canonical_map: dict,
    curated_domains: dict,
    gate_scope: str = DEFAULT_GATE_SCOPE,
) -> tuple:
    """
    Batch entry point used by the Mode 1.1 notebook's Section 8b.

    Applies each message's blacklist_mutation to a LOCAL WORKING COPY of
    `blacklist` as it iterates (not the caller's original dict), so that a
    domain first seen as SUSPICIOUS earlier in the batch is correctly
    BLACKLISTED if it recurs later in the SAME run — matching the spec's
    "next occurrence -> Step 4 -> BLACKLISTED" behavior, at batch scope.
    The original `blacklist` argument is never mutated.

    Returns
    -------
    (results, updated_blacklist, mutation_log)
      results         : list[dict] — one process_one() result per message,
                         same order as `messages`.
      updated_blacklist : dict — working copy with all mutations applied.
                         Compare len(mutation_log) == 0 to decide skip-write.
      mutation_log    : list[dict] — every mutation applied, in order,
                         for output_10's blacklist_mutations block.
    """
    brand_index = build_brand_index(brand_canonical_map)
    compiled = compile_brand_matchers(brand_index)
    domain_map = build_domain_map(curated_domains, brand_canonical_map)

    working_blacklist = dict(blacklist)  # shallow copy — see module docstring
    results = []
    mutation_log = []

    for text in messages:
        result = process_one(text, whitelist, working_blacklist, compiled, domain_map,
                             gate_scope=gate_scope)
        mutation = result.get("blacklist_mutation")
        if mutation is not None:
            domain = mutation["domain"]
            if mutation["type"] == "increment":
                old_record = working_blacklist[domain]
                working_blacklist[domain] = {
                    **old_record,
                    "counter": mutation["new_counter"],
                    "last_flagged": mutation["date"],
                }
            elif mutation["type"] == "new_record":
                working_blacklist[domain] = mutation["record"]
            mutation_log.append(mutation)
        results.append(result)

    return results, working_blacklist, mutation_log
