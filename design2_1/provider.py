"""
Reference-data provider (D-07) with a per-set load decomposition (D-14).

The provider is NOT uniform. Four sets are read-only within a run; the
blacklist is mutable and lives behind `BlacklistWorkingCopy`, which mirrors
`url_verdict.process_batch`'s working-copy applier exactly so a per-message
caller sees the same second-sighting escalation the notebook does.

D-09 is enforced by structure: nothing in this module can write the
blacklist version chain. Mutations accumulate in memory and in
`mutation_log`; persisting them anywhere is the caller's choice, and the
harness writes them only under its own output directory.

Load stages, timed per set and never totalled (D-14):

    set              read   parse   index                       compile
    whitelist        yes    yes     list -> dict by domain      --
    blacklist        yes    yes     ["records"] -> dict          --
    brand map        yes    yes     build_brand_index            compile_brand_matchers
    curated domains  yes    yes     build_domain_map             --
    SenderID denylist yes   yes     ["records"] unwrap only      --

The brand stages are called individually rather than through
`senderid_verdict.build_context()`, which would merge index and compile
into one untimed step. The resulting matchers and domain map are shared by
the URL and SenderID layers, so nothing is built twice.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import _paths  # noqa: F401
from .config import RuntimeConfig

import brand_matching
import senderid_verdict
import url_verdict_v2_1 as url_verdict

LOAD_STAGES = ("read", "parse", "index", "compile")


class GuardFailure(RuntimeError):
    """A load-time guard refused to let the run proceed."""


class BlacklistWorkingCopy:
    """
    The blacklist as one run sees it: the pinned starting state plus every
    mutation applied so far in this process (read-your-own-writes).

    `apply()` reproduces `url_verdict_v2_1.process_batch` lines 692-704
    verbatim, including the `{**old_record, ...}` merge: this copy holds full
    records, so the merge is lossless here (see §3.1's write-path trap for why
    a projected copy would not be).
    """

    def __init__(self, pinned_records: dict, source_name: str):
        self._pinned = pinned_records
        self.source_name = source_name
        self.records: dict = dict(pinned_records)   # shallow copy, as process_batch does
        self.mutation_log: list = []

    def apply(self, mutation: Optional[dict]) -> None:
        if mutation is None:
            return
        domain = mutation["domain"]
        if mutation["type"] == "increment":
            old_record = self.records[domain]
            self.records[domain] = {
                **old_record,
                "counter": mutation["new_counter"],
                "last_flagged": mutation["date"],
            }
        elif mutation["type"] == "new_record":
            self.records[domain] = mutation["record"]
        self.mutation_log.append(mutation)

    def reset(self) -> None:
        """Return to the pinned starting state (e.g. between measurement passes)."""
        self.records = dict(self._pinned)
        self.mutation_log = []


@dataclass
class ReferenceData:
    whitelist: dict
    blacklist: BlacklistWorkingCopy
    brand_canonical_map: dict
    curated_domains: dict
    brand_index: dict
    compiled_matchers: list
    domain_map: dict
    senderid_ctx: senderid_verdict.SenderIdContext
    load_timings_ns: dict = field(default_factory=dict)
    guards: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


def _timed(timings: dict, stage: str, fn, *args):
    t0 = time.perf_counter_ns()
    out = fn(*args)
    timings[stage] = time.perf_counter_ns() - t0
    return out


def _read_parse(path: Path, timings: dict) -> Any:
    raw = _timed(timings, "read", Path(path).read_bytes)
    parsed = _timed(timings, "parse", json.loads, raw)
    del raw
    return parsed


def _scalar_metadata(doc: Any) -> dict:
    if not isinstance(doc, dict):
        return {}
    return {k: v for k, v in doc.items() if not isinstance(v, (list, dict))}


def probe_url_verdict(gate_scope: str) -> dict:
    """
    Notebook cell 6's capability probe. `non_whitelisted` is only safe on a
    module with the v2.1 URL pattern; probing for symbols (rather than
    parsing `__version__`) still catches a truncated or hand-edited file.
    """
    has_sender_fns = all(hasattr(url_verdict, f) for f in
                         ("tokenize_sender_text", "match_brands_in_sender"))
    has_v21_fns = all(hasattr(url_verdict, f) for f in
                      ("BARE_DOMAIN_TLDS", "VALID_GATE_SCOPES", "_REASONS"))
    if not has_sender_fns:
        raise GuardFailure("url_verdict lacks tokenize_sender_text / match_brands_in_sender "
                           "— the SenderID layer requires url_verdict >= 2.0")
    if gate_scope == "non_whitelisted" and not has_v21_fns:
        raise GuardFailure("gate_scope='non_whitelisted' requires url_verdict >= 2.1 "
                           "(BARE_DOMAIN_TLDS, VALID_GATE_SCOPES, _REASONS)")
    if gate_scope not in url_verdict.VALID_GATE_SCOPES:
        raise GuardFailure(f"gate_scope {gate_scope!r} not in url_verdict.VALID_GATE_SCOPES")
    return {
        "url_verdict_module": url_verdict.__name__,
        "url_verdict_version": getattr(url_verdict, "__version__", None),
        "has_sender_fns": has_sender_fns,
        "has_v21_fns": has_v21_fns,
    }


def load_reference_data(config: RuntimeConfig) -> ReferenceData:
    timings: dict[str, dict[str, Optional[int]]] = {}
    provenance: dict[str, Any] = {}

    # ── Whitelist: JSON list -> dict by domain ───────────────────────────────
    t = timings["whitelist"] = dict.fromkeys(LOAD_STAGES)
    wl_doc = _read_parse(config.whitelist_path, t)
    whitelist = _timed(t, "index", lambda d: {r["domain"]: r for r in d}, wl_doc)
    provenance["whitelist"] = {"file": config.whitelist_path.name,
                               "records_in_file": len(wl_doc), "records_indexed": len(whitelist)}
    del wl_doc

    # ── Blacklist: envelope + list under "records" -> dict by domain ─────────
    t = timings["blacklist"] = dict.fromkeys(LOAD_STAGES)
    bl_doc = _read_parse(config.blacklist_path, t)
    bl_records = _timed(t, "index", lambda d: {r["domain"]: r for r in d["records"]}, bl_doc)
    provenance["blacklist"] = {"file": config.blacklist_path.name,
                               **_scalar_metadata(bl_doc), "records_indexed": len(bl_records)}
    del bl_doc
    blacklist = BlacklistWorkingCopy(bl_records, config.blacklist_path.name)

    # ── Brand canonical map: index + the only compile stage ─────────────────
    t = timings["brand_canonical_map"] = dict.fromkeys(LOAD_STAGES)
    bcm = _read_parse(config.brand_canonical_map_path, t)
    brand_index = _timed(t, "index", brand_matching.build_brand_index, bcm)
    compiled = _timed(t, "compile", brand_matching.compile_brand_matchers, brand_index)
    provenance["brand_canonical_map"] = {"file": config.brand_canonical_map_path.name,
                                         **_scalar_metadata(bcm),
                                         "variants": len(brand_index),
                                         "canonical_brands": len(set(brand_index.values()))}

    # ── Curated domains: combined with the brand map into brand -> domains ──
    # build_domain_map fails hard on an entry missing canonical_brand; that is
    # preserved (a silently dropped brand disables OVR#2 for it all run).
    t = timings["curated_domains"] = dict.fromkeys(LOAD_STAGES)
    cdom = _read_parse(config.curated_domains_path, t)
    domain_map = _timed(t, "index", brand_matching.build_domain_map, cdom, bcm)
    provenance["curated_domains"] = {"file": config.curated_domains_path.name,
                                     **_scalar_metadata(cdom),
                                     "entries": len(cdom.get("entries", [])),
                                     "brands_mapped": len(domain_map),
                                     "domains_mapped": sum(len(v) for v in domain_map.values())}

    # ── SenderID denylist: already lookup-shaped, unwrap only (D-08) ────────
    t = timings["senderid_denylist"] = dict.fromkeys(LOAD_STAGES)
    sid_doc = _read_parse(config.senderid_db_path, t)
    if "records" not in sid_doc:
        raise KeyError(f"{config.senderid_db_path.name} has no 'records' key")
    sid_records = _timed(t, "index", lambda d: d["records"], sid_doc)
    sid_metadata = {k: v for k, v in sid_doc.items() if k != "records"}
    del sid_doc
    provenance["senderid_denylist"] = {"file": config.senderid_db_path.name,
                                       **_scalar_metadata(sid_metadata),
                                       "records_loaded": len(sid_records),
                                       "decompression": "offline (pre-expanded .gz, 19.2x) — not in load figure"}

    ctx = senderid_verdict.SenderIdContext(
        records=sid_records,
        brand_index=brand_index,
        compiled_matchers=compiled,
        domain_map=domain_map,
        denylist_metadata=sid_metadata,
        denylist_variant=config.senderid_db_variant,
    )

    # ── Load-time guards (§6 "run the two load-time guards") ────────────────
    guards: dict[str, Any] = {}
    t0 = time.perf_counter_ns()
    guards["url_verdict_probe"] = probe_url_verdict(config.gate_scope)
    if config.gate_scope == "non_whitelisted" and not whitelist:
        raise GuardFailure("gate_scope='non_whitelisted' forces every non-whitelisted domain; "
                           "it requires a loaded, non-empty whitelist")
    try:
        guards["confidence_unset_checked"] = senderid_verdict.assert_confidence_unset(sid_records)
    except AssertionError as e:
        raise GuardFailure(str(e)) from e
    guards["eligibility_agreement"] = senderid_verdict.assert_eligibility_fields_agree(sid_records)
    timings["load_time_guards"] = {"total": time.perf_counter_ns() - t0}

    provenance["senderid_context"] = ctx.describe()
    provenance["gate_scope"] = config.gate_scope

    return ReferenceData(
        whitelist=whitelist,
        blacklist=blacklist,
        brand_canonical_map=bcm,
        curated_domains=cdom,
        brand_index=brand_index,
        compiled_matchers=compiled,
        domain_map=domain_map,
        senderid_ctx=ctx,
        load_timings_ns=timings,
        guards=guards,
        provenance=provenance,
    )
