"""
D2-08: the optional blacklist lock changes nothing but timing, and makes concurrent
sightings of one domain exact.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from design2_1.classifier import LOCK_WAIT_STAGE, PHASE_B_STAGES

UNKNOWN_URL_MESSAGE = "Your parcel is held. Pay the fee at http://parcel-fee-check-zz.com/pay now"
VOLATILE = ("checked_at", "timing_ns")


def _stable(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in VOLATILE}
    trace = dict(out.get("trace") or {})
    trace.pop("senderid_timing_ns", None)
    out["trace"] = trace
    return out


@pytest.fixture
def lockless(classifier):
    classifier.blacklist_lock = None
    classifier.refdata.blacklist.reset()
    yield classifier
    classifier.blacklist_lock = None
    classifier.refdata.blacklist.reset()


def test_lock_changes_nothing_but_timing(lockless, corpus_rows):
    clf = lockless
    rows = corpus_rows[:150]
    a = [clf.classify(r["sender"], r["message"], r["receiverISOCountryCode"], event_id=i)
         for i, r in enumerate(rows)]
    clf.refdata.blacklist.reset()
    clf.blacklist_lock = threading.Lock()
    b = [clf.classify(r["sender"], r["message"], r["receiverISOCountryCode"], event_id=i)
         for i, r in enumerate(rows)]
    for ra, rb in zip(a, b):
        assert _stable(ra) == _stable(rb)
        if ra["decision_path"] != "not_checked":
            assert set(ra["timing_ns"]) == set(PHASE_B_STAGES)                 # design 1's keys exactly
            assert set(rb["timing_ns"]) == set(PHASE_B_STAGES) | {LOCK_WAIT_STAGE}


def test_lock_makes_concurrent_sightings_exact(lockless):
    clf = lockless
    clf.blacklist_lock = threading.Lock()
    n = 300
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)          # switch threads as often as possible, to provoke the race
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            records = list(pool.map(lambda i: clf.classify("+15555550100", UNKNOWN_URL_MESSAGE, "US", i),
                                    range(n)))
    finally:
        sys.setswitchinterval(old)
    domain = records[0]["primary_domain"]
    assert domain
    bl = clf.refdata.blacklist
    assert bl.records[domain]["counter"] == n
    kinds = [m["type"] for m in bl.mutation_log if m["domain"] == domain]
    assert kinds.count("new_record") == 1 and kinds.count("increment") == n - 1
