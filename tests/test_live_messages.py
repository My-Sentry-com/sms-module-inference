"""
The live smoke test's built-in messages (helpers.LIVE_MESSAGES, D2_1i-18), checked WITHOUT Claude:
they load as a labelled dataset, and the URL gate routes them as test_live_smoke.py expects. This
runs on every `pytest`, so a change to the whitelist or the gate that would break the live test's
assumptions shows up without spending API credit.
"""

from __future__ import annotations

from inference.dataset import load_dataset
from inference.labels import LabelMapping
from inference.settings import EXTRACTION_ATTEMPTS_PER_MESSAGE, PipelineSettings

from helpers import LIVE_MESSAGES, LIVE_OVERRIDE_ID, LIVE_WHITELISTED_URL_ID, write_live_dataset


def test_built_in_messages_load_as_a_labelled_dataset(tmp_path):
    path = write_live_dataset(tmp_path / "live.csv")
    ds = load_dataset(PipelineSettings(dataset_path=path).resolved(), LabelMapping())
    ids = [p["event_id"] for p in ds.payloads]
    assert ids == [m["dataset_row_id"] for m in LIVE_MESSAGES] and len(set(ids)) == 5
    assert {ds.labels[i]["mapped"] for i in ids} == {0, 1}                  # both classes present
    assert len(ids) * EXTRACTION_ATTEMPTS_PER_MESSAGE == 15                 # the live test's spend ceiling


def test_url_gate_routes_the_built_in_messages(classifier):
    """Null extraction: only the deterministic URL arm can fire, which is what the live test relies on."""
    try:
        recs = {m["dataset_row_id"]: classifier.classify(m["sender"], m["message"], m["receiverISOCountryCode"],
                                                         event_id=m["dataset_row_id"])
                for m in LIVE_MESSAGES}
    finally:
        classifier.refdata.blacklist.reset()                               # the working copy accumulates
    over = recs[LIVE_OVERRIDE_ID]
    assert over["decision_path"] == "deterministic_override" and over["override_fired"] is True
    assert over["primary_domain"] == "example.net"
    white = recs[LIVE_WHITELISTED_URL_ID]
    assert white["primary_domain"] == "example.com" and "URL_DOMAIN_WHITELISTED" in white["reason_codes"]
    for i, rec in recs.items():
        if i != LIVE_OVERRIDE_ID:
            assert rec["decision_path"] == "ensemble_vote" and rec["override_fired"] is False, i
