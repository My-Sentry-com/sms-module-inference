"""
Per-message URL calls through BlacklistWorkingCopy must match
url_verdict.process_batch over the same messages — the notebook's path.
"""

from __future__ import annotations

import url_verdict_v2_1 as url_verdict

from design2_1.provider import BlacklistWorkingCopy


def test_matches_process_batch(classifier, corpus_rows):
    rd = classifier.refdata
    url_msgs = [r["message"] for r in corpus_rows if url_verdict.extract_first_url(r["message"])][:150]
    # An unseeded domain seen twice: SUSPICIOUS first, BLACKLISTED second.
    fresh = "Your parcel is held, pay at http://design2-1-test-unseen-domain.com/pay now"
    messages = url_msgs + [fresh, "hello no link", fresh] + url_msgs[:20]

    expected, _, expected_log = url_verdict.process_batch(
        messages, rd.whitelist, rd.blacklist._pinned, rd.brand_canonical_map,
        rd.curated_domains)               # the module's default scope, as the classifier calls it (D2_1i-24)

    wc = BlacklistWorkingCopy(rd.blacklist._pinned, "pinned")
    got = []
    for m in messages:
        r = url_verdict.process_one(m, rd.whitelist, wc.records, rd.compiled_matchers,
                                    rd.domain_map)
        wc.apply(r["blacklist_mutation"])
        got.append(r)

    assert got == expected
    assert wc.mutation_log == expected_log
    i1, i2 = messages.index(fresh), len(url_msgs) + 2
    assert got[i1]["url_verdict"] == "SUSPICIOUS" and got[i2]["url_verdict"] == "BLACKLISTED"


def test_pinned_state_never_mutates(classifier):
    rd = classifier.refdata
    before = len(rd.blacklist._pinned)
    classifier.classify("+15555550100", "see http://design2-1-test-other-unseen.com", event_id="p")
    assert len(rd.blacklist._pinned) == before
    assert "design2-1-test-other-unseen.com" in rd.blacklist.records
    rd.blacklist.reset()
    assert "design2-1-test-other-unseen.com" not in rd.blacklist.records
