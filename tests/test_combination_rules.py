"""
The combination rules (D2_1i-23 to D2_1i-27): the explicit table that merges the text verdict and
the URL verdict. Specification: docs/design2_1_inference_combination_rules.md.

These tests are the runnable form of that document:
  * the table covers every (text verdict, URL class) pair, and each row is the documented one;
  * the document's table and RULE_TABLE_VERSION match the code;
  * the URL class is read from what url_verdict_v2_1.py already returns (it is not modified);
  * against the retired gate (gate_scope "non_whitelisted"), only the intended rows changed;
  * end to end through the real classifier and reference data.
"""

from __future__ import annotations

import itertools
import re

import pytest

from design2_1 import combination as comb
from design2_1 import placeholders as ph
from design2_1.classifier import Classifier
from design2_1.matrix import FEATURE_COLS

from conftest import CODE_DIR

SPEC = CODE_DIR / "docs" / "design2_1_inference_combination_rules.md"

T, U = comb.TEXT_VERDICTS, comb.URL_CLASSES

# The documented table, written out by hand: a change to RULE_TABLE must change this too.
EXPECTED = {
    **{(t, comb.URL_BLACKLISTED): (comb.FLAG, comb.R2A_URL_BLACKLISTED) for t in T},
    **{(t, comb.URL_BLACKLISTED_LEARNED): (comb.FLAG, comb.R2B_URL_BLACKLISTED_LEARNED) for t in T},
    **{(t, comb.URL_UNRECOGNIZED): (comb.FLAG, comb.R2C_URL_UNRECOGNIZED) for t in T},
    **{(t, comb.URL_UNRESOLVED): (comb.FLAG, comb.R2D_URL_UNRESOLVED) for t in T},
    (comb.TEXT_FRAUD, comb.URL_CLEARED): (comb.VOTE, comb.R1_TEXT_FRAUD),
    (comb.TEXT_FRAUD, comb.URL_NONE): (comb.VOTE, comb.R1_TEXT_FRAUD),
    (comb.TEXT_BENIGN, comb.URL_CLEARED): (comb.VOTE, comb.R3A_URL_CLEARED),
    (comb.TEXT_BENIGN, comb.URL_NONE): (comb.VOTE, comb.R3B_NO_URL),
    (comb.TEXT_UNAVAILABLE, comb.URL_CLEARED): (comb.DEFER, comb.R5_TEXT_UNAVAILABLE),
    (comb.TEXT_UNAVAILABLE, comb.URL_NONE): (comb.DEFER, comb.R5_TEXT_UNAVAILABLE),
}


# ── The table itself ─────────────────────────────────────────────────────────

def test_table_covers_every_pair_and_nothing_else():
    assert set(comb.RULE_TABLE) == set(itertools.product(T, U))


def test_table_is_the_documented_one():
    assert comb.RULE_TABLE == EXPECTED


def test_every_flagging_class_flags_whatever_the_text_says():
    for t, u in itertools.product(T, comb.URL_FLAGGING):
        assert comb.RULE_TABLE[(t, u)][0] == comb.FLAG


def test_table_version_is_a_16_hex_id():
    assert re.fullmatch(r"[0-9a-f]{16}", comb.RULE_TABLE_VERSION)


# ── decide(): gate precedence, the verdict, the user message ──────────────────

@pytest.mark.parametrize("vote,ok,url", list(itertools.product((0, 1), (True, False), U)))
def test_decide_is_total_and_consistent(vote, ok, url):
    d = comb.decide(majority_vote=vote, extraction_ok=ok, url_cls=url, gate_fired=False)
    outcome, rule = comb.RULE_TABLE[(d.text_verdict, url)]
    assert (d.rule, d.outcome) == (rule, outcome)
    assert d.deterministic == (outcome == comb.FLAG)
    if outcome == comb.FLAG:
        assert d.verdict == "fraud"
    else:                              # VOTE and DEFER: the vote stands (DEFER: the policy decides)
        assert d.verdict == ("fraud" if vote else "benign")


@pytest.mark.parametrize("vote,ok,url", list(itertools.product((0, 1), (True, False), U)))
def test_gate_decides_first(vote, ok, url):
    d = comb.decide(majority_vote=vote, extraction_ok=ok, url_cls=url, gate_fired=True)
    assert (d.rule, d.verdict, d.deterministic) == (comb.RULE_GATE, "fraud", True)


def test_text_unavailable_when_extraction_failed():
    """D2_1i-27: the vote on a failed extraction is not a text verdict."""
    assert comb.text_verdict(1, extraction_ok=False) == comb.TEXT_UNAVAILABLE
    assert comb.text_verdict(0, extraction_ok=False) == comb.TEXT_UNAVAILABLE
    assert comb.text_verdict(1, extraction_ok=True) == comb.TEXT_FRAUD
    assert comb.text_verdict(0, extraction_ok=True) == comb.TEXT_BENIGN


@pytest.mark.parametrize("url,expected", [
    (comb.URL_BLACKLISTED, ph.USER_MSG_URL_REPORTED),
    (comb.URL_BLACKLISTED_LEARNED, ph.USER_MSG_URL_UNVERIFIED),        # D2_1i-26: not "reported"
    (comb.URL_UNRECOGNIZED, ph.USER_MSG_URL_UNVERIFIED),
    (comb.URL_UNRESOLVED, ph.USER_MSG_URL_UNVERIFIED),                 # D2_1i-25
    (comb.URL_CLEARED, None),                                           # flagged: never "we recognize"
    (comb.URL_NONE, None),
])
def test_user_message_when_flagged(url, expected):
    for gate in (False, True):
        d = comb.decide(majority_vote=1, extraction_ok=True, url_cls=url, gate_fired=gate)
        assert d.verdict == "fraud" and d.user_message == expected


def test_user_message_when_allowed():
    assert comb.decide(majority_vote=0, extraction_ok=True, url_cls=comb.URL_CLEARED,
                       gate_fired=False).user_message == ph.USER_MSG_URL_RECOGNIZED
    assert comb.decide(majority_vote=0, extraction_ok=True, url_cls=comb.URL_NONE,
                       gate_fired=False).user_message is None


def test_a_deferred_verdict_says_nothing_to_the_user():
    for vote, url in itertools.product((0, 1), (comb.URL_CLEARED, comb.URL_NONE)):
        d = comb.decide(majority_vote=vote, extraction_ok=False, url_cls=url, gate_fired=False)
        assert d.outcome == comb.DEFER and d.user_message is None


def test_the_two_notion_strings_are_the_definition_of_done_wording():
    assert ph.USER_MSG_URL_RECOGNIZED.lower().startswith("this link is from a company we recognize")
    assert ph.USER_MSG_URL_UNVERIFIED.lower().startswith("we cannot verify this link")
    assert "do not tap" in ph.USER_MSG_URL_UNVERIFIED.lower()


# ── The URL class, read from url_verdict_v2_1's own result ────────────────────

@pytest.mark.parametrize("result,expected", [
    ({"url_verdict": "NO_URL", "url_trace": {"extracted_url": None}}, comb.URL_NONE),
    ({"url_verdict": "NO_URL", "url_trace": {"extracted_url": "http://localhost/pay"}}, comb.URL_UNRESOLVED),
    ({"url_verdict": "CLEARED", "url_trace": {}}, comb.URL_CLEARED),
    ({"url_verdict": "SUSPICIOUS", "url_trace": {}}, comb.URL_UNRECOGNIZED),
    ({"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": "seed"}}, comb.URL_BLACKLISTED),
    ({"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": "seed_category"}}, comb.URL_BLACKLISTED),
    ({"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": None}}, comb.URL_BLACKLISTED),
    ({"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": "live_traffic"}}, comb.URL_BLACKLISTED_LEARNED),
])
def test_url_class(result, expected):
    assert comb.url_class(result) == expected


def test_unknown_url_verdict_is_refused():
    with pytest.raises(ValueError):
        comb.url_class({"url_verdict": "MAYBE"})


def test_url_module_still_returns_the_fields_the_table_reads(classifier):
    """
    url_verdict_v2_1.py is kept byte-identical; the table depends on the names of two trace fields.
    If a new version renames them, this fails instead of every link silently becoming NO_URL.
    """
    import url_verdict_v2_1 as url_verdict
    rd = classifier.refdata
    for message in ("go to http://localhost/pay now", "no link here", "see https://example.com/x"):
        r = url_verdict.process_one(message, rd.whitelist, dict(rd.blacklist.records),
                                    rd.compiled_matchers, rd.domain_map)
        assert {"extracted_url", "owner_domain", "origin_at_hit"} <= set(r["url_trace"])
        assert r["url_verdict"] in ("NO_URL", "CLEARED", "SUSPICIOUS", "BLACKLISTED")


# ── Only the intended behaviour changed (against the retired gate) ───────────

def _old_verdict(url_verdict: str, vote: int, gate_fired: bool) -> tuple[str, bool]:
    """Before D2_1i-23/24, under gate_scope 'non_whitelisted' (the pipeline default)."""
    ovr1 = url_verdict in ("BLACKLISTED", "SUSPICIOUS")
    fired = gate_fired or ovr1
    return ("fraud" if fired or vote else "benign"), fired


_URL_VERDICT_OF = {comb.URL_NONE: "NO_URL", comb.URL_UNRESOLVED: "NO_URL", comb.URL_CLEARED: "CLEARED",
                   comb.URL_UNRECOGNIZED: "SUSPICIOUS", comb.URL_BLACKLISTED: "BLACKLISTED",
                   comb.URL_BLACKLISTED_LEARNED: "BLACKLISTED"}


@pytest.mark.parametrize("vote,ok,url,gate", list(itertools.product((0, 1), (True, False), U, (False, True))))
def test_same_verdict_and_path_as_before_except_unresolved_links(vote, ok, url, gate):
    d = comb.decide(majority_vote=vote, extraction_ok=ok, url_cls=url, gate_fired=gate)
    old_verdict, old_fired = _old_verdict(_URL_VERDICT_OF[url], vote, gate)
    if url == comb.URL_UNRESOLVED and not gate:
        # D2_1i-25, the one intended change: a link whose website cannot be identified now flags.
        assert (d.verdict, d.deterministic) == ("fraud", True)
        assert old_fired is False
    else:
        assert (d.verdict, d.deterministic) == (old_verdict, old_fired)


# ── The document matches the code ────────────────────────────────────────────

def _spec_rows() -> dict:
    text = SPEC.read_text(encoding="utf-8")
    block = text.split("<!-- rule-table:start -->", 1)[1].split("<!-- rule-table:end -->", 1)[0]
    rows = {}
    for line in block.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0] in T:
            rows[(cells[0], cells[1])] = (cells[2], cells[3])
    return rows


def test_spec_table_matches_the_code():
    assert _spec_rows() == comb.RULE_TABLE


def test_spec_names_the_table_version():
    assert f"`{comb.RULE_TABLE_VERSION}`" in SPEC.read_text(encoding="utf-8"), \
        "the rule table changed: update docs/design2_1_inference_combination_rules.md and its version"


# ── End to end: the real classifier and reference data ───────────────────────

class _FakeExtractor:
    """Extraction that succeeds, so the text verdict is the vote: every field empty (benign) or set."""

    def __init__(self, value: str):
        self.value = value

    def extract(self, event_id, message):
        return {**{c: self.value for c in FEATURE_COLS}, "_error": None}

    def describe(self):
        return {"fake": self.value}


@pytest.fixture()
def clf_with(classifier):
    made = []

    def make(value):
        c = Classifier(classifier.config, classifier.refdata, classifier.bundle,
                       _FakeExtractor(value), classifier.load_timings_ns)
        made.append(c)
        return c
    yield make
    classifier.refdata.blacklist.reset()


def _curated_blacklisted_domain(classifier) -> str:
    wl = classifier.refdata.whitelist
    for domain, rec in classifier.refdata.blacklist.records.items():
        if rec.get("origin") == "seed" and domain not in wl and re.fullmatch(r"[a-z0-9-]+\.com", domain):
            return domain
    pytest.skip("no seed .com domain on the blacklist")


def test_end_to_end_rows(classifier, clf_with):
    benign = clf_with("0")
    assert benign.classify("+15555550142", "Hi Sam, see you at 6")["verdict"] == "benign", \
        "an all-empty extraction should be a benign vote"

    # R3B: benign text, no link -> allowed, nothing said about a link
    rec = benign.classify("+15555550142", "Hi Sam, see you at 6", event_id="r3b")
    assert (rec["fired_rule"], rec["verdict"], rec["user_message"]) == (comb.R3B_NO_URL, "benign", None)

    # R3A: benign text, whitelisted link -> allowed, "a company we recognize"
    rec = benign.classify("+15555550142", "Your receipt: https://example.com/r/1", event_id="r3a")
    assert (rec["fired_rule"], rec["verdict"]) == (comb.R3A_URL_CLEARED, "benign")
    assert rec["user_message"] == ph.USER_MSG_URL_RECOGNIZED

    # R2C then R2B: an unseen domain flags; its second sighting is a LEARNED blacklist hit
    msg = "Parcel held, pay at http://design2-1-combination-test-unseen.com/pay"
    first = benign.classify("+15555550142", msg, event_id="r2c")
    assert (first["fired_rule"], first["verdict"], first["decision_path"]) == \
        (comb.R2C_URL_UNRECOGNIZED, "fraud", "deterministic_override")
    assert first["score"] is None and first["shadow_score"] is not None      # D-16 split kept
    second = benign.classify("+15555550142", msg, event_id="r2b")
    assert (second["fired_rule"], second["origin_at_hit"]) == (comb.R2B_URL_BLACKLISTED_LEARNED, "live_traffic")
    assert "URL_BLACKLISTED_LEARNED" in second["reason_codes"]
    assert second["user_message"] == ph.USER_MSG_URL_UNVERIFIED

    # R2A: a curated blacklist hit -> "reported as a scam"
    rec = benign.classify("+15555550142", f"Verify at http://{_curated_blacklisted_domain(classifier)}/x",
                          event_id="r2a")
    assert (rec["fired_rule"], rec["verdict"]) == (comb.R2A_URL_BLACKLISTED, "fraud")
    assert rec["reason_codes"][0] == "URL_BLACKLISTED" and rec["user_message"] == ph.USER_MSG_URL_REPORTED

    # R2D: a link that cannot be resolved (an IP address) -> flagged, D2_1i-25
    rec = benign.classify("+15555550142", "Log in at http://192.168.0.1/login now", event_id="r2d")
    assert (rec["fired_rule"], rec["verdict"], rec["url_verdict"]) == (comb.R2D_URL_UNRESOLVED, "fraud", "NO_URL")
    assert "URL_UNRESOLVED" in rec["reason_codes"]
    assert rec["rule_evidence"]["extracted_url_present"] is True


def test_end_to_end_text_fraud_and_unavailable(classifier, clf_with):
    fraud = clf_with("yes, flagged")
    rec = fraud.classify("+15555550142", "Hi Sam, see you at 6", event_id="r1")
    if rec["voters"]["majority"] != "fraud":
        pytest.skip("this bundle does not vote fraud on an all-set extraction")
    assert (rec["fired_rule"], rec["verdict"], rec["decision_path"]) == (comb.R1_TEXT_FRAUD, "fraud", "ensemble_vote")

    # R5: the session classifier is in null-extraction mode -> text unavailable, the vote stands
    rec = classifier.classify("+15555550142", "Your receipt: https://example.com/r/1", event_id="r5")
    assert rec["fired_rule"] == comb.R5_TEXT_UNAVAILABLE and rec["rule_evidence"]["text_verdict"] == "unavailable"
    assert rec["decision_path"] == "ensemble_vote" and rec["user_message"] is None
    # ...but a flagging link still flags with no language model (D2_1i-27)
    rec = classifier.classify("+15555550142", "Log in at http://192.168.0.1/login now", event_id="r5-flag")
    assert (rec["fired_rule"], rec["override_fired"]) == (comb.R2D_URL_UNRESOLVED, True)
    classifier.refdata.blacklist.reset()


def test_record_carries_evidence_and_no_gate_scope(classifier):
    rec = classifier.classify("+15555550142", "hello", event_id="ev")
    ev = rec["rule_evidence"]
    assert {"rule", "outcome", "text_verdict", "url_class", "url_verdict", "url_verdict_reason",
            "url_owner_domain", "extracted_url_present", "blacklist_origin", "gate_fired"} <= set(ev)
    assert ev["rule"] == rec["fired_rule"]
    assert "gate_scope" not in rec and "gate_scope" not in rec["trace"]["url_trace"]
    assert "url_hard_override" not in rec["trace"]
