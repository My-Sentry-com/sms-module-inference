"""
Step 0 prerequisite: `senderid_verdict.py` says it was lifted from
`..._hybridA_v2_1.ipynb`, which is not in the repo. Check it against the v2
notebook's own Section 8c (cells 24-25) over the whole corpus. No LLM.
"""

from __future__ import annotations

import re

import phonenumbers
import pytest
import url_verdict_v2_1 as url_verdict

import senderid_verdict
from notebook_src import load

NB_FIELDS = [f for f in senderid_verdict.VERDICT_FIELDS if f != "senderid_trace"]


@pytest.fixture(scope="module")
def notebook_fn(classifier):
    rd = classifier.refdata
    consts = load(24, [], ["_SID_PLACEHOLDER_RE", "_SID_N11_CODES", "_SID_EMAIL_RE"],
                  namespace={"re": re})
    ns = load(25, ["_sid_classify_sender", "_sid_classify_phone", "_sid_check_domain_mismatch",
                   "_sid_normalize_e164", "_sid_lookup_denylist",
                   "_sid_extract_contact_candidates", "_sid_process_one"],
              namespace={**consts, "re": re, "phonenumbers": phonenumbers,
                         "url_verdict": url_verdict, "TEXT_COL": "message",
                         "_sid_records": rd.senderid_ctx.records,
                         "_sid_brand_index": rd.brand_index,
                         "_sid_compiled_matches": rd.compiled_matchers,
                         "_sid_domain_map": rd.domain_map})
    return ns["_sid_process_one"]


@pytest.mark.slow
def test_lift_matches_notebook_over_corpus(classifier, corpus_rows, notebook_fn):
    ctx = classifier.refdata.senderid_ctx
    field_diffs, trace_diffs = [], []
    for i, row in enumerate(corpus_rows):
        nb = notebook_fn({"sender": row["sender"], "message": row["message"]})
        mod = senderid_verdict.process_one(row["sender"], row["message"], ctx)
        for f in NB_FIELDS:
            if nb[f] != mod[f]:
                field_diffs.append((i, f, nb[f], mod[f]))
        if nb["senderid_trace"] != mod["senderid_trace"]:
            trace_diffs.append(i)
    assert not field_diffs, f"{len(field_diffs)} verdict-field differences, first: {field_diffs[:5]}"
    assert not trace_diffs, f"{len(trace_diffs)} trace differences, first rows: {trace_diffs[:5]}"
