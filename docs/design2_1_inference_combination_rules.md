# Design 2_1 — Combination rules: merging the text verdict and the URL verdict

**Status:** specified and built 2026-12-05, on branch `feature/dms-sms-module-verdict-rule-table`. The rule table version is `83070404b6d05ec3`. The service reports the version at `/readyz` as `combination_rules_version`, and `tests/test_combination_rules.py` fails if this document's table and the code ever differ.
**Source:** the Notion task *Combination rules (merge text verdict and URL verdict)*, DEVTG-1598.
**Decisions:** D2_1i-23 to D2_1i-27 in [`design2_1_inference_architectural_decisions.md`](design2_1_inference_architectural_decisions.md). This document is the single place to read the whole rule set; those entries record why each part was chosen.
**Code:** `design2_1/combination.py` holds the table as data. `design2_1/classifier.py` calls it.
**Audience:** an engineer or product owner who needs to know exactly what decides a message's verdict.

---

## 1. What it does

Two verdicts are computed separately for each message, then combined by a small, fixed table. This is *decision-level fusion*: nothing is retrained and no feature is added to the classifier.

1. **The text verdict.** The three voters (GO, OW, DT) score the language model's extraction, and their 2-of-3 majority vote is the text verdict. This is the vote **before** any override, `Scores.majority_vote`. The voters are not changed in any way: the table only reads their output.
2. **The URL verdict.** `url_verdict_v2_1.py` checks the message's first link: no link → whitelist → blacklist → first seen. It is **not modified** (it is kept byte-identical; see `Additional Production Modules/brand_matching.py`). The table reads only what that module already returns.

Before the table, the **override gate** is checked (`design2_1/gate.py`). It has three arms that are not about whether the link is safe:
- OVR#2: the message names a brand but links to a domain that brand doesn't use;
- OVR#3: a phone number or address in the message is on the denylist;
- OVR#4: the SenderID layer.

If any of these fires, the message is flagged and the table's row is not used (rule `G_OVERRIDE_GATE`).

URL Hard Override #1 is **no longer a gate arm**. The table's URL rows replace it, and `gate_scope`, the setting that decided how far OVR#1 reached, is retired (D2_1i-24).

## 2. Inputs

### 2.1 Text verdict

| Value | When |
|---|---|
| `fraud` | The extraction succeeded and the majority vote is fraud. |
| `benign` | The extraction succeeded and the majority vote is benign. |
| `unavailable` | The extraction failed, or null-extraction mode is on. The voters had no input, so their vote is not a text verdict (D2_1i-27). |

### 2.2 URL class

Read by `combination.url_class()` from the result of `url_verdict_v2_1.process_one`:

| URL class | Read from | Meaning |
|---|---|---|
| `NO_URL` | `url_verdict == "NO_URL"` and no `url_trace.extracted_url` | The message has no link. |
| `UNRESOLVED` | `url_verdict == "NO_URL"` **and** `url_trace.extracted_url` is set | A link was found, but its owner website could not be worked out: an IP address (`http://192.168.0.1/login`), `localhost`, an unknown ending, a malformed host. Before D2_1i-25 this was treated as "no link". |
| `CLEARED` | `url_verdict == "CLEARED"` | The owner domain is on the whitelist. |
| `UNRECOGNIZED` | `url_verdict == "SUSPICIOUS"` | The owner domain is on neither list: seen for the first time. The URL module adds it to the blacklist working copy as `live_traffic`. |
| `BLACKLISTED_LEARNED` | `url_verdict == "BLACKLISTED"` and `url_trace.origin_at_hit == "live_traffic"` | On the blacklist only because the blacklist learned it from earlier messages. **Never confirmed as a scam** (D2_1i-26). |
| `BLACKLISTED` | `url_verdict == "BLACKLISTED"` and any other origin (`seed`, `seed_category`, none recorded) | On the blacklist from a curated source. |

`blacklist_v1.1_r1.json` itself already holds 617 `live_traffic` entries (and 522,245 seeded ones), so a learned hit can come from the shipped file as well as from earlier messages in the same run.

## 3. Outcomes

| Outcome | Verdict | `decision_path` | `score` / `shadow_score` |
|---|---|---|---|
| `flag` | `fraud`, decided without the vote | `deterministic_override` | `score` null, the vote's value in `shadow_score` (D-16) |
| `vote` | the vote (`fraud` or `benign`) | `ensemble_vote` | `score` set, `shadow_score` null |
| `defer` | the vote, exactly as before; the service's `extraction_failure_policy` then decides what is answered (D2_1i-06) | `ensemble_vote` (the service turns it into `deterministic_only` or a 503) | as `vote` |

## 4. The rule table

Precedence: **the gate first** (`G_OVERRIDE_GATE`, outcome `flag`), then this table. Every (text verdict, URL class) pair has exactly one row. Nothing is implicit.

<!-- rule-table:start -->
| Text verdict | URL class | Outcome | Rule |
|---|---|---|---|
| `fraud` | `BLACKLISTED` | `flag` | `R2A_URL_BLACKLISTED` |
| `fraud` | `BLACKLISTED_LEARNED` | `flag` | `R2B_URL_BLACKLISTED_LEARNED` |
| `fraud` | `UNRECOGNIZED` | `flag` | `R2C_URL_UNRECOGNIZED` |
| `fraud` | `UNRESOLVED` | `flag` | `R2D_URL_UNRESOLVED` |
| `fraud` | `CLEARED` | `vote` | `R1_TEXT_FRAUD` |
| `fraud` | `NO_URL` | `vote` | `R1_TEXT_FRAUD` |
| `benign` | `BLACKLISTED` | `flag` | `R2A_URL_BLACKLISTED` |
| `benign` | `BLACKLISTED_LEARNED` | `flag` | `R2B_URL_BLACKLISTED_LEARNED` |
| `benign` | `UNRECOGNIZED` | `flag` | `R2C_URL_UNRECOGNIZED` |
| `benign` | `UNRESOLVED` | `flag` | `R2D_URL_UNRESOLVED` |
| `benign` | `CLEARED` | `vote` | `R3A_URL_CLEARED` |
| `benign` | `NO_URL` | `vote` | `R3B_NO_URL` |
| `unavailable` | `BLACKLISTED` | `flag` | `R2A_URL_BLACKLISTED` |
| `unavailable` | `BLACKLISTED_LEARNED` | `flag` | `R2B_URL_BLACKLISTED_LEARNED` |
| `unavailable` | `UNRECOGNIZED` | `flag` | `R2C_URL_UNRECOGNIZED` |
| `unavailable` | `UNRESOLVED` | `flag` | `R2D_URL_UNRESOLVED` |
| `unavailable` | `CLEARED` | `defer` | `R5_TEXT_UNAVAILABLE` |
| `unavailable` | `NO_URL` | `defer` | `R5_TEXT_UNAVAILABLE` |
<!-- rule-table:end -->

How this maps onto the three rules in the Notion task:

| Notion rule | Rows |
|---|---|
| Text says fraud: flag, regardless of the URL verdict | `R1_TEXT_FRAUD`. When the link also flags, an `R2*` rule is recorded as deciding, because it needs no language model, so the verdict also holds when the extraction fails. The text verdict is still on the evidence. Either way the message is flagged. |
| Text says benign, URL is suspicious: flag, with the URL stated as the reason | `R2A` to `R2D` |
| Text says benign, URL is cleared or no link: allow | `R3A_URL_CLEARED`, `R3B_NO_URL` |
| (not in Notion) No text verdict | `R5_TEXT_UNAVAILABLE` when nothing flags; the `R2*` rows when the link flags (D2_1i-27) |

## 5. Reason codes

Each URL class has one reason code, and the code is always on `reason_codes`. The override codes are ordered by how direct the evidence is (D-19). Learned blacklist hits now rank below every gate arm (D2_1i-26):

| Precedence | Code | URL class / arm |
|---|---|---|
| 1 | `URL_BLACKLISTED` | `BLACKLISTED` (curated) |
| 2 | `SENDER_DENYLISTED` | OVR#4c |
| 3 | `BODY_CONTACT_DENYLISTED` | OVR#3 |
| 4 | `ENTITY_DOMAIN_MISMATCH` | OVR#2 |
| 5 | `SENDER_BRAND_MISMATCH` | OVR#4a |
| 6 | `SENDER_BRAND_MULTIPLICITY` | OVR#4b |
| 7 | `URL_BLACKLISTED_LEARNED` | `BLACKLISTED_LEARNED` (new) |
| 8 | `URL_DOMAIN_UNRECOGNIZED` | `UNRECOGNIZED` |
| 9 | `URL_UNRESOLVED` | `UNRESOLVED` (new) |
| (coverage) | `URL_DOMAIN_WHITELISTED`, `NO_URL` | `CLEARED`, `NO_URL` (still provisional, D-22) |

The response's `override_fired` is the highest-precedence code among the gate arms that fired and the URL class, when that class flags.

## 6. What the user is told

`user_message` on the record and the response. The wording is **PROVISIONAL** (`design2_1/placeholders.py`) and needs product sign-off.

| When | `user_message` |
|---|---|
| Flagged, and the link is `BLACKLISTED` (curated) | "This link has been reported as a scam. Do not tap it." *(new wording)* |
| Flagged, and the link is `BLACKLISTED_LEARNED`, `UNRECOGNIZED` or `UNRESOLVED` | "We cannot verify this link. Do not tap it." *(Notion)* |
| Allowed, and the link is `CLEARED` | "This link is from a company we recognize." *(Notion)* |
| Anything else: flagged with no flagging link (text fraud with a cleared link, a gate arm), allowed with no link, or deferred | null |

A flagged message never says "we recognize" this link, even when the link is whitelisted. A deferred verdict says nothing, because it rests on a vote that had no input.

`reason_text` (the `explanation`) is unchanged in purpose. It is the sentence for reviewers, not users.

## 7. Evidence logged (runtime explainability note)

The Engineering Charter (IV.A) asks a decision-affecting change to say what evidence justifies each decision. Every record carries:

| Field | Where | Content |
|---|---|---|
| `fired_rule` | record, response, log line, metric `sms_combination_rule_fires` | The rule id that decided |
| `rule_evidence` | record (the full 45-key record is logged server-side, D2_1i-08) | `rule`, `outcome`, `text_verdict`, `url_class`, `url_verdict`, `url_verdict_reason`, `url_owner_domain`, `extracted_url_present`, `blacklist_origin`, `gate_fired` (the gate arms that fired) |
| `user_message` | record, response | §6 |
| `reason_codes`, `override_fired`, `override_reason` | record, response | As before; `override_reason` names a flagging URL rule as `url_rule:<rule id>` |
| `combination_rules_version` | `/readyz`, `metrics.json` (`provenance.service`) | The 16-hex version of this table |

`metrics.json` and `metrics.md` count `fired_rule` over all answered messages, over the false positives and over the false negatives. `predictions.csv` has a `fired_rule` column.

## 8. What changed from before

Compared with the override gate under `gate_scope = "non_whitelisted"` (the pipeline's default before D2_1i-24). `tests/test_combination_rules.py` checks every input combination against this:

| | Before | Now |
|---|---|---|
| Verdict and `decision_path`, every case except the next row | as now | **unchanged** |
| A link whose website can't be identified (`UNRESOLVED`) | treated as no link: the vote decided | **flagged** (`R2D`), "we cannot verify this link" (D2_1i-25) |
| A learned blacklist hit | `URL_BLACKLISTED`, highest precedence | `URL_BLACKLISTED_LEARNED`, below every gate arm (D2_1i-26). Can change `primary_reason` and `override_fired` when a sender arm also fired. |
| An unknown link's reason code | `URL_DOMAIN_UNRECOGNIZED` only when the gate forced it | always `URL_DOMAIN_UNRECOGNIZED` (it always flags now) |
| `gate_scope` | a required setting (service, runtime) and a pipeline option | **retired**; passing it is refused with the reason (D2_1i-24) |
| Record | 43 keys, with `gate_scope` | 45 keys: `fired_rule`, `rule_evidence`, `user_message` added; `gate_scope` removed; `trace.url_hard_override` removed |
| Response | 23 keys | 25 keys: the benchmark's 23, in its order, then `fired_rule`, `user_message` |
| `/readyz` | `gate_scope` | `combination_rules_version` |
| Load guards | url_verdict ≥ 2.1 and a non-empty whitelist only under `non_whitelisted` | always required |

**Checked on real reference data (2026-12-05).** The 49-message false-alarm set (`SMS_legit_masked_senders_as_is.csv`, 02DEC2026 bundle) was run through the real service, before and after this change: null extraction (no language-model calls, so the deterministic rules alone are compared), policy `degraded`, concurrency 1 (a fixed blacklist order, D2_1i-10).
- **Same answers:** all 49 messages kept the same verdict, `decision_path`, `score` and `shadow_score`.
- **No unresolvable links:** none of the messages had a link whose website couldn't be identified, so D2_1i-25 added no false alarm on this set.
- **Ten reason codes changed, all learned blacklist hits (D2_1i-26):** 4 now report `URL_BLACKLISTED_LEARNED`, and 6 report the entity-mismatch arm, which now ranks above a learned hit.
- **Rules that fired:** `R5_TEXT_UNAVAILABLE` 22, `R2C_URL_UNRECOGNIZED` 15, `G_OVERRIDE_GATE` 8, `R2B_URL_BLACKLISTED_LEARNED` 4.

This does not measure the language-model path, which needs a live run.

A deployment that ran `gate_scope = "blacklisted_only"` also changes behaviour: an unknown link now flags on its first appearance, not only from its second (when it has become a learned blacklist hit).

## 9. Alternatives considered

| Alternative | Why not |
|---|---|
| Keep the gate and add the table as a description only | The rules would still not be explicit, and the table and gate could drift apart (D2_1i-23). |
| Move every gate arm into the table | The sender arms belong with the SenderID verdict layer task, which plans its own column. |
| Keep `gate_scope` as an input to the table | Two tables in effect, two mismatched defaults, and a setting someone must set correctly (D2_1i-24). |
| Keep `gate_scope` only for replaying old runs | A setting that does nothing in production. Old runs are reproducible from the git history. |
| Add a "can't resolve" verdict to the URL module | The module is kept byte-identical. Its trace already holds what is needed (D2_1i-25). |
| Record `R1_TEXT_FRAUD` whenever the text says fraud, even when the link flags | The verdict would then depend on the language model in a case where a deterministic rule already decides, and `decision_path` / `score` would change for those messages. |

## 10. Open items

| Item | Status |
|---|---|
| User-facing wording (§6) | Provisional. Needs product sign-off, the "reported as a scam" sentence above all. |
| `UNRESOLVED` false alarms | None on the 49-message false-alarm set (§8, deterministic rules only). Not yet measured with live extraction or on a larger set. |
| Link endings the URL module does not recognise (`.co`, `.to`, `.am`, `.fan`; `Notes.md`) | Still open. Those links are never extracted, so they never reach this table. The fix is in `url_verdict_v2_1.py`'s `BARE_DOMAIN_TLDS`, which is kept byte-identical; it needs its own decision. |
| SenderID verdict layer | Planned as a further input to this table (Notion: *Create a SenderID verdict layer*). |
