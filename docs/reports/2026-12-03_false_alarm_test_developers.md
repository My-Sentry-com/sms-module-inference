# False-alarm test on genuine business texts: findings for developers

**Audience:** the SMS fraud module team (model training, inference, reference data) · **Run date:** 2026-12-03 with the 02DEC2026 bundle; repeated 2026-12-04 with the 03DEC2026 bundle (see [Addendum](#addendum-03dec2026-bundle-run-2026-12-04)) · **Companion:** [leadership summary](2026-12-03_false_alarm_test_leadership.md)

## Sources

Every figure in this report comes from one of the two runs below. Each run's `run_config.json` records the bundle path and SHA-256. Both hashes were re-checked against the files in the repository root on 2026-12-04 with `shasum -a 256`.

| | Main report (Summary to Appendix) | Addendum |
|---|---|---|
| Bundle | `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` | `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_03DEC2026.pkl` |
| Bundle SHA-256 | `6c6c67fb54cddebe29a32b4ad82cc0d7306fcf41b46a29abc9dfdd0c71dc4952` | `080282ffa980289228c880b51e42c45ca231074127340965c5241485d3ce5147` |
| Manifest | `output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_02DEC2026.json` | `output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_03DEC2026.json` |
| Run stamp | `hybrid_claude-opus-4-6_02DEC2026` | `hybrid_claude-opus-4-6_03DEC2026` |
| calibration_version | `c3d40da3bd10b9fd` | `1c9fa2f9f45846de` |
| How the bundle was chosen | bundle search with no filter; one candidate, accepted (03DEC was not yet in the folder) | bundle search with `BUNDLE_RUN_STAMP = "hybrid_claude-opus-4-6_03DEC2026"`; 02DEC rejected by stamp, 03DEC accepted |
| Run id / folder | `outputs/20261203T162556Z_SMS_legit_masked_senders_as_is/` | `outputs/20261204T074523Z_SMS_legit_masked_senders_as_is/` |
| Run started (UTC) | 2026-12-03 16:25:56 | 2026-12-04 07:45:23 |
| Dataset | `SMS_legit_masked_senders_as_is.csv` | the same file |
| Dataset SHA-256 | `1c385c07f19d836dc11339e3f8d63a19cab02a053cae357edde9f5b3360ea428` | the same (identical input) |
| Extractor | Claude `claude-opus-4-6` | the same |

The single-rule check in the Addendum was computed directly from the two `.pkl` files with `design2_1.scoring.score_all`, not from a run.

## Summary

- On 49 genuine (all HAM) masked business texts, the calibrated v3 bundle produced **41 false positives and 8 true negatives** (false-positive rate 0.837). Every request was answered, with no extraction failures or retries.
- **The vote is the main cause.** The three voters alone call 35 of 49 messages fraud, and the overrides add 6 more.
- **A single non-empty Claude field is enough to flip OW and DT.** The OW threshold (0.089) sits below the weight of five of the ten rules, and DT gives 0.71 to a message whose only signal is `linksrule`. Claude fills `suspicious_links_or_urls` with practically any link (32 of 49 messages), and all 32 were voted fraud.
- **The gate scope is a minor factor.** Under `blacklisted_only` the verdict count would have been 37 instead of 41. The in-run blacklist learning promotes every first-seen domain to `BLACKLISTED` on its next sighting, whichever scope is set.
- **Reference-data gap:** OVR2 (brand–domain mismatch) fired on an Amazon one-time code linking to `amazon.ca`, which is whitelisted, and on Walmart and Virgin Plus texts using `w-mt.ca` and `vpc.ca`.
- **The fix belongs on the training side** (data, prompt, thresholds). Changing thresholds in this repo would break parity with the bundle and invalidate its calibrators.
- **The 03DEC2026 bundle gives 40 FP / 9 TN** on identical rule inputs. It is a retune: the set of single rules that alone make the vote say fraud moves from {links, financial} to {keyword, links, contact}, and calibrated confidence on genuine texts rises (Brier 0.541 → 0.625). Every finding above still applies (see [Addendum](#addendum-03dec2026-bundle-run-2026-12-04)).

## Run

| Item | Value |
|---|---|
| Run id | `20261203T162556Z_SMS_legit_masked_senders_as_is`, one service start, not resumed |
| Run folder | `outputs/20261203T162556Z_SMS_legit_masked_senders_as_is/` (local only; `outputs/` is gitignored) |
| Dataset | `SMS_legit_masked_senders_as_is.csv`: 49 rows, all labelled `HAM`, personal data masked (`<PERSON_1>`, `<OTP_1>`, …); untracked in git |
| Bundle | `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl`, sha256 `6c6c67fb54cddebe…`, calibration_version `c3d40da3bd10b9fd` |
| Extractor | Claude `claude-opus-4-6`, live, 1 attempt per message, 0 retries |
| Gate scope | `non_whitelisted` (as trained) |
| Failure policy | `fail_closed_vote` |
| Blacklist | `blacklist_v1.1_r1.json`; the file is unchanged after the run (mutations were dumped to the run folder only) |
| Answers | 49 × HTTP 200; 0 extraction errors |
| Client latency | mean 5.3 s · p50 4.1 s · p95 11.1 s (concurrency 4) |
| Tokens | 62,867 prompt · 17,929 completion |

## Results

Confusion matrix (fraud is positive): TP 0 · FP 41 · TN 8 · FN 0. Precision 0.0; recall, F1 and MCC are undefined (no fraud rows).

| How each message was decided | Messages | Verdict |
|---|---:|---|
| Override fired **and** the vote said fraud | 21 | fraud (FP) |
| Vote said fraud, no override | 14 | fraud (FP) |
| Override fired, vote said **benign** | 6 | fraud (FP) |
| Vote said benign, no override | 8 | benign (TN) |
| **Total** | **49** | 41 FP · 8 TN |

By decision path: `deterministic_override` 27 (all FP); `ensemble_vote` 22 (14 FP, 8 TN).

Override arms that fired: OVR1 (URL) 26 messages, OVR2 (brand–domain mismatch) 8, OVR3 (body contact denylist) 0, OVR4 (SenderID) 0.

## How a verdict is formed

The layers run **in sequence but do not cascade**. Every message goes through all of them, and none can short-circuit or clear a later one (`design2_1/classifier.py`):

1. `url_verdict.process_one` (`classifier.py:195`) classifies the first link as `CLEARED` / `BLACKLISTED` / `SUSPICIOUS` / `NO_URL`, sets `url_hard_override` according to `gate_scope`, and emits a blacklist mutation for any non-whitelisted domain.
2. `senderid_verdict.process_one` (`classifier.py:211`) runs on every message, regardless of the URL result.
3. The Claude extraction (`classifier.py:215`) feeds the ten rules, and GO, OW and DT score them.
4. `gate.evaluate` (`classifier.py:227`, `gate.py:57`) gives `fired = ovr1 or ovr2 or ovr3 or ovr4`. Any arm makes the verdict fraud; otherwise the majority vote decides.

Consequences:

- Each layer can only **add** fraud verdicts. A whitelisted link prevents OVR1 only; it does not prevent OVR2 or a fraud vote (row 44).
- `gate_scope` changes **only** what triggers OVR1:
  - `non_whitelisted`: `SUSPICIOUS` or `BLACKLISTED` forces fraud (`url_verdict_v2_1.py:614`).
  - `blacklisted_only`: only `BLACKLISTED` forces fraud.
- **All ten voter inputs come from Claude's extraction** (`design2_1/matrix.py`, `RULE_FIELD_MAP`). The URL check's verdict is not a voter feature.

## Finding 1: the vote flags genuine business texts

### Thresholds and weights

| Voter | Votes fraud when | Effect |
|---|---|---|
| GO | `g > 0.4015` | The most conservative voter in this run |
| OW | weighted sum `> 0.0890` | Any **one** of keyword, urgency, links, financial or emotional is enough |
| DT | `p > 0.5` | `linksrule` alone gives p = 0.71 |

| Rule | OW weight | Above OW threshold alone? | Fired (of 49) | Fired in vote-fraud rows |
|---|---:|:---:|---:|---:|
| keywordrule | 0.188 | yes | 17 | 16 |
| linksrule | 0.178 | yes | **32** | **32** |
| urgencyrule | 0.170 | yes (when 1.0; 0.5 × 0.170 = 0.085 is not) | 4 | 4 |
| emotionalrule | 0.144 | yes | 0 | 0 |
| financialrule | 0.119 | yes | 6 | 6 |
| senderrule | 0.087 | no (just under) | 15 | 15 |
| spammyrule | 0.061 | no | 17 | 17 |
| contactrule | 0.030 | no | 19 | 18 |
| behaviourrule | 0.011 | no | 9 | 9 |
| timestamprule | 0.010 | no | 0 | 0 |

Vote patterns (GO/OW/DT): F/F/F 26 · B/B/B 12 · B/F/F 9 · B/F/B 1 · B/B/F 1. In the 9 B/F/F cases, OW and DT outvote GO, usually on one or two rules. Rows 20, 34 and 35 had **only** `linksrule` on and were voted fraud; row 14 is the same (its urgency text matched no keyword).

### Rules are presence tests on Claude's free text

In `get_rule_outputs` (`matrix.py:94`), R1, R3, R4 and R7–R10 are 1.0 whenever Claude returns anything other than an empty or "0" value for the field. R2, R5 and R6 add keyword matching, which is substring-based (`"now"` matches `"know"`). So how freely Claude fills a field decides the vote. Examples from this run:

| Row | Message (masked) | What Claude extracted |
|---:|---|---|
| 20 | Yelp wait-time text | `suspicious_links_or_urls: "yelp.to"` → only rule on → **fraud** |
| 34 | `Your Walmart order is ready for pickup…` | `suspicious_links_or_urls: "w-mt.ca"` → only rule on → **fraud** |
| 1 | Silk & Snow purchase survey | links `reptn.io`; `unverifiable_contact_information: "reptn.io"`; `unusual_sender_behavior: "Unsolicited survey request with shortened/unfamiliar domain"` |
| 12 | Review request | `suspicious_sender_ids: "this number cannot receive replies"` |
| 26 | Fido promotion (no link) | `suspicious_financial_language: "$0 down!, one-time $150 bill credit"` + spammy emoji → **fraud** |
| 38 | University emergency-system test | `suspicious_links_or_urls: "<URL>"`, the masking placeholder itself |

### Why Claude and the bundle behave this way

1. **Prompt framing.** `design2_1/extraction.py:63` opens with "You are an SMS spam analyst API" and asks for SPAM/HAM. `extraction.py:48` defines the links field as "Suspicious URLs, shortened links, or click-here directives." Business texts use short branded link domains (`w-mt.ca`, `klv4.io`, `sfmsg.co`, `yelp.to`), which match "shortened links." Claude's own `llm_class` was SPAM on 27 of these 49 genuine messages.
2. **Training distribution.** `url_verdict_v2_1.py:119` records that in `hybrid_sms_dataset.csv`, rows with a URL were **958 SPAM against 14 HAM** after the v2.1 extraction fix. A link was a near-perfect spam signal in training, and that is what the bundle learned. Genuine business texts with links are close to absent from the training data.
3. **Spam is not fraud.** The corpus labels unsolicited marketing as SPAM. Our product needs to separate *fraud* from *genuine*, including genuine marketing.

### What the vote got right

Rows 2, 7, 24, 43, 45, 46, 48 and 49 were voted benign. All three voters agreed except on row 49, where DT dissented on `contactrule` alone. Seven of the eight had combined scores of about 0.01. They include an Amex security code, TD's "we will not send sign-in links" notice, a payment reminder and an appointment change.

## Finding 2: gate scope and the in-run blacklist learning

- 16 messages carried a first-seen domain (`SUSPICIOUS`). The vote already called 12 of them fraud.
- **Counterfactual** (same recorded votes, same blacklist learning, OVR1 only on `BLACKLISTED`): **37** fraud verdicts instead of 41. The four verdicts the gate scope decided are rows 4 (`fizz.ca`), 11 (`parkedin.com`), 36 (`getrave.com`) and 42 (`translink.ca`).
- **Blacklist learning happens under both scopes.** Step 5 (`url_verdict_v2_1.py:570`) emits a `new_record` mutation for every first-seen domain. The service applies it to its working copy, so the domain's next message is `BLACKLISTED` and forces OVR1 under **either** scope.
- In this run, all 10 `BLACKLISTED` hits are domains first seen earlier in the same run (`origin_at_hit = live_traffic`):

  | Domain | First seen (row) | Blacklisted hits (rows) |
  |---|---:|---|
  | `fizz.ca` | 4 | 5 |
  | `klo7.io` | 8 | 9 |
  | `jbbr.io` | 12 | 13 |
  | `w-mt.ca` | 31 | 32, 33, 34, 35 |
  | `getrave.com` | 36 | 37 |
  | `vpc.ca` | 39 | 40, 41 |

- The gate scope therefore matters only for a domain's **first** sighting. A long-running production service would keep growing its working copy for as long as it runs.
- **Whitelist coverage.** Among the domains treated as unknown were `translink.ca`, `truvi.com`, `community.com`, `fizz.ca` and `w-mt.ca`. Under a fail-closed gate, whitelist coverage of the senior's actual inbound traffic directly sets the false-positive floor.

## Finding 3: OVR2 fires on whitelisted and branded domains

The brand–domain mismatch arm fired 8 times, all on genuine messages:

- **Row 44, an Amazon one-time code linking to `amazon.ca`.** The URL check returned `CLEARED` (whitelisted) and the vote said benign, but OVR2 forced fraud. The brand-to-domain map for Amazon does not contain `amazon.ca`.
- **Rows 32–35:** Walmart texts linking to `w-mt.ca`.
- **Rows 39–41:** Virgin Plus texts linking to `vpc.ca`.

The dataset labels the rows on `w-mt.ca` and `vpc.ca` as genuine. If those are the brands' own link domains, the brand–domain map is missing them. Country variants (`.ca`, `.co.uk`, …) of whitelisted brands are worth an audit.

## Finding 4: SenderID did not fire, as expected

OVR4 fired 0 times. All senders were legitimate, so this is correct. Three phone-number senders came back as format `UNPARSEABLE` (rows 26, 27, 44) without firing. SenderID can only add fraud verdicts; it cannot clear a URL or vote verdict.

## Finding 5: documentation does not match the code

The description of `blacklisted_only` says an unknown domain "reaches the voters as a weighted signal." The URL verdict is not a voter input; under `blacklisted_only`, an unknown link counts only if Claude's own `suspicious_links_or_urls` picks it up. The statement appears in:

- `design2_1/config.py:56`
- `inference/options.py:33` (kept equal to config.py by `tests/test_options.py`)
- `tools/build_notebook.py:266` (notebook Block D)
- `url_verdict_v2_1.py:602` ("reaches the classifier as a weighted signal")

## False positives against false negatives for seniors

- **Per message, a false negative costs more:** the financial loss is often unrecoverable, along with lasting harm to confidence and independence. This is the stated rationale for the fail-closed gate (`url_verdict_v2_1.py`, comment above line 614).
- **That reasoning assumes false positives are rare.** Most inbound traffic is genuine, so the false-positive *rate* drives the volume of warnings. At 84% the warnings carry no information. Users learn to ignore them, which converts false positives into false negatives, and genuine one-time codes, bank alerts and delivery notices get distrusted.
- **Proposed principle:** keep the recall-first stance, but treat precision on genuine traffic as a release gate, measured on a realistic inbox mix.

## Recommendations

| # | Change | Where | Notes |
|---|---|---|---|
| 1 | Add genuine A2P business texts **with links** to the training data as HAM: retail, carriers, delivery, one-time codes, appointments, transit. | Training notebook (v3 → v4) | This set is a start; it needs hundreds of rows. |
| 2 | Re-scope the extraction prompt: fraud indicators, not spam or marketing tone. Do not treat a link, short domain or "Reply STOP" as suspicious in itself. | `extraction.py` prompt, then retrain | The prompt change alters the features, so the bundle and calibrators must be refit with it. |
| 3 | Consider giving the extractor the URL check's result (for example "domain is whitelisted"). | Training and runtime together | Must be the same in training and inference. |
| 4 | Revisit the OW threshold and weights so that one rule cannot flip OW alone. Check DT's single-feature split on `linksrule`. | Training | Do not change thresholds in this repo; that breaks bundle parity and calibration. |
| 5 | Add `amazon.ca` to Amazon's brand domains and audit other country variants. Check `w-mt.ca` and `vpc.ca`. | Reference data (brand map, curated domains) | Fixes row 44 directly. |
| 6 | Review whitelist coverage against the target users' real inbound senders. | Reference data (Whitelist v1.4) | Under `non_whitelisted`, gaps become false positives. |
| 7 | Decide the policy for auto-blacklisting first-seen domains in production: no promotion, or promotion only after review or a threshold. | `url_verdict` / service design | Today a genuine domain is blacklisted after one sighting. |
| 8 | Build an evaluation set with both classes (genuine traffic as the target inbox mix, plus known scams) and set a false-positive-rate release gate. | Evaluation | This run cannot measure recall. |
| 9 | Correct the "weighted signal" description (Finding 5). | This repo | Comments and notebook text only; rebuild the notebook. |

## Caveats

- One run per bundle, with 49 messages all of one class. Claude's extraction is not deterministic in general, so individual rows may change between runs. In these two runs it produced identical rule vectors for all 49 messages.
- The counterfactual reuses the recorded votes; it is not a re-run.
- Masking placeholders (`<URL>`, `<PHONE_1>`, …) are not present in production traffic and affected at least row 38.
- `SMS_legit_masked_senders_as_is.csv` and the run folder are local and untracked, so the figures here cannot be regenerated from git alone.

## Reproducing the figures

Every figure comes from the run folder:

- `metrics.json`: coverage, the confusion matrix, by-path metrics, latency and tokens.
- `service/start_1/logs/requests_*.jsonl`: the full 43-key records, with `voters`, `rule_outputs`, `extraction.fields`, `override_arms`, `url_verdict` and `trace.url_trace.origin_at_hit`.
- `service/start_1/dumps/blacklist_mutations_*.json`: the in-run blacklist additions.

To repeat a run (49 messages, at most 147 Claude calls). Name the bundle explicitly: both bundles are in the repository root, so the bundle search finds two matches and stops.

```bash
python -m inference.batch --dataset SMS_legit_masked_senders_as_is.csv --confirm-spend \
    --bundle output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl   # or …_03DEC2026.pkl
```

## Addendum: 03DEC2026 bundle (run 2026-12-04)

The same dataset was run with `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_03DEC2026.pkl`. All other settings were unchanged.

### Run

| Item | 02DEC2026 | 03DEC2026 |
|---|---|---|
| Run id | `20261203T162556Z_SMS_legit_masked_senders_as_is` | `20261204T074523Z_SMS_legit_masked_senders_as_is` |
| Bundle file | `…_02DEC2026.pkl` | `…_03DEC2026.pkl` |
| Bundle sha256 | `6c6c67fb54cddebe…` | `080282ffa9802892…` (full hashes under [Sources](#sources)) |
| calibration_version | `c3d40da3bd10b9fd` | `1c9fa2f9f45846de` |
| Answers / errors / retries | 49 × 200 / 0 / 0 | 49 × 200 / 0 / 0 |
| Client latency p50 / p95 | 4.1 s / 11.1 s | 4.2 s / 10.7 s |
| Tokens (prompt / completion) | 62,867 / 17,929 | 62,867 / 17,556 |

**This is a clean comparison of the two bundles.** Claude's extraction text was identical on 45 of 49 messages, and the binarised rule vectors were identical on **all 49**. Every difference below comes from the bundle.

### Results

| | 02DEC2026 | 03DEC2026 |
|---|---:|---:|
| FP / TN | 41 / 8 | **40 / 9** |
| False-positive rate | 0.837 | 0.816 |
| Vote alone says fraud | 35 | 35 |
| Overrides fired (OVR1 / OVR2) | 27 (26 / 8) | 27 (26 / 8) |
| Vote patterns (GO/OW/DT) | FFF 26 · BBB 12 · BFF 9 · BFB 1 · BBF 1 | FFF 23 · BBB 12 · BFF 11 · BFB 2 · FBF 1 |
| Calibrated combined score: Brier · ECE | 0.541 · 0.607 | **0.625 · 0.677** |
| Calibrated combined score ≥ 0.9 (of 49 genuine) | 22 | **27** |
| Per-voter calibrated Brier (GO / OW / DT) | 0.426 / 0.576 / 0.624 | 0.432 / 0.719 / 0.678 |

### What changed in the bundle

| Parameter | 02DEC2026 | 03DEC2026 |
|---|---|---|
| DT `class_weight` | `None` | **`"balanced"`** (depth 4, gini, seed 42 in both) |
| GO threshold | 0.4015 | **0.3532** |
| OW threshold | 0.0890 | 0.0866 |
| OW weights: keyword / links / financial / emotional / sender | 0.188 / 0.178 / 0.119 / 0.144 / 0.087 | 0.159 / 0.191 / 0.152 / 0.126 / **0.088** |
| GO raw weights: keyword / contact / behaviour | 1.298 / 1.782 / 1.276 | 1.028 / 1.935 / 1.663 |
| Platt calibrator coefficient: GO / OW / DT / combined | 9.78 / 23.48 / 8.79 / 8.96 | 9.26 / **35.99** / 8.29 / 8.62 |
| Calibration fit | `idx_val`, n = 995, 271 positive | the same |

`senderrule` (0.088) now sits just above the OW threshold (0.0866), so it flips OW on its own. The steeper OW calibrator puts 36 of 49 genuine messages at a calibrated OW probability of 0.8 or more (bins 8–9; 26 in 02DEC).

### Single-rule check

Each bundle was scored on a vector with exactly one rule set to 1.0, using `scoring.score_all`. **★** marks a fraud majority.

| Rule alone | 02DEC2026 votes | 03DEC2026 votes |
|---|:---:|:---:|
| keyword | B/F/B | **B/F/F ★** |
| urgency | B/F/B | B/F/B |
| sender | B/B/B | B/F/B |
| links | **B/F/F ★** | **B/F/F ★** |
| financial | **B/F/F ★** | B/F/B |
| emotional | B/F/B | B/F/B |
| spammy | B/B/B | B/B/B |
| contact | B/B/F | **F/B/F ★** |
| behaviour | B/B/B | B/B/F |
| timestamp | B/B/B | B/B/B |

The set of rules that are enough on their own grows from {links, financial} to {keyword, links, contact}. `contactrule` fired on 19 of these 49 genuine texts: Claude often repeats the link domain as "unverifiable contact information". `linksrule` remains a single-rule trigger in both bundles.

### Verdict changes (net −1)

| Row | Message (masked) | 02DEC → 03DEC | Cause |
|---:|---|---|---|
| 26 | Fido second-line offer (no link) | fraud → **benign** | The DT branch "financial alone ⇒ fraud" is gone: DT 0.67 → 0.03 |
| 27 | Rogers offer for Fido customers (no link) | fraud → **benign** | As row 26 |
| 49 | Employee-roster confirmation | benign → **fraud** | GO 0.24 → 0.40, above the new 0.3532 threshold; DT already said fraud |

### Changes hidden by unchanged verdicts

- **Row 44** (Amazon one-time code, `amazon.ca`): the vote went from B/F/B to **B/F/F**. `keywordrule` alone now flips DT (0.01 → 0.77), so the vote would flag this message even without OVR2.
- **Rows 6, 16, 30, 31:** GO switched from fraud to benign (0.41 → 0.33), but OW and DT still outvote it. DT rose from 0.71 to 0.94 on these.
- **Row 37:** GO switched from benign to fraud (0.40 → 0.60).
- **The links-only rows** (14 HelloFresh, 20 Yelp, 34 and 35 Walmart pickup) are still voted fraud, now with DT at 0.94.

### What this means

- 03DEC2026 is a retune of the same feature set on the same training data and calibration split. It moves *which* single signal is enough to make the vote say fraud, not *whether* one is, and it is more confident on genuine traffic.
- Findings 1–5 and all nine recommendations apply to 03DEC2026 unchanged.
- **Proposed regression check for future bundles:** no single rule set to 1.0 alone should produce a fraud majority. Both bundles fail it: 02DEC2026 on 2 rules, 03DEC2026 on 3.
- This test cannot compare recall, because the set contains no fraud. Compare the training notebook's test-set figures for that before choosing between the bundles.
- Bundle selection: with both bundles in the repository root, `BUNDLE_PATH` or `BUNDLE_RUN_STAMP` must be set, or Section 6 of the notebook stops with two candidates (D2_1i-04). The tests still pin 02DEC2026 (`tests/conftest.py`).

## Appendix: per-message results (02DEC2026 run)

The 03DEC2026 run differs only on the rows listed in the Addendum. Votes are GO/OW/DT (F = fraud, B = benign). Rules are those Claude's extraction switched on. Override: URL = OVR1, Brand = OVR2.

| # | Message (masked excerpt) | Link domain | URL check | Claude rules on | Votes | Override | Verdict |
|---:|---|---|---|---|:---:|---|---|
| 1 | `Thank you so much for your recent Silk & Snow purchase! How would you rate you…` | `reptn.io` | SUSPICIOUS | links, contact, behaviour | F/F/F | URL | **fraud** |
| 2 | `<UNIVERSITY_1>- Hi <PERSON_1>, this is <PERSON_2> with <UNIVERSITY_1>. I notic…` | `calendly.com` | CLEARED | — | B/B/B | — | benign |
| 3 | `Hi <PERSON_1>, You're receiving this text because your host is partnered with …` | `truvi.com` | SUSPICIOUS | keyword, links, contact | F/F/F | URL | **fraud** |
| 4 | `The activation of <PHONE_1> and your Fizz mobile plan is complete. Time now to…` | `fizz.ca` | SUSPICIOUS | — | B/B/B | URL | **fraud** |
| 5 | `You just got your first rollover! We applied 36.47 GB to your next billing per…` | `fizz.ca` | BLACKLISTED (seen in run ×1) | — | B/B/B | URL | **fraud** |
| 6 | `From <PERSON_1>- This is a reminder that if you haven't created a login and jo…` | `vraise.org` | SUSPICIOUS | keyword, links | F/F/F | URL | **fraud** |
| 7 | `Hi <PERSON_1>, <ORG_1> has rescheduled your appointment to <DATE_1> at <TIME_1…` | `squareup.com` | CLEARED | — | B/B/B | — | benign |
| 8 | `<ORG_1>: $30 HAIRCUTS in October at participating <LOC_1> Shops! Tues-Thurs on…` | `klo7.io` | SUSPICIOUS | keyword, links, financial, spammy, contact | F/F/F | URL | **fraud** |
| 9 | `<ORG_1>: <LOC_1> is under NEW ownership! Guest Appreciation $30 Cuts until <DA…` | `klo7.io` | BLACKLISTED (seen in run ×1) | sender, links, financial, spammy, contact | F/F/F | URL | **fraud** |
| 10 | `<ORG_1> Final Reminder: If you intend to continue swimming in the Summer, we d…` | `trueblueswim.ca` | SUSPICIOUS | urgency, spammy, contact, behaviour | F/F/F | URL | **fraud** |
| 11 | `Thanks for parking at the <ORG_1>. Should you need more parking, you can purch…` | `parkedin.com` | SUSPICIOUS | — | B/B/B | URL | **fraud** |
| 12 | `Client reviews help us succeed in our community! We'd love if you could leave …` | `jbbr.io` | SUSPICIOUS | sender, links, contact, behaviour | F/F/F | URL | **fraud** |
| 13 | `Hi <PERSON_1>, your feedback is important to us! Leave a review or contact us …` | `jbbr.io` | BLACKLISTED (seen in run ×1) | sender, links, contact, behaviour | F/F/F | URL | **fraud** |
| 14 | `HelloFresh: Next week's menu is ready! Select your meals by <DATE_1> <TIME_1>.…` | — | NO_URL | links | B/F/F | — | **fraud** |
| 15 | `ContactsExpress: <PERSON_1>, your next order of contacts just got better! Enjo…` | — | NO_URL | sender, links, spammy, contact | F/F/F | — | **fraud** |
| 16 | `You just earned 27 Points at <ORG_1>! Reward details: squareup.com Text STOP t…` | `squareup.com` | CLEARED | keyword, links, financial | F/F/F | — | **fraud** |
| 17 | `SDM: The Family & Friends event is back! Click for 20% off or use "JULFF20" on…` | — | NO_URL | keyword, sender, links, spammy | F/F/F | — | **fraud** |
| 18 | `SDM: Fri & Sat ONLY! Earn $25 in value - that's 25,000 points! View your offer…` | — | NO_URL | keyword, sender, links, financial, spammy, contact | F/F/F | — | **fraud** |
| 19 | `community.com Early access is yours ✅ Whitecaps FC single match presale for th…` | `community.com` | SUSPICIOUS | keyword, urgency, sender, links, spammy, contact | F/F/F | URL | **fraud** |
| 20 | `Your estimated seating time: <TIME_1>-<TIME_2>. Download Yelp app to see live …` | — | NO_URL | links | B/F/F | — | **fraud** |
| 21 | `KITS: Save 20% off your contacts! The matches are getting tense, don't miss a …` | — | NO_URL | sender, links, spammy | F/F/F | — | **fraud** |
| 22 | `Parking for plate <PLATE_1> at <LOC_1> : <LOC_1> expires at <TIME_1>. Buy more…` | `smrtpass.net` | SUSPICIOUS | urgency, links | B/F/F | URL | **fraud** |
| 23 | `PAC Live: Your tickets for FIFA FAN FESTIVAL - <DATE_1> are ready to download!…` | — | NO_URL | keyword, sender, links, spammy | F/F/F | — | **fraud** |
| 24 | `<PERSON_1>, a reminder: Payment due on your Flexiti account ending in <ACCT_FR…` | — | NO_URL | — | B/B/B | — | benign |
| 25 | `Thanks for signing up for COBS Club in bakery! Complete your sign up here: klv…` | `klv4.io` | SUSPICIOUS | keyword, sender, links, contact | F/F/F | URL | **fraud** |
| 26 | `Hi <PERSON_1>, it’s Fido. 👋 Here comes the sun… and the savings. ☀️Add a secon…` | `fido.ca` | CLEARED | financial, spammy | B/F/F | — | **fraud** |
| 27 | `Hi <PERSON_1>, don’t miss this offer from our friends at Rogers — just for Fid…` | `rogers.com` | CLEARED | financial, spammy | B/F/F | — | **fraud** |
| 28 | `RW&CO Our Private Sale ends soon. Don't miss out on 40% off! Shop Now: rw-co.c…` | `rw-co.com` | SUSPICIOUS | sender, links, spammy, contact | F/F/F | URL | **fraud** |
| 29 | `Hi <PERSON_1>, it's <PERSON_2> from the Fido store in the <LOC_1> . I want to …` | `fido.ca` | CLEARED | keyword, links, spammy, contact, behaviour | F/F/F | — | **fraud** |
| 30 | `Continue your identity verification at onfido.com` | `onfido.com` | CLEARED | keyword, links | F/F/F | — | **fraud** |
| 31 | `arrive soon. To track your delivery go to Order details: w-mt.ca. Reply HELP f…` | `w-mt.ca` | SUSPICIOUS | keyword, links | F/F/F | URL | **fraud** |
| 32 | `Hey there! Your Walmart order <ORDER_ID_1> was delivered and we'd love your fe…` | `w-mt.ca` | BLACKLISTED (seen in run ×1) | keyword, links, contact | F/F/F | URL + Brand | **fraud** |
| 33 | `Hey there! Your Walmart grocery order has been modified. Check your order deta…` | `w-mt.ca` | BLACKLISTED (seen in run ×2) | keyword, links, spammy, contact, behaviour | F/F/F | URL + Brand | **fraud** |
| 34 | `Your Walmart order is ready for pickup. Bring reusable bags and check-in when …` | `w-mt.ca` | BLACKLISTED (seen in run ×3) | links | B/F/F | URL + Brand | **fraud** |
| 35 | `Your Walmart order is ready for pickup! Bring reusable bags and check in when …` | `w-mt.ca` | BLACKLISTED (seen in run ×4) | links | B/F/F | URL + Brand | **fraud** |
| 36 | `Your confirmation code is <OTP_1>. Reply w/ Help for Help, Stop to Cancel. Mes…` | `getrave.com` | SUSPICIOUS | — | B/B/B | URL | **fraud** |
| 37 | `Your phone is confirmed. Reply HELP for Help, STOP to Cancel. Msg&data rates m…` | `getrave.com` | BLACKLISTED (seen in run ×1) | links, behaviour | B/F/F | URL | **fraud** |
| 38 | `[URGENT] <UNIVERSITY_1>: This is a test of the <UNIVERSITY_2> System. For more…` | — | NO_URL | urgency, links, spammy | F/F/F | — | **fraud** |
| 39 | `Hey Virgin Plus Member, set sail on your next vacation with an award-winning c…` | `vpc.ca` | SUSPICIOUS | sender, links, spammy, contact, behaviour | F/F/F | URL + Brand | **fraud** |
| 40 | `Hey Virgin Plus Member, check out The Holiday Shop at Ardene - your one-stop d…` | `vpc.ca` | BLACKLISTED (seen in run ×1) | keyword, sender, links, spammy, contact | F/F/F | URL + Brand | **fraud** |
| 41 | `Hey Virgin Plus Member, planning your next getaway? Book a small-group tour wi…` | `vpc.ca` | BLACKLISTED (seen in run ×2) | sender, links | B/F/F | URL + Brand | **fraud** |
| 42 | `<STOP_CODE_1> (337) <TIME_1> <TIME_2> Real-time Next Bus @ translink.ca Data r…` | `translink.ca` | SUSPICIOUS | — | B/B/B | URL | **fraud** |
| 43 | `Hi there! This is a reminder that registration is open for your <TERM_1> cours…` | — | NO_URL | — | B/B/B | — | benign |
| 44 | `Amazon: Your code is <OTP_1>. Don't share it. If you didn't request it, deny h…` | `amazon.ca` | CLEARED | keyword | B/F/B | Brand | **fraud** |
| 45 | `TD will not send you sign-in links by text. Beware of scams. Do not reveal thi…` | — | NO_URL | — | B/B/B | — | benign |
| 46 | `<OTP_1> is your one-time Amex SafeKey Code for <AMOUNT_1> at <MERCHANT_1>. Nev…` | — | NO_URL | — | B/B/B | — | benign |
| 47 | `Hello. This is Samsung Customer Service. As requested, please click on the lin…` | `sprinklr.com` | CLEARED | keyword, sender, links, contact, behaviour | F/F/F | — | **fraud** |
| 48 | `Rogers Service Message: Welcome to Rogers Satellite. You have now entered the …` | — | NO_URL | — | B/B/B | — | benign |
| 49 | `Hello, We are currently updating our employee roster and would like to confirm…` | — | NO_URL | contact | B/B/F | — | benign |
