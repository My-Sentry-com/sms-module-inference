# Design 2_1 — Inference Pipeline: Architectural Decisions

**Status:** specification written 2026-12-03, before the code. Built and tested the same day: 227 tests pass, and a live smoke run of 5 real messages with live Claude extraction succeeded. Amended the same day: decision ids renamed, the 23-key response (D2_1i-07), D2_1i-21 and D2_1i-22 added. Not yet run on a calibrated v3 bundle, because none exists. **Amended 2026-12-03 (relocation):** the folder now stands alone as the repository `BR_SMS_Design2_Inference/`, with the shared files and a calibrated bundle (`hybrid_claude-opus-4-6_02DEC2026`) in its root; the path defaults of D2_1i-01 and D2_1i-04 changed to match (see the notes there). **Amended 2026-12-03 (live test):** the live smoke test uses 5 built-in made-up messages and the calibrated bundle (D2_1i-18); it passed the same day with live `claude-opus-4-6` extraction (5 of 5 answered, no extraction errors). See the change log in `../README.md`. **Amended 2026-12-05 (combination rules):** the verdict is decided by one explicit table over the text verdict and the URL class (D2_1i-23 to D2_1i-27, full rule set in [`design2_1_inference_combination_rules.md`](design2_1_inference_combination_rules.md)); `gate_scope` is retired (D2_1i-24); the record has 45 keys and the response 25. D2_1i-06, D2_1i-07, D2_1i-08 and D2_1i-21, and the carried-over D2-13, are amended where they say so.
**Scope:** an inference pipeline that serves a **calibrated** model bundle from the v3 training notebook through Design 2's HTTP service, classifies one message or a labelled batch, and writes `metrics.json` and a readable `metrics.md`.
**Audience:** an engineer who did not see the conversation that produced this design.

**Decision numbering:**
- `D2_1i-nn`: specific to this design (the `i` is for *inference*). Until 2026-12-03 these were numbered `D2_1-nn`. They were renamed because the design 2_1 **benchmark** (`Design 2_1 Architecture_02DEC2026/`, `design2_1_depArchitecture/`) uses `D2_1-nn` for different decisions. A `D2_1-nn` id refers to that benchmark, never to this folder.
- `D2-nn`: a Design 2 decision carried over (`Design 2 Architecture_25OCT2026/`).
- `D-nn`: a Design 1 decision carried over (`Design 1 Architecture_25OCT2026/`).
- `D1_1-nn`: a Design 1_1 decision carried over (`Design 1_1 Architecture_02DEC2026/`).
- `C-nn`: a calibration decision (`Calibration Architecture/`).

---

## 1. Purpose

### 1.1 What this design is for

The earlier designs answer *how should the classifier be deployed?* by measuring speed, memory and behaviour under load. None of them answers *how good are its verdicts on new data?*: no design reads a label.

Design 2_1 is the production-shaped answer to the second question. It:

1. finds and loads a **calibrated** bundle trained by `mode1_2_production_notebook_hybridA_v3.ipynb`;
2. serves it through **Design 2's HTTP service** (FastAPI on uvicorn, `POST /classify`), the production candidate;
3. classifies **one message** (single inference) or **every row of a CSV** (batch inference), using **live** calls to the language model (Claude);
4. when the CSV has labels, computes **accuracy and every related metric**, plus probability-quality metrics for the calibrated score;
5. keeps the **performance figures** Designs 1–3 record (load decomposition, startup-to-ready, memory, per-stage latency, client and server latency, throughput, retries, blacklist build-up);
6. writes everything to one run folder: `metrics.json` (machine-readable), `metrics.md` (readable), per-message predictions and the raw logs.

### 1.2 What this design is not

- **Not a benchmark of deployment shapes.** Design 2's concurrency sweep, worker sweep and framework baseline are not repeated. The service runs at the configured concurrency only.
- **Not a training or calibration step.** It never fits anything. It applies what the v3 notebook fitted.
- **Not a holdout evaluator.** The batch datasets this pipeline scores are, by decision of the product owner (2026-12-03), never part of the training data, in full or in part. Every labelled row is evaluated; there is no "test rows only" setting (D2_1i-14).
- **Not a change to any other folder.** Designs 1, 1_1, 2, 3 and 4, the training notebooks, the bundles and the reference data are read, never written (D2_1i-01).

---

## 2. Carried over unchanged

| Source | Decisions | What they fix |
|---|---|---|
| Design 1 | D-01…D-24 (as amended by its change log) | The classification path, stage by stage: URL verdict, SenderID verdict, extraction, feature rows, GO/OW/DT, the 2-of-3 vote, the override gate (without OVR#1 since D2_1i-23; the combination table follows it), reason codes, explanation, the record. Pinned r0 blacklist with an in-memory working copy and no write path (D-09). Checkpointing off (D-11). Shadow scoring: extraction runs even when an override fires (D-16). |
| Design 1_1 | D1_1-02…D1_1-07, D1_1-09, D1_1-10 | Calibrator validation at load (fail closed), `calibration_version`, the 43-key record, the calibrated risk band (placeholder), the headline `score` staying threshold-normalised, the explanation staying unchanged, parity with the v3 notebook, recalibration cadence. |
| Design 2 | D2-01…D2-06, D2-08, D2-10…D2-17 | One uvicorn worker by default; bind first, load in the background; size limits; the thread pool; the blacklist lock; Prometheus metrics; the heartbeat; `gate_scope` surfaced at `/readyz` (D2-13, **amended by D2_1i-24**: `gate_scope` is retired and `/readyz` reports `combination_rules_version` in its place); API-key auth; the response contract (extended by D2_1i-07). |
| Calibration | C-01…C-08 | How the calibrators were fitted and what the bundle's `calibrators` key holds. |

Design 2's D2-18 (extraction-failure policy) is **extended**, not replaced: D2_1i-06 adds a fourth policy and makes it the default.

---

## 3. Decisions

### D2_1i-01 — One independent folder; shared files are read through path settings

Everything this design runs lives in `Deployment_Architecture/design2_1_inference/`. That covers the runtime, the service, the inference pipeline, the tests, the notebook, these documents and the run outputs. **No code imports from another design folder.** The runtime is a copy, not an import, so changes elsewhere cannot change this pipeline's behaviour.

Three kinds of file are shared with the other designs and are **read, not copied**:

| Shared file | Why it is not copied | Setting that locates it |
|---|---|---|
| Reference data: whitelist, blacklist r1 (r0 if r1 is absent; amended 2026-12-03), brand map, curated domains, SenderID denylist (about 830 MB, Git LFS) | Copying would double the repository size, and a second copy could drift from the pinned versions | `DATA_DIR` (default: the folder's parent, `Deployment_Architecture/`), plus one setting per file name |
| `url_verdict_v2_1.py` | D-05: used byte-for-byte unchanged by every design | `URL_VERDICT_DIR` (default `DATA_DIR`) |
| `Additional Production Modules/` (`senderid_verdict.py`, `brand_matching.py`) | Same as above | `MODULES_DIR` (default `DATA_DIR / "Additional Production Modules"`) |
| Model bundle | Produced by the v3 notebook, one per training run | `BUNDLE_PATH` or the bundle search (D2_1i-04) |

Every setting has a documented default and can be overridden, so the folder can later be pointed at data elsewhere without editing code. The same settings reach the service subprocess through environment variables (`DESIGN2_1_DATA_DIR`, `DESIGN2_1_URL_VERDICT_DIR`, `DESIGN2_1_MODULES_DIR`), because a uvicorn worker is a separate process that cannot receive Python objects (D2-01).

**Why:** the product owner asked for a folder "independent of the current folders' contents" that "can be pointed elsewhere later".

**Amended 2026-12-03 (relocation).** The folder now stands alone as the repository `BR_SMS_Design2_Inference/`, and the shared files listed above sit in its root rather than in a parent `Deployment_Architecture/`. The defaults changed accordingly, and nothing else did: `DATA_DIR` defaults to the repository root (so `URL_VERDICT_DIR` and `MODULES_DIR` follow), `ENV_FILE` to the root's `.env`, and the runtime's and service's default bundle to the calibrated bundle in the root. The default blacklist is `blacklist_v1.1_r1.json`, the one the bundle's manifest records, with `blacklist_v1.1_r0.json` as the fallback when r1 is absent (`design2_1/config.py` `default_blacklist_path()`). The shared files are still only read, and every location is still a setting, so the old layout keeps working by setting `DATA_DIR` (or `DESIGN2_1_DATA_DIR`) to `Deployment_Architecture/`.

### D2_1i-02 — The deployment shape is Design 2's HTTP service

Single and batch inference both go through `POST /classify` on a locally started service. They never call the classifier in-process.

- The pipeline starts the service as a **separate process** (`python -m service`), exactly as an operator would. It waits for readiness and stops it with SIGTERM.
- The service binds to `127.0.0.1` only, on a free port chosen per run.
- The service's API key is a **random token generated per run**, passed only through the subprocess environment (`DESIGN2_1_SERVICE_API_KEY`) and never written to any file.

**Why:** the product owner chose to build Design 2 first. Going through HTTP means the figures include transport and service overhead, so they describe the production candidate, not a library call.

### D2_1i-03 — The runtime is Design 1_1's runtime plus Design 2's blacklist lock

The runtime package `design2_1/` is:
- a copy of `design1_1/` (Design 1 plus calibration: `calibration.py`, the 43-key record, `require_calibrators`);
- plus Design 2's one change to `classifier.py`: the optional blacklist lock (D2-08);
- plus two changes of its own:
  1. **`_paths.py` reads the path settings** from D2_1i-01's environment variables, falling back to the defaults;
  2. **`require_extractor_match`** (D2_1i-05): at load, the calibrators' recorded extractor must match the configured one.

Everything else is byte-identical to `design1_1/`. A parity test enforces that while `design1_1/` is present next to this folder, and skips itself cleanly when it is not, so independence is kept.

> **Amended 2026-12-05:** the combination rules change `gate.py`, `reasons.py`, `explanation.py`, `placeholders.py` and `classifier.py` and add `combination.py` (D2_1i-23 to D2_1i-27). Retiring `gate_scope` changes `config.py` and `provider.py` (D2_1i-24). `tests/test_runtime_copy.py` allows exactly these.

### D2_1i-04 — Bundle selection: an explicit path, or a search that must find exactly one match

The v3 notebook writes each training run to its own folder with a run stamp in the file name:

```
outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_<RUN_STAMP>.pkl
outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_manifest_<RUN_STAMP>.json
RUN_STAMP = <dataset prefix>_<model>_<DDMMMYYYY>[_rN]      e.g. hybrid_claude-opus-4-6_02DEC2026
```

Rules, in order:

1. **`BUNDLE_PATH` set:** that file is used. No search. It must exist.
2. **Otherwise, search:** every file matching `BUNDLE_GLOB` (default `output_5_direct_inference_bundle*.pkl`) under `BUNDLE_SEARCH_ROOT` (default `DATA_DIR`, since the 2026-12-03 relocation; before, `DATA_DIR / "outputs_hybridA_v3"`), recursively. In this repository the search finds `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` in the root; a v3 output folder placed under the root is searched too, so narrow with `BUNDLE_RUN_STAMP` if both are present.
3. **Each candidate is judged through its manifest**, without unpickling. The manifest's name is derived from the bundle's: `output_5_direct_inference_bundle_<stamp>.pkl` ↔ `output_5_direct_inference_bundle_manifest_<stamp>.json`, or the unstamped pair. A candidate is **rejected**, with the reason recorded, when:
   - its manifest is missing or unreadable;
   - the manifest has no `calibration_artefacts`, or they say calibration was disabled, and `REQUIRE_CALIBRATORS` is on;
   - the calibrators' recorded extractor model differs from `CLAUDE_MODEL` and `REQUIRE_EXTRACTOR_MATCH` is on;
   - its stamp does not start with `BUNDLE_DATASET_PREFIX + "_"` (when that is set);
   - its stamp is not exactly `BUNDLE_RUN_STAMP` (when that is set).
4. **Exactly one accepted candidate is required.** Zero or several stops the run with a table of every candidate and its reason. Nothing is ever chosen implicitly. To choose among several, set `BUNDLE_RUN_STAMP` or `BUNDLE_PATH`.
5. **The choice is recorded** in `metrics.json`: path, SHA-256, run stamp, manifest path, and every rejected candidate with its reason.

The manifest is only a pre-filter. The runtime still validates the pickled calibrators at load (D1_1-02, D2_1i-05), so a manifest that misdescribes its bundle cannot slip through.

**Why exactly one:** the product owner chose it (2026-12-03). In production, two training runs must never silently swap models.

### D2_1i-05 — Load-time requirements: calibrators present, valid, and fitted with this extractor

The service loads the bundle with:

| Setting | Default | Effect when the condition fails |
|---|---|---|
| `REQUIRE_CALIBRATORS` | `True` | The bundle has no `calibrators` key → the load fails (D1_1-01) |
| Calibrator validation | always | A map missing, an unknown method, Platt `coef ≤ 0`, a malformed isotonic map, or `voters_used ≠ [go, ow, dt]` → the load fails (D1_1-02) |
| `REQUIRE_EXTRACTOR_MATCH` | `True` | `calibrators["extractor"]["model_name"]` is absent or differs from the configured extractor model → the load fails |

A failed load exits the service process non-zero, and the pipeline stops with the service's error text. Tests of a bundle without calibrators (the v2 shape) switch both requirements off **explicitly**. That is the only way to run without calibrators. The live smoke test runs the calibrated bundle with both requirements on (amended 2026-12-03; before, it ran the v2 bundle with both off).

**Why the extractor check:** calibrators map the voters' scores as they behaved with one extractor. With another extractor the indicators shift, so the scores shift, and the "probabilities" become wrong with no visible sign (calibration spec §6, D1_1-10).

### D2_1i-06 — Extraction failure: fail closed on the vote only (new default policy `fail_closed_vote`)

When the language-model call fails after its retries:

| Override fired? | Response | Why |
|---|---|---|
| **Yes** (blacklisted link, denylisted sender, …) | **200 with the verdict** (`fraud`) and its override reasons. Vote-based fields are **null**: `score`, `shadow_score`, `confidence`, `risk_band`, `calibrated_score`, `calibrated_shadow_score`, `calibration_label`, `calibrated_vote_agree`, `calibrated_risk_band`, and the vote reason codes (`VOTE_FIELDS`, D2_1i-07). `coverage` = `degraded`. The sentence ends "The language-model assessment was unavailable, so the models were not consulted." | The override verdict does not use the language model, and its reasons are complete. Withholding it would discard a fully explained verdict during an outage. |
| **No** | **503 `extraction_unavailable`** with the `event_id`. No verdict. | A vote on empty indicators has no real basis; returning it would be a verdict without reasons. |

This is a fourth value of Design 2's `extraction_failure_policy` and the **default** here. Design 2's three policies (`degraded`, `fail_closed`, `design1_parity`) remain available but are not used by default.

**Why:** the product owner (2026-12-03): in production, a verdict must come with reasons and scores. Override verdicts already do; vote verdicts on failed extraction do not.

**Amended 2026-12-05 (D2_1i-27).** "Override fired" now means the gate fired **or** a flagging link row of the combination table decided. A failed extraction with a blacklisted, learned, unrecognised or unresolvable link is therefore answered with the verdict, as before; one with a cleared link or none is `R5_TEXT_UNAVAILABLE` and the policy above decides, as before.

### D2_1i-07 — The response: the design 2_1 contract, 23 keys

> **Amended 2026-12-05 (D2_1i-23):** two keys are appended after the 23 below, `fired_rule` and `user_message`, so the response has **25 keys**. The first 23 keep the benchmark's order, and the benchmark comparison test checks those 23 (`contract.BENCHMARK_RESPONSE_KEYS`). A client written for the benchmark reads this response unchanged, ignoring the two extra keys. Under `deterministic_only`, `user_message` is null.

`RESPONSE_KEYS` is Design 2's 17 fields plus 6 calibrated fields, **23 keys in the same order as the design 2_1 benchmark service** (`../design2_1_depArchitecture/service/contract.py`). There is therefore one "design 2_1" response contract: a client written for either service reads both. `tests/test_policy_and_calibrated_response.py` compares the two lists, and the vote fields, by reading the benchmark's source when that folder is present. It does not import it, so this folder stays independent.

Order: `event_id`, `decision_path`, `coverage`, `verdict`, `score`, `shadow_score`, `calibrated_score`, `calibrated_shadow_score`, `calibration_label`, `calibrated_vote_agree`, `confidence`, `risk_band`, `calibrated_risk_band`, `reason_codes`, `reason_text`, `primary_domain`, `sender_verdict`, `override_fired`, `model_version`, `calibration_version`, `blocklist_version`, `checked_at`, `server_internal_ms`.

| Calibrated field | Value (passed through from the 43-key record unchanged) |
|---|---|
| `calibrated_score` | The calibrated combined probability when the **vote** decided the verdict; null when an override fired. The same rule as `score`. |
| `calibrated_shadow_score` | The calibrated combined probability when an **override** decided; null otherwise. The same rule as `shadow_score`. |
| `calibration_label` | What `calibrated_score` is, e.g. `"calibrated probability of fraud (platt, fitted on idx_val)"`. |
| `calibrated_vote_agree` | `true` / `false`: does the calibrated probability (≥ 0.5 = fraud) agree with the 2-of-3 vote? |
| `calibrated_risk_band` | `low` / `medium` / `high` on the calibrated probability. Placeholder cuts 0.20 / 0.50 (D1_1-05). |
| `calibration_version` | The 16-hex-character hash of the bundle's calibrators (D1_1-03). |

All six are null when the bundle has no calibrators.

**When the vote is not reported** (D2_1i-06), `VOTE_FIELDS` are removed: `score`, `shadow_score`, `confidence`, `risk_band` and the five per-message calibrated fields, `calibration_label` included because it labels a value that is gone. `calibration_version` stays, because it describes the loaded bundle. A NOT_CHECKED response that the service decides itself (over the size cap, no event id) carries `calibration_version` only, exactly like the runtime's own not-checked record.

**History.** On 2026-12-03 this folder first returned 21 keys: the four primary calibrated fields, in a different order, with `calibration_label` kept when the vote was withheld. It was aligned the same day (change B) so that design 2_1 has one contract. The metrics did not change, because they are computed from the full record (D2_1i-08), which always carried all six fields.

`/readyz` also reports `model_version`, `calibration_version`, the calibration description and the configured extractor, so a client can record exactly what it was talking to.

### D2_1i-08 — The full 43-key record is logged server-side for every answered request

> **Amended 2026-12-05 (D2_1i-23, D2_1i-24):** the record has **45 keys**: `fired_rule`, `rule_evidence` and `user_message` added, `gate_scope` removed. `rule_evidence` is the evidence behind each decision (combination rules spec §7).

The service runs with Design 2's `full_trace_log` on, which writes the whole runtime record next to the content-free log line. The pipeline reads it after the run:
- for the metrics the response cannot support: the vote-only view, per-voter metrics, score–vote agreement, per-stage timings, retries;
- for troubleshooting a single message.

The log holds message-derived content: the domain, the extracted fields and the sender verdict. Design 2 refuses `full_trace_log` unless the service is bound to loopback (D2-11), and this pipeline always binds to `127.0.0.1`. The run folder is gitignored.

A 503 under `fail_closed_vote` **also** logs its record: the runtime computed it before the policy refused to answer. That record shows why the extraction failed (`extraction.error`, attempts, backoff) without the client ever seeing a verdict. Design 2 counted only the timings of a 503.

### D2_1i-09 — Batch: concurrent POSTs, results written as they arrive, resumable

- **Transport:** one `POST /classify` per row, over `CONCURRENCY` keep-alive connections (default **4**). No batch endpoint is added; the per-message contract stays the one production uses.
- **Durability:** each result (status, response, client latency, error, attempt number, timestamps) is appended to `results.jsonl` the moment it arrives, under a lock, one line per answer. A crash loses at most the in-flight requests.
- **Resume:** `--resume <run folder>` re-reads `results.jsonl`. Rows whose latest result is a 200 are skipped. Every other row (503, transport error, never sent) is sent again. A fresh service process is started for the resumed part.
- **Spend:** the pipeline prints the worst-case number of language-model calls (rows to send × 3 attempts) and stops unless `CONFIRM_SPEND` / `--confirm-spend` is set, as every existing harness does. `MAX_MESSAGES` caps a run.
- **Timeout:** the client's per-request timeout (default 900 s) is far above the extractor's worst case (about 186 s, D2-06), so the client never abandons a request the service is still working on.

**Why 4 connections:** Design 2's sweep showed throughput rising with concurrency while vendor-bound. Four keeps a modest load on the vendor's rate limits; it is a setting.

### D2_1i-10 — Blacklist working copy: accumulates across the batch, and is reported

The runtime's blacklist working copy learns domains it sees, which raises their counters, exactly as production would (D-09). It is never written to disk. At shutdown the service dumps the mutations (Design 2's `mutation_dump_dir`), and `metrics.json` reports their count and the domains affected.

**Consequence, recorded:** with more than one connection, requests are processed in a non-deterministic order. Two messages naming the same new domain can therefore see the domain's counter in a different order from run to run, which can occasionally change a URL verdict. The effect is visible in the mutation report.

### D2_1i-11 — One uvicorn worker

With several workers, each has its own blacklist working copy, and they diverge (D2-09). One worker keeps the build-up coherent. Throughput is vendor-bound, not CPU-bound, so one worker with a 40-thread pool is not the bottleneck at 4 connections.

### D2_1i-12 — Dataset contract

A batch dataset is a `.csv`, `.json` or `.txt` file (UTF-8; a leading byte-order mark is ignored), chosen by its suffix (D2_1i-22). For `.csv` and `.json`:

| Field (CSV column / JSON key) | Required | Use |
|---|---|---|
| `sender`, `message`, `receiverISOCountryCode` | yes (names are settings) | The classifier's inputs. A JSON key must be in every object; its value may be null. |
| `ID_COLUMN` (default `dataset_row_id`) | no | Becomes `event_id`. Without it, the 1-based row or object number is used. Duplicate ids stop the run before anything is sent. |
| `LABEL_COLUMN` (default `label`) | no | Ground truth (D2_1i-13). Without it, the run produces predictions and performance figures, and the classification metrics are reported as "no labels". |

A `.txt` file holds one message per non-blank line and nothing else:
- `event_id` is the line number;
- sender and country come from `TXT_SENDER` / `TXT_COUNTRY`, which are null if unset;
- there are no labels.

Empty cells and JSON nulls are sent as JSON `null`, which the runtime treats as missing (D-22). JSON numbers and booleans become text (a label `1` becomes `"1"`). A nested object or list is refused.

### D2_1i-13 — Label mapping

The labels and the classifier speak different words. One documented mapping, in `inference/labels.py`, decides how they meet:

| | Fraud (positive class) | Benign (negative class) |
|---|---|---|
| Classifier verdict | `fraud` | `benign` |
| Default `FRAUD_LABELS` | `SPAM`, `fraud`, `1` | |
| Default `BENIGN_LABELS` | | `HAM`, `benign`, `0` |

- Matching is case-insensitive and ignores surrounding spaces. The two sets must not overlap; that is checked at startup.
- **Fraud is the positive class**, so precision and recall describe how well fraud is caught.
- A label that is empty, or in neither set, makes its row **unlabelled**. The row is still classified, but left out of the metrics and counted by reason, with the distinct unknown values listed.

### D2_1i-14 — Who is evaluated

A row counts in the classification metrics when it has a mapped label **and** a `fraud` or `benign` verdict. Every other row is counted, by reason, under `coverage`:

| Reason | Meaning |
|---|---|
| `unlabelled` | Label empty or not in either set |
| `no_verdict_extraction_unavailable` | 503 under `fail_closed_vote` (D2_1i-06) |
| `not_checked` | The service did not classify it (empty message, over the size cap, no event id) |
| `transport_error` | No HTTP answer (connection failure, timeout) |
| `other_http_error` | Any other non-200 status |

There is **no holdout or "test rows only" setting.** The datasets this pipeline scores never contain training data (product owner, 2026-12-03). If that ever changes, the metrics would be optimistic, and this decision must be revisited.

### D2_1i-15 — The metrics

Every figure is computed in `inference/evaluate.py` from three inputs: the dataset's labels, the client results and the server-side records. All are written to `metrics.json` and rendered in `metrics.md`.

| Group | Figures | Source |
|---|---|---|
| **Coverage** | Rows, sent, answered by status, evaluated, excluded by reason (D2_1i-14), unknown label values | client results, labels |
| **Classification: final verdict** | Confusion matrix (TP, FP, TN, FN), accuracy, balanced accuracy, precision, recall (sensitivity), specificity, F1, false-positive rate, false-negative rate, Matthews correlation, support per class | response `verdict` |
| **…by decision path** | The same, separately for `deterministic_override` and `ensemble_vote` | response `decision_path` |
| **…by coverage** | The same for `full` and `degraded` responses | response `coverage` |
| **Vote-only view** | The same, using the 2-of-3 majority alone on every record with a successful extraction, ignoring the overrides. It shows what the override gate adds. | records `voters.majority` |
| **Per voter** | The same for GO, OW and DT individually | records `voters.*.vote` |
| **Ranking** | ROC-AUC and average precision (PR-AUC) for the threshold-normalised combined score (`score` or `shadow_score`) and, when present, the calibrated combined score | responses |
| **Calibration** (only with calibrators) | Brier score, log loss (probabilities clipped to [1e-6, 1−1e-6]), expected calibration error, 10 equal-width reliability bins (count, mean predicted, observed fraud fraction) for the calibrated combined score, and per voter. Brier score of the uncalibrated combined score as the "before" reference, labelled as not a probability. | responses, records |
| **Agreement** | Rates of `score_vote_agree` and `calibrated_vote_agree` | records |
| **Reasons** | Reason-code counts, override-arm counts, primary-reason counts among false positives and false negatives | responses, records |
| **Errors** | The event ids of false positives and false negatives (capped at 50 each in `metrics.md`, all in `predictions.csv`), and of 503s and transport errors | all |
| **Performance** | Startup-to-ready; load decomposition per reference file and bundle stage; memory (RSS/USS) at ready and at shutdown; client latency (mean, p50, p95, p99, max); server latency (`server_internal_ms`); transport overhead (client − server); throughput (answers per second, wall time); per-stage latency (mean, p95) including extraction and the lock wait; extraction retries and backoff sleep | client results, `/readyz`, service log, records |
| **Blacklist build-up** | Mutations during the run and the domains affected (D2_1i-10) | shutdown dump |
| **Provenance** | Run id, dataset path and SHA-256, row count, bundle choice (D2_1i-04), `model_version`, `calibration_version`, calibration description, extractor and model, service settings (no secrets), label mapping, timestamps, machine | all |

Thresholds are those of the classifier (the vote, the override). No metric re-thresholds a score. A score-based metric that cannot be computed (a single class present, no calibrators, too few rows) is reported as `null` with the reason, never as zero.

### D2_1i-16 — The run folder

```
outputs/<run_id>/                    run_id = <UTC yyyymmddThhmmssZ>_<dataset file stem>
├── run_config.json                 every setting (no secrets) and the bundle choice
├── results.jsonl                   one client result per answer, appended live (resume source)
├── service/                        one subfolder per service start (a resumed run adds one)
│   └── start_<n>/
│       ├── logs/requests_<pid>.jsonl    ready/shutdown events, one line per request, full records
│       ├── dumps/blacklist_mutations_<pid>.json
│       ├── service_stdout.txt  service_stderr.txt
│       └── readyz.json
├── predictions.csv                 one row per dataset row: id, label, mapped label, status, verdict,
│                                   decision_path, coverage, scores, reason codes, outcome (TP/FP/TN/FN/excluded)
├── metrics.json                    every figure in D2_1i-15, machine-readable
└── metrics.md                      the same, readable
```

Single inference writes `single_<run_id>/response.json` and `record.json` (the full record, from the service log) under `outputs/`.

### D2_1i-17 — The notebook mirrors the modules verbatim

`design2_1_inference.ipynb` is the whole pipeline in one place, for understanding, troubleshooting and analysis. Its sections follow the v3 training notebook's form: numbered sections, a markdown cell explaining each, one configuration cell to edit, and a summary at the end.

- The **pipeline code** (settings, label mapping, bundle search, dataset loading, service process, client, evaluation, report) appears **verbatim** in the notebook's code cells. They are generated from the `.py` files by `tools/build_notebook.py`, with only the imports between pipeline modules removed (those names are already defined in the notebook). A test fails if a cell and its module differ, so the notebook and the command line can never compute different metrics.
- The **runtime and the service** are not inlined. They run in their own process (D2_1i-02), started from this folder's `service/` package, exactly as the command line does. Inlining roughly 3,000 lines of classifier would create a second copy to keep in step, which the parity tests already guard in the `.py` form.
- The notebook adds analysis cells that the command line does not need: tables of the predictions, the confusion matrix and the reliability bins, and a per-message drill-down that shows the response and full record for any event id.
- **Resume** in the notebook is one call to `run_batch_pipeline(…, resume_dir=…)` in Section 13, not the stage-by-stage sections. A resume reuses the run's own settings and bundle, which needs every stage function defined. This is the same call the command line makes.

### D2_1i-18 — Tests

| Kind | What it proves | Data |
|---|---|---|
| Parity with the v3 training notebook | Feature rows, GO, OW, DT, override gate and calibration maths compute exactly what the notebook computes (D1_1-09) | notebook source; skipped if the notebook is absent |
| Runtime copy | `design2_1/` differs from `design1_1/` only where D2_1i-03 allows; skipped if `design1_1/` is absent | source files |
| Calibration and record | Validation, version, extractor match, 43-key record, score/shadow mirroring; the bundle's own calibrators are applied as written and pass both load checks | synthetic calibrators on the calibrated bundle's GO/OW/DT; the bundle itself; a temporary copy with its calibrators removed (the v2 shape) |
| Contract and policy | 23-key response in the design 2_1 benchmark's order (compared with its source); `fail_closed_vote` returns 503 without an override and a vote-free 200 with one; calibrated fields removed when the vote is not reported | synthetic records, FastAPI test client |
| Pipeline | Label mapping; bundle search (exactly one, every rejection reason); dataset checks; client resume; every metric on hand-computed synthetic results; the report renders | synthetic files and records |
| Notebook | Every generated cell equals its module | notebook JSON |
| Options (D2_1i-21) | `inference/options.py` equals the runtime's and service's lists; Section 2 names every accepted value and explains both values of every boolean; unlisted values are refused with the full list; the CLI choices come from `options.py` | source files, notebook JSON |
| File inputs (D2_1i-22) | `.csv` (with a BOM), `.json` (object, array, refusals), `.txt` (blank lines, line ids); single-message file: one message accepted, several refused with the count and batch advice (before any service start), label precedence; one message from a `.json` file through a real service | synthetic files |
| Blacklist default | `blacklist_v1.1_r1.json` when `DATA_DIR` holds it, else r0; an explicit path wins; the classifier here loads r1 | temporary folders, the reference data |
| Built-in live messages | The live test's 5 messages load as a labelled dataset (both classes, 15-call ceiling), and the URL gate routes them as the live test expects: the `example.net` message is overridden, the others reach the vote. Runs on every `pytest`, without Claude | `tests/helpers.py` `LIVE_MESSAGES`, null extraction |
| Live smoke (opt-in) | The whole pipeline end to end with live Claude extraction: every answer is a 200 with the 23 keys, no extraction errors, the extractor is `claude-opus-4-6`, the URL override and the vote are both exercised, and every answer that reports the vote carries calibrated fields. Plumbing only: no verdict is asserted | 5 built-in made-up messages (`tests/helpers.py` `LIVE_MESSAGES`), the calibrated bundle with both requirements on; `ANTHROPIC_API_KEY` from `.env`; runs only with `DESIGN2_1_LIVE=1` (at most 15 calls) |

**Amended 2026-12-03 (live test).** The live smoke test used to take 5 rows of `hybrid_sms_dataset.csv`, the training corpus, and the v2 bundle with both requirements off. It now uses 5 built-in made-up messages and the calibrated bundle with both requirements on. *Why:* the corpus is not in this repository, so the test could not run; corpus rows are training data, which an inference run never sends (D2_1i-14); and the test should exercise the bundle a real run uses, calibrated fields included. Its purpose is unchanged: a pre-flight check of the live extraction path after changes to the extraction code, the model, the bundle or the environment. It does not measure accuracy; a new dataset is checked by sending its first rows (`python -m inference.batch --dataset … --max-messages 5 --confirm-spend`).

### D2_1i-19 — Performance figures kept from Designs 1–3

| Figure | Kept here? | Where |
|---|---|---|
| Load decomposition per reference file and bundle stage (D-14) | yes | `/readyz` ready event → `metrics.performance.load` |
| Startup-to-ready (D2-04) | yes | service ready event, plus measured from outside by the pipeline |
| Memory at ready and at shutdown, RSS and USS (D2-10) | yes | ready event, shutdown dump |
| Per-stage latency (D-13) | yes | records' `timing_ns` |
| Client vs server latency, transport overhead (D2-05) | yes | client results |
| Throughput at the configured concurrency | yes | client results |
| Extraction retries and backoff | yes | records |
| Prometheus `/metrics` | yes, served | scraped once at the end of a run into `metrics.json` |
| Concurrency and worker sweeps, framework baseline (D2-07, D2-09, D2-10) | **no** | Benchmark questions, answered by Design 2 |
| Queue drain and arrival rate (Design 3) | **no** | Design 3's shape, not used here |

### D2_1i-20 — Secrets

- The extractor key is read from the environment, or copied from the repo-root `.env` (`ENV_FILE`) into the environment, one named variable only. It is never printed, logged or written to a file.
- The service key is random per run (D2_1i-02).
- `run_config.json` and `metrics.json` name the environment variables, never their values.

### D2_1i-21 — Every setting with a fixed list of values lists every value, in one place

**Problem (2026-12-03).** The notebook showed `GATE_SCOPE = "non_whitelisted"` with no hint that `"blacklisted_only"` was also accepted. A reader could not tell a choice existed.

**Decision.** `inference/options.py` lists every accepted value, and what it does, for each such setting:

| Setting | Accepted values | Default |
|---|---|---|
| ~~`GATE_SCOPE`~~ | ~~`non_whitelisted`, `blacklisted_only`~~ | Retired 2026-12-05 (D2_1i-24) |
| `LLM_METHOD` | `CLAUDE` (this pipeline); `API`, `LOCAL` (runtime and stand-alone service only) | `CLAUDE` |
| `EXTRACTION_FAILURE_POLICY` | `fail_closed_vote`, `fail_closed`, `degraded`, `design1_parity` | `fail_closed_vote` |
| Dataset / single-message file type | `.csv`, `.json`, `.txt` | — |
| `SINGLE_SOURCE` | `text`, `file` | `text` |

It is enforced as well as documented:
- `PipelineSettings.validate()` checks each setting against that list. A refused value is reported with every accepted value and its meaning.
- The `--policy` flag of `inference.batch` takes its `choices` from `options.py`. The service's `--llm-method` takes its from the runtime's `VALID_*` list, which is no longer retyped. (`--gate-scope` was removed from both with D2_1i-24.)
- `tests/test_options.py` fails if:
  - `options.py` differs from the runtime's lists (`design2_1/config.py`) or the service's (`service/settings.py`);
  - the notebook's Section 2 stops naming any accepted value;
  - a `True`/`False` setting in Section 2 does not explain both values.

**`LLM_METHOD` accepts only `CLAUDE` in this pipeline.** The runtime also knows `API` and `LOCAL`, but this pipeline's parts are built for Claude only: the key handling, `CLAUDE_MODEL`, the spend estimate and the extractor check against the bundle. `API` would run but report the wrong model. `LOCAL` would demand a key it does not need. A value that half-works is refused instead. The stand-alone service (`python -m service`) still accepts all three.

**Why:** the user asked (2026-12-03) that every limited-choice variable have all its options captured and documented, so the `GATE_SCOPE` problem cannot recur.

### D2_1i-22 — Input files: `.csv`, `.json`, `.txt` for a batch; one message from a file

**Batch.** `DATASET_PATH` may be a `.csv`, `.json` or `.txt` file (D2_1i-12). One loader (`inference/dataset.py`) reads all three into the same rows, so every check after reading is the same code.

**Single message.** `SINGLE_SOURCE` (CLI: `--message` or `--message-file`) chooses typed text or a file. A file is read by the **batch loader**, with the same column names and label mapping, and must hold **exactly one message**:

| File holds | Result |
|---|---|
| 0 messages | Refused: "holds no message". |
| 1 message | Classified. `.csv` / `.json`: sender, country, id and label come from the file. `SINGLE_SENDER` / `SINGLE_COUNTRY` are not used, and a note says so. `SINGLE_LABEL` applies only when the file has no label. `.txt`: the text comes from the file, and `SINGLE_SENDER` / `SINGLE_COUNTRY` / `SINGLE_LABEL` fill the rest. |
| more than 1 | Refused with `TooManyMessages`: the error states the count and the exact settings (`RUN_BATCH = True`, `DATASET_PATH = …`) or command (`python -m inference.batch --dataset …`) that run the file as a batch. It is raised before the bundle search or any service start, so nothing is sent or spent. `MAX_MESSAGES` is ignored here, so it cannot hide the extra messages. |

`source.json` in the single-run folder records the source: typed text, or the file's path, type and SHA-256, and where the label came from.

**Why:** the user's decision (2026-12-03): "accept all three files but check that there is only one row in the file when in single message mode … the batch mode should also accept all three file types".

### D2_1i-23 — One explicit table combines the text verdict and the URL verdict

**Problem (Notion DEVTG-1598, status 2026-10-13).** The three rules ("text fraud: flag; text benign and URL suspicious: flag with the URL as the reason; text benign and URL cleared or absent: allow") did not exist as rules. "Text fraud wins" was a side effect of the override gate. "Suspicious URL flags" depended on a config string (`gate_scope`) whose module default was the opposite. Nothing said to the user why a link was or was not trusted.

**Decision.** `design2_1/combination.py` holds a table, as data, of every (text verdict × URL class) pair and its outcome: flag, the vote, or defer. The full table, the inputs and the outcomes are in [`design2_1_inference_combination_rules.md`](design2_1_inference_combination_rules.md).
- **URL Hard Override #1 leaves the gate.** The table's URL rows replace it. The gate keeps OVR#2 to OVR#4 and is checked first.
- **The text verdict is the vote before any override** (`Scores.majority_vote`). The voters are untouched.
- **`url_verdict_v2_1.py` is not modified.** The URL class is read from what it already returns, and a test guards the two trace fields the table depends on.
- **When the text and a flagging link both say fraud, the link rule is recorded as deciding.** It needs no language model, and recording it this way keeps `decision_path`, `score` and `shadow_score` exactly as before for those messages.
- **The record gains `fired_rule`, `rule_evidence` and `user_message`; the response gains `fired_rule` and `user_message`** (appended after the benchmark's 23 keys). `/readyz`, `metrics.json` and `metrics.md` report the table's version and the rule behind every answer, false positive and false negative.
- **`tests/test_combination_rules.py`:**
  - fails unless the table covers every pair;
  - fails unless the table matches both the hand-written expected table and the spec document (including its version);
  - checks that, compared with the retired gate, only the rows D2_1i-25 changes behave differently.

**Why:** the product owner (2026-12-05) accepted the recommendation to make the rules explicit, rather than document the gate. *Alternatives considered:* spec §9.

### D2_1i-24 — `gate_scope` is retired

**Decision.** `gate_scope` is removed from the runtime config, the service settings and command line, the pipeline settings, command line and notebook, the record and `/readyz`.
- **Its old `non_whitelisted` behaviour is what the table does.** Under the table, an unrecognised link always flags.
- **Passing it is refused with the reason** (`design2_1/config.py` `RETIRED_SETTINGS`), not ignored.
- **A run started under it cannot be resumed,** because its answers came from the gate, not the table.
- **The load-time guards that applied only under `non_whitelisted` now always apply:** url_verdict ≥ 2.1 and a non-empty whitelist.
- **The URL module is called with its own default scope.** That only sets its `url_hard_override` flag and the wording of a SUSPICIOUS reason, and the table reads neither.

**Why:** the product owner (2026-12-05) chose to remove it completely, rather than keep it for replaying old runs. Old runs stay reproducible from the git history. With the setting gone, a deployment can no longer run a different rule set from every recorded figure because a value was set differently. The URL module's default (`blacklisted_only`) and the pipeline's (`non_whitelisted`) no longer disagree, because neither is read. **Found while deciding:** under `blacklisted_only`, an unknown link's URL verdict reached no voter. The URL module's comment says it "reaches the classifier as a weighted signal", but the voters' features come only from the language model's extraction. The setting therefore only delayed the flag until the link's second appearance, when the blacklist had learned it.

### D2_1i-25 — A link whose website cannot be identified flags

**Problem.** When the URL module finds a link but cannot resolve its owner domain, it returns `NO_URL`, exactly as for a message without a link. Examples: an IP address (`http://192.168.0.1/login`), `localhost`, an unknown ending. A benign-looking text with such a link was allowed.

**Decision.** The table's URL class `UNRESOLVED` is `NO_URL` with `url_trace.extracted_url` set. It flags (`R2D_URL_UNRESOLVED`), with reason code `URL_UNRESOLVED` (last in precedence) and the user message "We cannot verify this link. Do not tap it."

**Not covered:** links on endings the URL module does not recognise at all (`.co`, `.to`, `.am`, `.fan`; `Notes.md`) are never extracted, so they never reach this class. That fix belongs in `BARE_DOMAIN_TLDS`, in the byte-identical module, and needs its own decision.

**Why:** the product owner (2026-12-05) accepted closing the gap. This is the one row that changes which messages are flagged. Its false-alarm cost has not been measured yet (open item).

### D2_1i-26 — Learned blacklist hits are told apart from curated ones

**Problem.** The URL module adds every first-seen domain to the blacklist working copy (`origin: live_traffic`), and its next appearance returns `BLACKLISTED`, exactly like a curated scam domain. In the 2026-12-03 false-alarm test, all 10 `BLACKLISTED` hits were learned in the same run. `blacklist_v1.1_r1.json` itself ships 617 learned entries.

**Decision.** The URL class is split on `url_trace.origin_at_hit`:
- **`live_traffic` → `BLACKLISTED_LEARNED`.**
  - Rule `R2B`; reason code `URL_BLACKLISTED_LEARNED`, ranked below every gate arm.
  - User message "We cannot verify this link…".
- **Anything else → `BLACKLISTED`.**
  - Rule `R2A`; `URL_BLACKLISTED`, first in precedence.
  - User message "This link has been reported as a scam…" (new, provisional wording).

Both still flag.

**Why:** the product owner (2026-12-05) accepted. The strong warning is kept for confirmed scams. A message is never flagged or allowed differently because of this decision; only its wording and the evidence change. `primary_reason` and `override_fired` can change when a sender arm also fired, because the learned code now ranks lower.

### D2_1i-27 — The table has a row for "no text verdict"

**Problem.** When the extraction fails (or in null-extraction mode), the voters have no input. Before D2_1i-23, a bad link was still caught by the gate during an outage. With OVR#1 moved into the table, the table must catch it itself.

**Decision.**
- **The text verdict is `unavailable` whenever `extraction.error` is set.**
- **A flagging link still flags** (`R2A` to `R2D`).
- **A cleared link, or none, is `R5_TEXT_UNAVAILABLE` (outcome *defer*).** The record keeps the vote exactly as before, says nothing to the user, and the service's `extraction_failure_policy` decides the answer (D2_1i-06).

**Why:** the product owner (2026-12-05) accepted. Behaviour during an outage is unchanged.


---

## 4. Open items

| Item | Status |
|---|---|
| A calibrated v3 bundle | Needed for any production run. Until the v3 notebook has been run, only the v2 bundle exists, and runs need both requirements switched off (D2_1i-05). |
| Placeholders inherited | Risk-band cuts, calibrated risk-band cuts, size limits and the thread-pool size remain placeholders (D-18, D1_1-05, D2-03, D2-06). |
| `CONCURRENCY = 4` | A default, not measured against the vendor's rate limits for this account. |
| Blacklist order effects (D2_1i-10) | Recorded, not removed. Set `CONCURRENCY = 1` for a fully deterministic order. |
| Which score users see | Still the product owner's decision (D1_1-06). This pipeline reports both. |
| User-facing link wording (D2_1i-23, D2_1i-26) | Provisional (`design2_1/placeholders.py`). Needs product sign-off, the "reported as a scam" sentence above all. |
| False alarms from unresolvable links (D2_1i-25) | None on the 49-message false-alarm set, deterministic rules only (combination rules spec §8). Still to measure with live extraction. |
| Unrecognised link endings (`.co`, `.to`, `.am`, `.fan`) | Never extracted, so the combination table never sees them. The fix is in `url_verdict_v2_1.py`, which is kept byte-identical; needs its own decision. |
| Same package name as the benchmark | This folder and `design2_1_depArchitecture/` both contain a package called `design2_1`. Each folder puts only itself on `sys.path`, so they do not collide. A process that imports both would get whichever comes first on the path. Rename one if they ever need to share a process. |
