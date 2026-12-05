# design2_1_inference — Design 2_1: Inference Pipeline

Design 2_1 serves a **calibrated** model bundle, trained by `mode1_2_production_notebook_hybridA_v3.ipynb`, through **Design 2's HTTP service**. It classifies one message (typed, or read from a file) or a whole labelled dataset (`.csv`, `.json` or `.txt`) with **live Claude extraction**. Every answer is evaluated against its label, and everything lands in one run folder: `metrics.json` (machine-readable) and `metrics.md` (readable). The output covers accuracy, precision, recall, F1 and the rest, calibration quality, coverage, latency, throughput, load time and memory.

| | |
|---|---|
| Decisions | [`docs/design2_1_inference_architectural_decisions.md`](docs/design2_1_inference_architectural_decisions.md), cited as **D2_1i-nn** |
| Diagrams | [`docs/design2_1_inference_architecture_diagram.md`](docs/design2_1_inference_architecture_diagram.md) |
| Process flow | [`docs/design2_1_inference_process_flow.md`](docs/design2_1_inference_process_flow.md) |
| Notebook | [`design2_1_inference.ipynb`](design2_1_inference.ipynb): the same pipeline in one place, with analysis cells |
| Reports | False-alarm test on genuine business texts: [leadership](docs/reports/2026-12-03_false_alarm_test_leadership.md) · [developers](docs/reports/2026-12-03_false_alarm_test_developers.md) |
| Notes | [`Notes.md`](Notes.md): working notes behind the reports (reason codes, benign and fraud message analyses, how to reduce false positives) |

> **Status (2026-12-04).** This folder is a stand-alone repository, `BR_SMS_Design2_Inference/`, with the reference data, modules and **two calibrated bundles** in its root: `hybrid_claude-opus-4-6_02DEC2026` and `hybrid_claude-opus-4-6_03DEC2026`, both with calibrators fitted with `claude-opus-4-6`. Every path defaults to this folder. **Choose a bundle for every run** (`--bundle-run-stamp` / `--bundle`, or `BUNDLE_RUN_STAMP` / `BUNDLE_PATH` in the notebook): with two in the folder, the bundle search stops (see *Bundle* under Quick start).
>
> - **First inference runs (2026-12-03 and 2026-12-04)** on `SMS_legit_masked_senders_as_is.csv`, 49 genuine (all `HAM`) masked business texts. The 02DEC2026 bundle flagged **41 of 49 as fraud**, and the 03DEC2026 bundle **40 of 49**. Neither is ready for real users. The cause is on the training side (training data, extraction prompt, voter thresholds), not in this pipeline. See the [reports](docs/reports/).
> - **Tests:** 186 pass, 49 skipped, none fail. One skip is the live test, which runs only with `DESIGN2_1_LIVE=1` (it spends API credit). The others need files that are not in this repository: `hybrid_sms_dataset.csv` (corpus rows used as test inputs, including both slow end-to-end tests), the v3 training notebook (the parity tests) and the sibling design folders (the copy and contract comparisons). With all of them present, the suite was 227 tests before the relocation.
> - **Checked end to end:** `python -m inference.batch` on 3 made-up messages with null extraction (no Claude call) found the 02DEC2026 bundle by search (then the only one), started the service from this folder and reported its `calibration_version` (`c3d40da3bd10b9fd`).
> - **Live smoke test passed (2026-12-03)** on the calibrated bundle with live Claude extraction (`claude-opus-4-6`): 5 built-in messages, 5 of 5 answered (HTTP 200), no extraction errors, the `example.net` message overridden and the other four voted with calibrated fields filled; service ready in 9.3 s, client latency mean 4.0 s / p95 4.8 s. Its output was deleted (a test, not an inference run).

**This folder is independent** (D2_1i-01). It imports nothing from any other design folder. It reads, but never writes, the shared reference data, `url_verdict_v2_1.py`, `Additional Production Modules/` and the bundle. By default all of them are in this folder; every location is a setting, so they can live elsewhere.

---

## Prerequisites

A run needs the following. By default everything is in this folder; the shared files are **read, never written**, and every path is a setting.

| Needed for a run | Default location (setting) | Notes |
|---|---|---|
| Reference data: `Whitelist_v1.4.json`, `blacklist_v1.1_r1.json` (or `blacklist_v1.1_r0.json`, used only if r1 is absent), `brand_canonical_map_v12.json`, `curated_legitimate_domains_v14.json`, `SenderID_Database_full.json` | this folder (`DATA_DIR`) | About 830 MB. Only r1 is in the repository; r0 is a local fallback and gitignored. Every `.json` file is stored with Git LFS (`.gitattributes`), so run `git lfs pull` after cloning. Each file name is also a setting (`whitelist_path`, …). |
| `url_verdict_v2_1.py` | this folder (`URL_VERDICT_DIR`) | |
| `senderid_verdict.py`, `brand_matching.py` | `Additional Production Modules/` (`MODULES_DIR`) | |
| A **calibrated** bundle: `output_5_direct_inference_bundle_<RUN_STAMP>.pkl` plus its `…_manifest_<RUN_STAMP>.json` | this folder: `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` and `…_03DEC2026.pkl`, each with its manifest. Choose one with `BUNDLE_RUN_STAMP` or `BUNDLE_PATH` | Produced by `mode1_2_production_notebook_hybridA_v3.ipynb`; calibrators fitted with `claude-opus-4-6`, so both requirements (`REQUIRE_CALIBRATORS`, `REQUIRE_EXTRACTOR_MATCH`) stay on. 03DEC2026 is a retune of 02DEC2026 (balanced decision tree, lower GO threshold, new calibrators); the developer report compares them. |
| `ANTHROPIC_API_KEY` | the environment, or this folder's `.env` (`ENV_FILE`; gitignored, see `.env.example`) | Not needed with `NULL_EXTRACTION = True` (tests only) |
| Your messages: `.csv`, `.json` or `.txt` | `DATASET_PATH` (batch) or `SINGLE_MESSAGE_FILE` (single) | Or type a single message in the notebook's Block H |
| Python environment `fraudDetect_SmsModule` | conda | Packages pinned in **`requirements_25OCT2026_SmsModule.txt`** in this folder (a conda export; recreate with `conda create -n fraudDetect_SmsModule --file requirements_25OCT2026_SmsModule.txt`, then pip-install the `pypi_0` entries) |

**Needed only by the tests** (not by a run):

| File or folder | Used by | If absent |
|---|---|---|
| `hybrid_sms_dataset.csv` in `DATA_DIR` | sample rows used as test inputs, including the two slow end-to-end tests (the live test uses built-in messages instead) | those tests are skipped |
| `mode1_2_production_notebook_hybridA_v3.ipynb` in `DATA_DIR` (or `DESIGN2_1_TRAINING_NOTEBOOK`) | the parity tests (`test_*_parity.py`, `test_calibration.py`) | skipped |
| `../design1_1_depArchitecture/` | `test_runtime_copy.py` | skipped |
| `../design2_1_depArchitecture/` | the 23-key contract comparison in `test_policy_and_calibrated_response.py` | skipped |

The tests use the 02DEC2026 bundle by name (`tests/conftest.py` `BUNDLE`), so they are unaffected by the second bundle. Tests that need a bundle **without** calibrators (the v2 shape) use a copy of it with the calibrators removed, written to a temporary folder; no v2 bundle is needed.

---

## Quick start

```bash
conda activate fraudDetect_SmsModule
cd BR_SMS_Design2_Inference          # the repository root

# Tests: no API spend. -m "not slow" skips the service starts and the full-corpus check (about 11 s)
python -m pytest tests -q
DESIGN2_1_LIVE=1 python -m pytest tests/test_live_smoke.py -q -s     # 5 built-in messages, at most 15 Claude calls

# Rebuild the notebook after editing any inference/*.py file
python tools/build_notebook.py

# Batch: classify and evaluate a dataset (prints the call estimate, then stops)
python -m inference.batch --dataset path/to/labelled.csv
python -m inference.batch --dataset path/to/labelled.csv --confirm-spend
python -m inference.batch --dataset path/to/messages.json --confirm-spend            # .json: object or array
python -m inference.batch --dataset path/to/messages.txt --txt-country US --confirm-spend   # .txt: one per line

# Resume an interrupted batch (only the unanswered rows are sent)
python -m inference.batch --resume outputs/<run_id> --confirm-spend

# Single message: typed, or from a .csv / .json / .txt file that holds exactly ONE message
python -m inference.single --message "WINNER!! Claim your prize at http://..." --sender "+15555550100" --country US --confirm-spend
python -m inference.single --message-file path/to/one_message.json --confirm-spend
```

The extractor key is read from `ANTHROPIC_API_KEY`, or copied from this folder's `.env` if it is not set. It is never printed or written anywhere.

**Bundle.** With no `--bundle`, the pipeline searches this folder (recursively) for `output_5_direct_inference_bundle*.pkl`. It keeps only calibrated bundles whose calibrators were fitted with `claude-opus-4-6`, and requires **exactly one** (D2_1i-04). This folder now holds **two** that qualify, `…_02DEC2026.pkl` and `…_03DEC2026.pkl`, so a search without a filter stops and lists both candidates. Choose one:

```bash
python -m inference.batch --dataset path/to/labelled.csv --bundle-run-stamp hybrid_claude-opus-4-6_03DEC2026 --confirm-spend
python -m inference.batch --dataset path/to/labelled.csv \
    --bundle output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl --confirm-spend
```

In the notebook, set `BUNDLE_RUN_STAMP = "hybrid_claude-opus-4-6_03DEC2026"` (or `BUNDLE_PATH`) in Block C. Started directly, without the pipeline, the runtime's and service's own default (`python -m service`) is still the 02DEC2026 bundle.

To run a bundle **without** calibrators (the v2 bundle), switch the requirements off explicitly; the calibrated fields are then null:

```bash
python -m inference.batch --dataset path/to/labelled.csv --bundle path/to/output_5_direct_inference_bundle.pkl \
    --no-require-calibrators --no-require-extractor-match --confirm-spend
```

---

## Settings

All settings live in `inference/settings.py` (`PipelineSettings`), each with a comment explaining it. **Every setting with a fixed list of values lists every accepted value, with its meaning, in `inference/options.py`** (D2_1i-21). Validation reads those lists, a refused value is reported with all of them, and `tests/test_options.py` fails if the notebook's Section 2 stops naming any of them. The command-line flags and the notebook's Section 2 set the same fields. The notebook spells them in upper case (`CONCURRENCY`); the class fields are lower case (`concurrency`).

| Group | Setting | Default | Accepted values / meaning |
|---|---|---|---|
| Paths (D2_1i-01) | `DATA_DIR` | this folder (the repository root) | Where the reference data lives; relative reference paths resolve against it |
| | `URL_VERDICT_DIR` | `DATA_DIR` | Folder holding `url_verdict_v2_1.py` |
| | `MODULES_DIR` | `DATA_DIR/Additional Production Modules` | Folder holding `senderid_verdict.py`, `brand_matching.py` |
| | `OUTPUT_ROOT` | `outputs/` | Where run folders are written |
| | `ENV_FILE` | this folder's `.env` | Where to look for the extractor key if it is not in the environment |
| Bundle (D2_1i-04/05) | `BUNDLE_PATH` | none | An explicit bundle; skips the search |
| | `BUNDLE_SEARCH_ROOT` | `DATA_DIR` | Where to search, recursively |
| | `BUNDLE_GLOB` | `output_5_direct_inference_bundle*.pkl` | What to search for |
| | `BUNDLE_DATASET_PREFIX`, `BUNDLE_RUN_STAMP` | none | Narrow the search |
| | `REQUIRE_CALIBRATORS` | `True` | `True`: refuse a bundle without calibrators. `False`: accept it; calibrated fields null |
| | `REQUIRE_EXTRACTOR_MATCH` | `True` | `True`: refuse calibrators fitted with another extractor model. `False`: accept them (smoke tests) |
| Extractor | `LLM_METHOD` | `CLAUDE` | **`CLAUDE` only** in this pipeline. The runtime/service also know `API` (OpenRouter) and `LOCAL` (Ollama) (D2_1i-21) |
| | `CLAUDE_MODEL` | `claude-opus-4-6` | Any Claude model id; must be the bundle's extractor when `REQUIRE_EXTRACTOR_MATCH` |
| | `NULL_EXTRACTION` | `False` | `False`: every message goes to Claude. `True`: tests only, no Claude call; every message gets the failure result |
| Dataset (D2_1i-12, D2_1i-22) | `DATASET_PATH` | none (required for batch) | `.csv`, `.json` (object or array) or `.txt` (one message per line) |
| | `SENDER_COLUMN`, `MESSAGE_COLUMN`, `COUNTRY_COLUMN` | `sender`, `message`, `receiverISOCountryCode` | CSV columns / JSON keys |
| | `ID_COLUMN` | `dataset_row_id` | Becomes `event_id`; row/object number if absent; line number for `.txt` |
| | `TXT_SENDER`, `TXT_COUNTRY` | none | `.txt` only: sender / country for every line |
| Labels (D2_1i-13) | `LABEL_COLUMN` | `label` | Ground truth; optional (`.txt` has none) |
| | `FRAUD_LABELS`, `BENIGN_LABELS` | `SPAM, fraud, 1` / `HAM, benign, 0` | Case-insensitive mapping; fraud is the positive class |
| Batch (D2_1i-09) | `CONCURRENCY` | `4` | Concurrent connections to the service |
| | `MAX_MESSAGES` | none | Cap on messages (batch only) |
| | `CONFIRM_SPEND` | `False` | `False`: print the Claude-call estimate and stop. `True`: send |
| | `REQUEST_TIMEOUT_S` | `900` | Client per-request timeout |
| Service | `EXTRACTION_FAILURE_POLICY` | `fail_closed_vote` | `fail_closed_vote`, `fail_closed`, `degraded`, `design1_parity` (D2_1i-06; each explained in `options.py`) |
| Single (notebook Block H) | `SINGLE_SOURCE` | `text` | `text`: `SINGLE_MESSAGE`. `file`: `SINGLE_MESSAGE_FILE`, exactly one message (D2_1i-22) |
| | `SINGLE_SENDER`, `SINGLE_COUNTRY`, `SINGLE_LABEL` | example values | For typed text and `.txt`; a `.csv` / `.json` file carries its own |

---

## Outputs (`outputs/<run_id>/`)

| File | Contents |
|---|---|
| `run_config.json` | Every setting (no secrets), the bundle choice, the dataset's SHA-256 |
| `results.jsonl` | One client result per answer, appended live; the resume source |
| `predictions.csv` | One row per dataset row: label, verdict, scores, reasons, outcome |
| `metrics.json` / `metrics.md` | Coverage; confusion matrix and accuracy, precision, recall, specificity, F1, balanced accuracy, MCC, overall, by decision path, by coverage, vote-only and per voter; ROC-AUC and PR-AUC; Brier score, log loss, ECE and reliability bins; agreement; reasons; error lists; latency, throughput, per-stage timings, retries, startup, load, memory; blacklist build-up; provenance |
| `single_<timestamp>/` | A single message: `response.json`, `record.json`, `source.json` (typed, or the file's path, type and SHA-256) |
| `service/start_<n>/` | The service's logs (with full 45-key records), blacklist dump, stdout/stderr, `/readyz` reply |

Run folders contain message-derived content and are **gitignored**.

---

## Folder layout

```
BR_SMS_Design2_Inference/     the repository root (DATA_DIR, URL_VERDICT_DIR by default)
├── README.md                 this file
├── design2_1_inference.ipynb the pipeline in one notebook
├── Notes.md                  working notes behind the reports
├── docs/                     decisions, diagram, process flow, the combination rules spec
│   └── reports/              false-alarm test reports (leadership, developers)
├── design2_1/                runtime: Design 1_1 (calibration) + Design 2's blacklist lock
│                             + combination.py, the text × URL rule table (D2_1i-23)
├── service/                  Design 2's FastAPI service + fail_closed_vote + the 25-key calibrated response
├── inference/                the pipeline: options (every fixed list of values), settings, labels,
│                             bundle search, dataset (.csv/.json/.txt), service process, client,
│                             evaluation, report, single and batch CLIs
├── tools/build_notebook.py   regenerates the notebook's code cells from inference/
├── tests/                    pytest suite
├── outputs/                  run folders (gitignored)
│
│   shared, read-only (D2_1i-01)
├── Whitelist_v1.4.json, blacklist_v1.1_r1.json, brand_canonical_map_v12.json,
│   curated_legitimate_domains_v14.json, SenderID_Database_full.json     reference data (Git LFS)
├── url_verdict_v2_1.py
├── Additional Production Modules/   senderid_verdict.py, brand_matching.py   (MODULES_DIR)
├── output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl
├── output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_02DEC2026.json
├── output_5_direct_inference_bundle_hybrid_claude-opus-4-6_03DEC2026.pkl
├── output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_03DEC2026.json
├── SMS_legit_masked_senders_as_is.csv   49 genuine masked business texts (the reports' test set)
└── requirements_25OCT2026_SmsModule.txt   the conda environment
```

---

## Tests

| File | What it proves | Data |
|---|---|---|
| `test_scoring_parity.py`, `test_matrix_parity.py`, `test_extraction_parity.py`, `test_senderid_lift_parity.py`, `test_calibration.py` | The runtime computes what the v3 training notebook computes (feature rows, GO/OW/DT, extraction, SenderID, calibration maths). Skipped if the notebook is absent. | notebook source, the calibrated bundle, synthetic calibrators |
| `test_combination_rules.py` | The combination table covers every (text verdict, URL class) pair and is the documented one; the spec's table and version match the code; the URL class is read correctly from `url_verdict_v2_1.py`'s own result; against the retired gate only the intended rows changed; every rule end to end through the real classifier (D2_1i-23 to D2_1i-27) | real reference data, a stand-in extractor, null extraction |
| `test_gate_and_record.py`, `test_url_working_copy.py`, `test_lock.py` | Override gate (OVR#2–4), reason codes, the 45-key record, the blacklist working copy and lock | real reference data, null extraction |
| `test_contract.py`, `test_service.py` | Design 2's contract and HTTP boundary, under Design 2's policies | FastAPI test client |
| `test_policy_and_calibrated_response.py` | `fail_closed_vote` (503 without an override, vote-free 200 with one, record logged for a 503); the 25-key response, its first 23 compared with the design 2_1 benchmark's source; calibrated values through the app | synthetic calibrators |
| `test_extractor_match.py` | The real bundle passes both load checks; calibrators fitted with another extractor, or with none recorded, are refused at load | the calibrated bundle, synthetic variants of it |
| `test_runtime_copy.py` | `design2_1/` differs from `design1_1/` only where D2_1i-03 allows. Skipped if `design1_1/` is absent. | source files |
| `test_labels_bundle_dataset.py` | Label mapping, the exactly-one bundle search with every rejection reason, dataset checks, settings | synthetic files |
| `test_client_evaluate_report.py` | Concurrent client and resume selection; every metric against hand-computed values; the report's sections | a stand-in HTTP server, synthetic results |
| `test_pipeline_end_to_end.py` (slow) | The whole pipeline with a real service: bundle search, `fail_closed_vote`, resume (a second service start), `design1_parity` with calibration metrics; one message from a `.json` file | synthetic calibrated bundle, 12 corpus rows, null extraction |
| `test_options.py` | Every fixed list of values in `options.py` equals the runtime's / service's; Section 2 names every accepted value and explains both values of every boolean; unlisted values are refused with the full list; CLI choices come from `options.py` (D2_1i-21); `gate_scope` stays retired everywhere (D2_1i-24) | source, notebook JSON |
| `test_file_inputs.py` | `.csv` (BOM), `.json` (object, array, refusals), `.txt` (blank lines, line ids); single-message file: one accepted, several refused with the count and batch advice before any service start; label precedence (D2_1i-22) | synthetic files |
| `test_notebook.py` | Every mirrored cell equals its module; the notebook is current; it runs end to end (slow) | as above |
| `test_blacklist_default.py` | The default blacklist is r1 when `DATA_DIR` holds it, else r0; an explicit path wins; the classifier here loads r1 | temporary folders, reference data |
| `test_live_messages.py` | The live test's built-in messages load as a labelled dataset (both classes, 15-call ceiling), and the URL gate routes them as the live test expects. Runs without Claude, on every `pytest` | `LIVE_MESSAGES`, null extraction |
| `test_live_smoke.py` (live) | The whole pipeline with live Claude extraction: every answer is a 200 with the 25 keys, no extraction errors, the extractor is `claude-opus-4-6`, a link rule and the vote are both exercised, and every answer that reports the vote carries calibrated fields. No verdict is asserted | 5 built-in made-up messages (`tests/helpers.py` `LIVE_MESSAGES`), the calibrated bundle (both requirements on) |

The corpus rows in the tests are **test inputs only**. An inference dataset never contains training data (D2_1i-14). The live test sends no corpus rows: its messages are made up.

**What the live test is for.** It checks that the live extraction path works (key, model id, parsing of Claude's replies, the response, calibrated fields). Run it after changing the extraction code, the model, the bundle or the environment. It does **not** measure accuracy and does not check a new dataset. Before a full run on a new dataset, send its first rows instead: `python -m inference.batch --dataset new.csv --max-messages 5 --confirm-spend` (at most 15 calls); that also checks the file's columns and labels. See *Pre-flight checks* in `docs/design2_1_inference_process_flow.md`.

---

## Change log

### 2026-12-05 — Combination rules (text verdict × URL verdict); `gate_scope` retired

Branch `feature/dms-sms-module-verdict-rule-table`. Notion: *Combination rules (merge text verdict and URL verdict)*, DEVTG-1598. Full rule set: [`docs/design2_1_inference_combination_rules.md`](docs/design2_1_inference_combination_rules.md).

- **The verdict now comes from one explicit table** (`design2_1/combination.py`, D2_1i-23).
  - The table maps the text verdict (the vote before any override, or `unavailable`) × the URL class to flag, the vote, or defer.
  - URL Hard Override #1 moved out of the gate into the table; the gate keeps OVR#2 to OVR#4 and is checked first.
  - `url_verdict_v2_1.py` is unchanged; the table reads what it already returns.
  - *Why:* the Notion task found the three rules existed only as side effects of the gate and a config string.
- **`gate_scope` removed** from the runtime, service, pipeline, notebook, record and `/readyz` (D2_1i-24).
  - Passing it is refused with the reason, and a run started under it cannot be resumed.
  - `/readyz` and `metrics.json` report `combination_rules_version` instead.
  - *Why:* the table fixes what an unknown link does (flag, as `non_whitelisted` did), so there was nothing left to choose.
- **A link whose website can't be identified now flags** (`UNRESOLVED`, rule `R2D`, code `URL_UNRESOLVED`, D2_1i-25). Examples: an IP address, `localhost`, an unknown ending. *Why:* it was treated as "no link", so `http://192.168.0.1/login` in a benign-looking text was allowed. **This is the only change to which messages are flagged.**
- **Learned blacklist hits are told apart from curated ones** (`BLACKLISTED_LEARNED`, rule `R2B`, code `URL_BLACKLISTED_LEARNED`, ranked below the gate arms, D2_1i-26). *Why:* every blacklisted hit in the 2026-12-03 false-alarm test was a domain the blacklist had learned in the same run, yet it would have been worded as a confirmed scam.
- **The table has a "no text verdict" row** (`R5_TEXT_UNAVAILABLE`, D2_1i-27). *Why:* bad links are still caught during an extraction outage; everything else follows `extraction_failure_policy` as before.
- **New fields.**
  - Record (45 keys): `fired_rule`, `rule_evidence`, `user_message`.
  - Response (25 keys): `fired_rule`, `user_message`, appended after the benchmark's 23.
  - Log line: `fired_rule`, `url_class`. Metric: `sms_combination_rule_fires`.
  - `metrics.json` / `metrics.md` / `predictions.csv`: the rule behind every answer, false positive and false negative.
  - The user-facing wording is **provisional** (`design2_1/placeholders.py`).
- **Tests:** new `tests/test_combination_rules.py`; the existing tests updated; the notebook rebuilt. 315 pass and 43 skip; the skips depend on the environment, as before. The slow tests skip here because `hybrid_sms_dataset.csv` is not in the repository. The live smoke test was not run.
- **Checked before and after on the 49-message false-alarm set** (real service, null extraction, concurrency 1). All 49 keep the same verdict, decision path and scores. The only differences are the reason codes of the 10 learned blacklist hits (D2_1i-26). Details: spec §8.

### 2026-12-04 — False-alarm test, reports and a second bundle

- **First inference runs on a new dataset:** `SMS_legit_masked_senders_as_is.csv`, 49 genuine masked business texts, all labelled `HAM`, run with live Claude extraction. *Why:* to measure false alarms on the kind of messages the target users actually receive.
  - 02DEC2026 bundle: 41 of 49 flagged as fraud (false-positive rate 0.84). 03DEC2026 bundle: 40 of 49 (0.82). Both runs had 49 of 49 answered and no extraction errors.
  - Main cause: one rule that Claude switches on (most often "suspicious link", which it sets for almost any business link) is enough to make the vote say fraud. The URL override and the in-run blacklist learning add the rest. The set has no scams, so recall was not measured.
- **Added `docs/reports/`:** a [leadership report](docs/reports/2026-12-03_false_alarm_test_leadership.md) and a [developer report](docs/reports/2026-12-03_false_alarm_test_developers.md), each naming the bundle files, hashes and run folders behind every result. **Added `Notes.md`** with the working analyses behind them.
- **Added the 03DEC2026 bundle and manifest.** *Why:* the reports compare it with 02DEC2026. With two qualifying bundles in the folder, the bundle search requires `BUNDLE_RUN_STAMP` or `BUNDLE_PATH` (Quick start, *Bundle*). The tests, the runtime and the service still default to 02DEC2026.
- **Added `SMS_legit_masked_senders_as_is.csv`,** so the test can be repeated. `SMS_legit_masked_DRAFT.xlsx` stays out of the repository.

### 2026-12-03 — Live smoke test uses built-in messages

- **`tests/test_live_smoke.py` sends 5 built-in made-up messages** (`tests/helpers.py` `LIVE_MESSAGES`, written to a temporary CSV by `write_live_dataset()`), instead of 5 rows of `hybrid_sms_dataset.csv`. *Why:* the corpus is not in this repository, so the test could not run; and corpus rows are training data, which an inference run never sends (D2_1i-14).
  - The messages: two fraud-like texts and one personal text without URLs, one message with a whitelisted `example.com` link, and one with an `example.net` link (reserved for documentation, not whitelisted), which the URL gate overrides on its own. Phone numbers are in the fictional 555-01xx range.
  - New assertions: the `example.net` message takes the override, at least one message reaches the vote, and every answer that reports the vote carries `calibration_version`, `calibrated_score` in [0, 1] and `calibrated_risk_band`. No verdict is asserted: the test checks the plumbing, not accuracy.
- **New `tests/test_live_messages.py`** checks, without Claude and on every `pytest`, that the built-in messages load as a labelled dataset and that the URL gate routes them as the live test expects.
- **Docs:** D2_1i-18's test table and D2_1i-05's note (decisions), a *Pre-flight checks* section (process flow), the diagram's note, and this README. **Notebook:** Section 2, Block F's `MAX_MESSAGES` comment now gives the pre-flight for a new dataset (`MAX_MESSAGES = 5` first) and what the live test is for; comments only, notebook rebuilt.
- **Tested:** 186 pass, 49 skipped (the live test, plus missing corpus CSV, training notebook and sibling designs). The live test's pipeline and assertions were run with null extraction and the `design1_parity` policy, which answers the vote without Claude: all pass apart from the extraction-only ones. The live test itself has not been run with Claude.
- **Live run (same day):** `DESIGN2_1_LIVE=1 python -m pytest tests/test_live_smoke.py` passed in 21 s with 5 live Claude calls: 5 of 5 answered, no extraction errors, `live-5` overridden, the other four voted with calibrated scores. The pytest output folder was deleted afterwards. Not an evaluation: 5 made-up messages say nothing about accuracy (one benign message with a whitelisted link, `live-4`, was voted fraud).

### 2026-12-03 — Blacklist r1 by default

- **The runtime loads `blacklist_v1.1_r1.json` by default, and `blacklist_v1.1_r0.json` only when r1 is not in `DATA_DIR`** (`design2_1/config.py` `default_blacklist_path()`; D2_1i-01, amended). An explicit `blacklist_path` is used as given. The service and the pipeline use the runtime's default when no path is set, so they follow. *Why:* r1 is the blacklist the calibrated bundle was trained with (its manifest records `blacklist_v1.1_r1`). As before, the file is only read; the run builds up its working copy in memory and dumps it to the run folder.
- **Only r1 is in the repository.** r0 stays on disk as the fallback and is gitignored, so the LFS data is about 830 MB.
- **Tested:** new `tests/test_blacklist_default.py` (r1 chosen when present, r0 when absent, an explicit path wins, the classifier here loads r1). 184 pass, 49 skipped. A null-extraction batch run confirmed the service loaded r1. Notebook rebuilt.

### 2026-12-03 — Relocated to a stand-alone repository; tests use the calibrated bundle

- **Paths point at this folder.** It is now the repository `BR_SMS_Design2_Inference/`, with the reference data, `url_verdict_v2_1.py`, `Additional Production Modules/` and the calibrated bundle in its root, instead of in a parent `Deployment_Architecture/`. Defaults changed, nothing else (D2_1i-01, amended):
  - `DATA_DIR` = this folder (`design2_1/_paths.py`, `inference/settings.py`); `URL_VERDICT_DIR` and `MODULES_DIR` follow it.
  - `ENV_FILE` = this folder's `.env`.
  - `BUNDLE_SEARCH_ROOT` = `DATA_DIR`, searched recursively (D2_1i-04, amended).
  - The runtime's (`design2_1/config.py`) and service's (`service/settings.py`, `python -m service`) default bundle is `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl`; the runtime's `output_dir` is `outputs`.
  - The notebook's Section 2 (`DATA_DIR = Path(".")`, `ENV_FILE = Path(".env")`) and its *Prerequisites*; usage lines in the CLI docstrings. Notebook rebuilt (58 cells, 23 mirrored).

  *Why:* with the old defaults nothing ran here, and the tests failed at import.
- **Tests use the calibrated bundle** (`tests/conftest.py` `BUNDLE`), instead of a v2 bundle that is not in this repository.
  - Tests of the no-calibrators path use the new `uncalibrated_bundle` fixture: the same bundle with its calibrators removed, written to a temporary folder. `helpers.write_bundle` now always removes the source's calibrators before adding synthetic ones (or none).
  - `test_bundle_facts` checks this bundle's values (DT depth 4, GO threshold 0.40149, OW threshold 0.08898).
  - New: the real bundle passes both load checks and is refused for another extractor (`test_extractor_match.py`); its own calibrators are applied as written (`test_scoring_parity.py`); the classifier's manifest reports them (`test_calibration.py`).
  - The live smoke test now runs the calibrated bundle with both requirements on.
- **`.gitignore`:** `outputs/` (run folders hold message content), `.pytest_cache/`, `.ipynb_checkpoints/` and `*.log` are ignored; `.env.example` is no longer hidden by `.env.*`.
- **Tested:** 180 pass, 49 skipped (missing `hybrid_sms_dataset.csv`, training notebook and sibling designs), none fail. `python -m inference.batch` with null extraction ran end to end on the defaults.

### 2026-12-03 — Prerequisites documented

- **Added a *Prerequisites* section** to this README and to the notebook's introduction (via `tools/build_notebook.py`). It covers every file or folder a run needs outside this folder: reference data, `url_verdict_v2_1.py`, the modules, the calibrated bundle (missing until v3 is run), the key, the input, and the environment, referenced by its package list `requirements_25OCT2026_SmsModule.txt`. (The untracked `requirements_26OCT2026_SmsModule.txt` lists the same packages and versions in pip format, but it is not installable as is.) The README also lists what only the tests need, and what happens when each is absent. *Why:* these were mentioned piecemeal across the documents, with no single checklist.

### 2026-12-03 — Ids renamed, 23-key response, every option documented, file inputs

- **A. Decision ids renamed `D2_1-nn` → `D2_1i-nn`** (`i` for *inference*), across this folder's docs, code comments, error messages, tests and notebook (284 occurrences). *Why:* the design 2_1 benchmark (`../Design 2_1 Architecture_02DEC2026/`) uses `D2_1-nn` for different decisions, so an id like "D2_1-06" was ambiguous. A `D2_1-nn` id now always means the benchmark. The numbers are unchanged, so `D2_1-06` (old) is `D2_1i-06`.
- **B. The response has 23 keys, in the design 2_1 benchmark's order** (`service/contract.py`, D2_1i-07):
  - It adds `calibrated_vote_agree` and `calibrated_risk_band`.
  - `calibration_label` is now withheld with the vote (it labels `calibrated_score`, which is withheld).
  - A service-decided NOT_CHECKED response carries `calibration_version` only, matching the runtime's not-checked record.
  - The log line gained the two new fields.

  *Why:* one design 2_1 contract for any client. A test compares this folder's `RESPONSE_KEYS` and `VOTE_FIELDS` with the benchmark's source. The metrics are unchanged, because they come from the full record.
- **Every setting with a fixed list of values lists every value** (new `inference/options.py`, D2_1i-21). It covers `GATE_SCOPE`, `LLM_METHOD`, `EXTRACTION_FAILURE_POLICY`, the dataset file type and `SINGLE_SOURCE`, each value with its meaning.
  - Validation and the CLI `choices` read these lists. The service CLI reads the runtime's lists instead of retyped ones.
  - The notebook's Section 2 names every value and explains both values of every `True`/`False` setting.
  - `tests/test_options.py` enforces all of this.

  *Why:* the `GATE_SCOPE` comment showed one value and hid the other; this stops that recurring anywhere.
- **`LLM_METHOD` restricted to `"CLAUDE"` in this pipeline** (D2_1i-21). *Why:* the key handling, spend estimate and extractor check are Claude-only, so `API` and `LOCAL` would have half-worked. The stand-alone service still accepts all three.
- **Batch datasets may be `.csv`, `.json` or `.txt`** (`inference/dataset.py`, D2_1i-12, D2_1i-22).
  - New settings `TXT_SENDER` / `TXT_COUNTRY` (`--txt-sender` / `--txt-country`).
  - A UTF-8 byte-order mark is now ignored in a CSV; before, it would have corrupted the first column's name.
- **A single message can be read from a file** (`SINGLE_SOURCE = "file"` / `--message-file`, D2_1i-22). The file must hold exactly one message. With more, `TooManyMessages` gives the count and how to run the file as a batch, before anything is loaded, sent or spent. `source.json` records where the message came from.
- **Also:** `inference.batch` gained `--gate-scope`.
- **Tested:** 227 tests pass, including one message from a `.json` file through a real service and the notebook executed end to end. The live smoke run (5 messages) passes, with the 23-key shape asserted. Notebook: 58 cells, 23 mirrored.

### 2026-12-03 — Notebook configuration comments clarified

- Section 2, Block D: `GATE_SCOPE` now lists both accepted values (`non_whitelisted`, `blacklisted_only`) and why `non_whitelisted` is kept. `NULL_EXTRACTION` now says what it switches off, what each message then receives, and why its metrics mean nothing.
- Section 2, Block H: explains what the single-message settings are for and what each one is.
- Comments only; no behaviour changed. The notebook was regenerated with `tools/build_notebook.py`; 191 tests pass.

### 2026-12-03 — Built and tested

- **Built** the runtime (`design2_1/`, a copy of Design 1_1's runtime plus Design 2's lock, the path settings and the extractor check), the service (Design 2's, plus `fail_closed_vote`, the 21-key response, a full record logged for every answered or refused request, and versions at `/readyz`), the pipeline (`inference/`), the notebook (`tools/build_notebook.py` → `design2_1_inference.ipynb`, 57 cells, 22 mirrored from the modules) and the tests. *Why:* as specified in `docs/`.
- **Tested:** 191 tests pass, including the two end-to-end runs with a real service subprocess and the notebook executed end to end. *How:* the parity tests use the v3 notebook's own code; the pipeline tests use a synthetic calibrated bundle (the real v2 models plus made-up calibrators), because no v3 bundle exists yet.
- **Live smoke run:** 5 real messages with live Claude extraction on the v2 bundle (requirements off). It answered 5 of 5, with no extraction errors and a mean client latency of 4.4 s; every metric and output was produced. Those 5 rows come from the training corpus, so the run checks the plumbing, not accuracy.
- **Departures from the documents, all now written into them:**
  - The notebook resumes a run with one call in Section 13, not stage by stage. A resume needs every stage function defined.
  - `headline()` moved into Stage 9, so the notebook can print it after evaluating.
  - `NULL_EXTRACTION` was added to the notebook's Block D, for tests only.
- **Found while building:** `../Design 2_1 Architecture_02DEC2026/` and `../design2_1_depArchitecture/` were created by another session on 2026-12-02. That is a calibrated Design 2 benchmark with its own `D2_1-nn` decisions, the same `design2_1` package name, and a 23-key response. This folder's ids and response differ. See *Open items*.

## Open items

| Item | Status |
|---|---|
| ~~Decision-id clash~~ | Resolved 2026-12-03: this folder's ids are now `D2_1i-nn`. |
| ~~Response contract~~ | Resolved 2026-12-03: 23 keys in the benchmark's order. |
| Same package name as the benchmark | Both folders have a `design2_1` package. They never share a process today; rename one if they ever must. |
| ~~A calibrated v3 bundle~~ | Resolved 2026-12-03: `hybrid_claude-opus-4-6_02DEC2026` is in this folder; the live smoke test passed on it. |
| ~~Blacklist version~~ | Resolved 2026-12-03: the runtime loads `blacklist_v1.1_r1.json`, the blacklist the bundle's manifest records, and falls back to `blacklist_v1.1_r0.json` only when r1 is not in `DATA_DIR`. |
| Test inputs | `hybrid_sms_dataset.csv` is not in this repository, so the two slow end-to-end tests skip. (The live test no longer needs it.) |
| `CONCURRENCY = 4` | A default, not measured against the account's rate limits. |
| False positives on genuine business texts | Open (2026-12-04): 41 of 49 (02DEC2026) and 40 of 49 (03DEC2026) genuine texts flagged. Needs a training cycle; see the [reports](docs/reports/) for the recommendations. |
| User-facing link wording | Open (2026-12-05): provisional in `design2_1/placeholders.py`; needs product sign-off, "reported as a scam" above all (D2_1i-26). |
| False alarms from unresolvable links | Partly checked (2026-12-05): none on the 49-message set with the deterministic rules alone. Still to measure with live extraction (D2_1i-25). |
| Unrecognised link endings (`.co`, `.to`, `.am`, `.fan`) | Open: never extracted, so the combination table never sees them. The fix is in `url_verdict_v2_1.py` (kept byte-identical); needs its own decision. |
| Which bundle is the default | Open: two calibrated bundles are in the folder, and the runtime, service and tests default to 02DEC2026. Decide which to keep as the default, or keep only one in the folder. |

### 2026-12-03 — Design documents written (before the code)

- **Created `docs/` with the architectural decisions, architecture diagram and process flow, and this README.** *Why:* the product owner asked for the design to be written down before any code.
- **Decisions taken with the product owner:**
  - Design 2's service is the deployment shape.
  - The folder is independent, with path settings.
  - The bundle search requires exactly one match.
  - Extraction fails closed on the vote only.
  - Claude is the extractor.
  - 4 concurrent connections, a spend confirmation, and resume after a crash.
  - The blacklist working copy accumulates across a batch.
  - The documented label mapping.
  - No holdout setting, because inference datasets never contain training data.
  - A single notebook mirroring the modules.
  - Tests on synthetic records and about 5 live messages.
