# Design 2_1 — Inference Pipeline: Process Flow

A walkthrough of what happens, in order, from the moment a run starts to the moment `metrics.md` is written. The decisions document says *why*; the diagram shows *where*; this document says *what happens, step by step, to the inputs*. Decision ids (`D2_1i-nn`) refer to the decisions document.

---

## Inputs and outputs at a glance

| Inputs | Outputs |
|---|---|
| A dataset file, `.csv` / `.json` / `.txt` (batch); or one message, typed or from such a file (single) | `results.jsonl`: one line per answer |
| Settings (defaults in `inference/settings.py`, or the notebook's configuration cell) | `predictions.csv`: one row per dataset row |
| A calibrated bundle from the v3 training notebook (found by search or given by path) | `metrics.json` and `metrics.md`: every metric |
| The shared reference data and modules in `DATA_DIR` (the repository root by default) | `service/start_n/`: the service's logs, full records, blacklist dump |
| `ANTHROPIC_API_KEY` (environment, or the repo-root `.env`) | `run_config.json`: what was run, with no secrets |

---

## Stage 1 — Settings are built and checked

**Input:** the defaults, plus anything set on the command line or in the notebook's configuration cell.
**Process:** `PipelineSettings` resolves every path against `DATA_DIR` and checks:
- that the dataset exists and its file type is `.csv`, `.json` or `.txt` (batch);
- that the label sets do not overlap;
- that `CONCURRENCY ≥ 1`;
- that every setting with a fixed list of values (`LLM_METHOD`, `EXTRACTION_FAILURE_POLICY`) holds a listed value. (`GATE_SCOPE` was retired by D2_1i-24 and is refused with the reason.) The lists live in `inference/options.py` (D2_1i-21), and a refused value is reported with every accepted value and its meaning.

It reads `ANTHROPIC_API_KEY` from the environment. If the variable is not set, it copies that one variable from `ENV_FILE` (the repo-root `.env`) into the environment. The value is never printed.
**Output:** one validated settings object, written later to `run_config.json` with secret values left out.
**Stops when:** a path is missing, a setting is invalid, or the key is in neither place (a null-extraction run is the exception: it needs no key).

## Stage 2 — The bundle is chosen

**Input:** `BUNDLE_PATH`, or the search settings (`BUNDLE_SEARCH_ROOT`, `BUNDLE_GLOB`, `BUNDLE_DATASET_PREFIX`, `BUNDLE_RUN_STAMP`).
**Process** (D2_1i-04):
1. If `BUNDLE_PATH` is set, use it.
2. Otherwise, list every `output_5_direct_inference_bundle*.pkl` under the search root.
3. For each candidate, derive its manifest's name and read the manifest (JSON; the pickle is not opened).
4. Reject a candidate if its manifest is missing, it is not calibrated, its calibrators were fitted with a different extractor model, or it fails the prefix or stamp filter.
5. Require exactly one survivor.

**Output:** the chosen path and its SHA-256, run stamp and manifest, plus every candidate with "accepted" or the reason it was rejected.
**Stops when:** zero or several candidates survive. The error prints the whole table so the user can set `BUNDLE_RUN_STAMP` or `BUNDLE_PATH`.

## Stage 3 — The dataset is read and checked (batch only)

**Input:** the file at `DATASET_PATH`: `.csv`, `.json` or `.txt`, chosen by suffix (D2_1i-22).
**Process** (D2_1i-12, D2_1i-13):
1. Read it as UTF-8, ignoring a leading byte-order mark, into rows of named fields:
   - `.csv`: the header names the fields;
   - `.json`: one object or an array of objects, whose keys name the fields;
   - `.txt`: each non-blank line is a message. Sender and country come from `TXT_SENDER` / `TXT_COUNTRY`, and there is no label.
2. Check that `sender`, `message` and `receiverISOCountryCode` (the configured names) are present (`.csv` / `.json`).
3. Take each row's id from `ID_COLUMN`, or use its 1-based row or object number, or its line number for `.txt`. Duplicate ids stop the run.
4. Turn empty cells into `null`.
5. If `LABEL_COLUMN` is present, map each label through `LabelMapping`:
   - `SPAM` / `fraud` / `1` → **fraud** (1);
   - `HAM` / `benign` / `0` → **benign** (0);
   - anything else → **unlabelled**, with the raw value kept for the report.
6. Apply `MAX_MESSAGES` if set (the first N rows).

**Output:** a list of payloads `{event_id, sender, message, receiverISOCountryCode}` and a label table `{event_id: (raw label, mapped label)}`.

## Stage 4 — The spend is estimated and confirmed

**Input:** the number of rows to send (all rows, or only those still unanswered on a resume).
**Process:** worst case = rows × 3 extraction attempts. Shadow scoring means **every** message calls the model, overridden ones included (D-16).
**Output:** a printed estimate.
**Stops when:** `CONFIRM_SPEND` is not set. The run then ends with exit code 2 before anything is sent. This mirrors every existing harness.

## Stage 5 — The run folder is created

**Process:** `run_id = <UTC yyyymmddThhmmssZ>_<dataset stem>`. Create `outputs/<run_id>/` and write `run_config.json`: settings, bundle choice, dataset path and SHA-256, row count, the label mapping, and the environment variable names (no values). On a resume, the existing folder is reused and the next `service/start_<n>/` folder number is taken.

## Stage 6 — The service is started

**Input:** the settings, the chosen bundle, the path settings.
**Process:**
1. Generate a random service key (32 bytes, URL-safe) for this start only.
2. Build `ServiceSettings`:
   - `CLAUDE`, `claude-opus-4-6`;
   - policy `fail_closed_vote`;
   - one worker, bound to `127.0.0.1` on a free port;
   - `full_trace_log` on, logs and the mutation dump in `service/start_<n>/`;
   - the requirements as configured.
3. Launch `python -m service --settings-json …` with the path settings, the service key and the extractor key in the subprocess environment only.
4. **Inside the service:** uvicorn binds; the startup hook starts a background thread and returns, so `/healthz` answers at once and `/readyz` answers 503 while loading. The thread:
   - loads the five reference files and runs the load-time guards;
   - loads the bundle;
   - validates the calibrators and checks the extractor;
   - builds the extractor;
   - writes the **ready event**: load timings per file and stage, memory, `model_version`, `calibration_version`.
5. The pipeline polls the log for the ready event, records startup-to-ready as seen from outside, then calls `GET /readyz` and saves the reply to `readyz.json`.

**Output:** a running service, its versions and its load figures.
**Stops when:** the service exits before ready (for example, a bundle without calibrators while `REQUIRE_CALIBRATORS` is on). The pipeline prints the tail of the service's error output and stops.

## Stage 7 — Messages are classified

**Input:** the payloads.
**Process (pipeline side):** `CONCURRENCY` threads, each with its own keep-alive session, take the next payload and `POST /classify` with the `x-api-key` header. Each thread times the whole HTTP call (`client_ns`). Every answer is appended at once, under a lock, to `results.jsonl` as `{event_id, status, response, error, client_ns, sent_at, answered_at, start_n}`. A progress line is printed every 25 answers.

**Process (service side, per message)**, as in Design 1_1 with Design 2's boundary:
1. Request checks: ready, key, body size, JSON shape, event id, message length.
2. The classifier runs in a worker thread:
   - URL verdict and blacklist update, together under the lock;
   - SenderID verdict;
   - **live Claude extraction** (up to 3 attempts, with backoff);
   - feature rows;
   - GO, OW and DT, the 2-of-3 majority, `combined_score`, the calibrated values;
   - the override gate (OVR#2 to OVR#4: entity/domain mismatch, contact denylist, SenderID);
   - **the combination table** (D2_1i-23 to D2_1i-27): the text verdict (the vote, or `unavailable` when the extraction failed) × the URL class gives the verdict, the rule that decided it (`fired_rule`), its evidence (`rule_evidence`) and the user-facing sentence (`user_message`). Full rule set: [`design2_1_inference_combination_rules.md`](design2_1_inference_combination_rules.md);
   - reason codes;
   - the explanation.

   The result is the 45-key record.
3. **Policy `fail_closed_vote`** (D2_1i-06):
   - extraction succeeded → the full response;
   - extraction failed and an override fired (the gate, or a flagging link row of the table) → the verdict with override reasons, vote fields null, coverage `degraded`;
   - extraction failed and no override fired → **503 `extraction_unavailable`**.
4. Translate to the 25-key response: the design 2_1 benchmark's 23 keys in its order (D2_1i-07), then `fired_rule` and `user_message` (D2_1i-23).
5. Write one log line: the content-free fields and the full record (D2_1i-08). Update the Prometheus counters.

**Output:** `results.jsonl` (client side) and the request lines with full records (service side).

## Stage 8 — The service is stopped

**Process:** scrape `/metrics` once and keep the text. Send SIGTERM. uvicorn stops accepting, lets in-flight requests finish, then the shutdown hook dumps the blacklist working copy's mutations (with memory at shutdown) and writes the shutdown event.
**Output:** `dumps/blacklist_mutations_<pid>.json`, the shutdown event, `prometheus.txt`.

## Stage 9 — Results are evaluated

**Input:** the label table, `results.jsonl` (the **latest** result per event id), the records from every `service/start_n/` log, the ready and shutdown events, the dump.
**Process** (`inference/evaluate.py`, D2_1i-14, D2_1i-15):
1. **Join** everything on `event_id`.
2. **Classify each row's outcome:**
   - excluded, with a reason: `unlabelled`, `no_verdict_extraction_unavailable`, `not_checked`, `transport_error` or `other_http_error`;
   - otherwise TP / FP / TN / FN, comparing the verdict (fraud = 1) with the mapped label.
3. **Classification metrics** from the confusion matrix:
   - accuracy, balanced accuracy, precision, recall, specificity, F1, FPR, FNR, MCC;
   - computed overall, by decision path, and by coverage;
   - the vote-only view and each voter, from the records.
4. **Ranking:** ROC-AUC and average precision. The score is `score` when the vote decided, otherwise `shadow_score`, so every vote-reported row has one. The calibrated combined score is ranked too when present.
5. **Calibration** (only when calibrators were used): Brier score, log loss, expected calibration error and 10 reliability bins for the calibrated combined score and each calibrated voter; the uncalibrated combined score's Brier score as the reference.
6. **Agreement, reasons, errors:** agreement rates, reason-code and override-arm counts, the primary reasons behind false positives and false negatives, and the lists of their event ids.
7. **Performance:**
   - client latency, server latency and transport overhead (mean, p50, p95, p99, max);
   - throughput over the wall time of the run (or each start);
   - per-stage latency from the records;
   - retries and backoff;
   - startup-to-ready, load decomposition, memory at ready and at shutdown;
   - the Prometheus scrape.
8. **Blacklist build-up:** mutation count and domains.

A metric that cannot be computed is `null`, with a `reason` beside it. Examples: one class only, no calibrators, an empty group.

## Stage 10 — Outputs are written

**Process** (`inference/report.py`):
- `metrics.json`: the whole metrics dict, with sorted keys and plain JSON types.
- `metrics.md`: the same, as readable tables, in this order:
  1. summary;
  2. coverage;
  3. confusion matrix and headline metrics;
  4. by decision path and by coverage;
  5. vote-only view and per-voter metrics;
  6. ranking and calibration (with the reliability table);
  7. agreement;
  8. errors (false positives, false negatives, 503s);
  9. performance;
  10. blacklist;
  11. provenance.
- `predictions.csv`: one row per dataset row, with the id, raw and mapped label, status, verdict, decision path, coverage, `score`, `shadow_score`, calibrated scores, reason codes, primary reason and outcome.

The command line prints the path of `metrics.md` and the headline line: accuracy, precision, recall, F1, coverage.

---

## Single-message flow

`python -m inference.single (--message "…" | --message-file FILE) [--sender …] [--country US] [--label …] [--url http://127.0.0.1:PORT --service-key-env VAR]`

In the notebook: Block H, `SINGLE_SOURCE = "text"` or `"file"`.

0. **Where the message comes from** (D2_1i-22). For typed text, the message, sender, country and label are as given. For a file, the batch loader (Stage 3) reads it, and it must hold **exactly one** message:
   - 0 messages → refused;
   - more than 1 → `TooManyMessages`, with the count and the batch settings or command that would run the file. This happens before the bundle search or any service start, so nothing is sent or spent.
   - `.csv` / `.json` supply their own sender, country, id and label; `--label` is used only if the file has none.
   - `.txt` supplies the text; `--sender` / `--country` / `--label` fill the rest.
1. Stage 1, then Stage 2 (skipped when `--url` points at an already running service).
2. Start the service (Stage 6), unless `--url` is given. A single run pays the full load, roughly 10–30 s with this data. For repeated single calls, start the service once with `python -m service …` and pass `--url`.
3. `POST /classify` with `event_id` = `--event-id`, else the file's id (`.csv` / `.json`), else `single-<UTC timestamp>`.
4. Print the response. Fetch the full record from the service log when the pipeline started the service itself, then stop it.
5. Write `outputs/single_<run_id>/response.json`, `record.json` and `source.json`: typed text, or the file's path, type, SHA-256 and where the label came from.

No metrics are computed for a single message without a label. With `--label`, the outcome (TP/FP/TN/FN) is printed beside the verdict.

---

## Resume flow

`python -m inference.batch --resume outputs/<run_id> --confirm-spend`

1. Re-read `run_config.json`. The original settings and the original bundle are reused, and the bundle's SHA-256 must be unchanged, or the run stops: a resumed run must not mix models.
2. Re-read `results.jsonl` and find the latest result per `event_id`.
3. Send only the rows whose latest status is not 200: 503s, transport errors and rows never sent.
4. Start the service as `service/start_<n+1>/`. Append to the same `results.jsonl`.
5. Evaluate everything again from the full set of results and records (Stages 9–10), overwriting `metrics.json`, `metrics.md` and `predictions.csv`.

---

## Pre-flight checks before a full run

Added 2026-12-03. None of these is a stage of the pipeline; they are the checks worth running before spending on a full dataset.

| Check | Command | Claude calls | What it shows |
|---|---|---|---|
| Test suite | `python -m pytest tests -q` | none | The code, the bundle (`hybrid_claude-opus-4-6_02DEC2026`, both load checks) and the reference data (blacklist r1) work together. Includes the check of the live test's built-in messages. |
| Live smoke test | `DESIGN2_1_LIVE=1 python -m pytest tests/test_live_smoke.py -q -s` | at most 15 | The live extraction path works end to end: the key, the model id, the parsing of Claude's replies, the 23-key response, and the calibrated fields. It uses 5 built-in made-up messages, so it needs no data file and sends no training data (D2_1i-14). Run it after changing the extraction code, the model, the bundle or the environment. It says nothing about accuracy. |
| Capped batch on the new dataset | `python -m inference.batch --dataset new.csv --max-messages 5 --confirm-spend`; in the notebook, `MAX_MESSAGES = 5` (Block F) | at most 15 | Everything the live test shows, **plus** the new file's columns, ids, label mapping and outputs. This is the pre-flight for a new dataset. Then run without `--max-messages`; that run's `metrics.md` is the evaluation. |

## The notebook

`design2_1_inference.ipynb` runs the same stages in the same order, one section each:

| Section | Stage |
|---|---|
| 1 | System specifications |
| 2 | Configuration, the only cell to edit |
| 3 | Dependency and path checks |
| 4 | Settings and secrets (Stage 1) |
| 5 | Label mapping |
| 6 | Bundle search (Stage 2) |
| 7 | Dataset (Stage 3) |
| 8 | Spend (Stage 4) |
| 9 | Service process (Stages 5–6) |
| 10 | Client and batch run (Stage 7) |
| 11 | Stop and collect (Stage 8) |
| 12 | Evaluation (Stage 9) |
| 13 | Report (Stage 10) |
| 14 | Analysis: tables, confusion matrix, reliability, per-message drill-down |
| 15 | Single message |

The code in Sections 4–13 and 15 is the `.py` modules' code, verbatim (D2_1i-17). `pipeline.py` is split at its stage markers, so each stage function sits in the section that runs it.

**Resume in the notebook.** With `RESUME_RUN_DIR` set, Sections 6–12 are skipped. Section 13 resumes the run with one call, `run_batch_pipeline(…, resume_dir=…)`, which is exactly what the command line runs. That function needs every stage defined, and the run's own settings and bundle come from its `run_config.json`.

**`NULL_EXTRACTION`** (Block D) is for tests only: no extractor calls, and every verdict is meaningless.

---

## What can go wrong, and what the pipeline does

| Situation | What happens | Where it shows |
|---|---|---|
| No calibrated bundle, or several | Stops at Stage 2 with the candidate table | console |
| The bundle's calibrators are invalid, or from another extractor | The service exits at load; the pipeline stops with its error | console, `service_stderr.txt` |
| The extractor key is missing | Stops at Stage 1 | console |
| A setting holds a value not in its list (D2_1i-21) | Stops at Stage 1, listing every accepted value and its meaning | console |
| The dataset file type is not `.csv` / `.json` / `.txt` | Stops at Stage 1 | console |
| A single-message file holds more than one message | Stops before anything is loaded or sent: gives the count and the batch-mode settings | console |
| Claude fails for one message (after retries) | Override → verdict, coverage `degraded`; otherwise 503 | `metrics.coverage`, `predictions.csv` |
| Claude rate-limits | Retries with a 30 s backoff inside the service; counted | `metrics.performance.extraction_retries` |
| The pipeline crashes or is interrupted | Answers already received are safe in `results.jsonl`; resume sends the rest | `--resume` |
| The service crashes mid-run | In-flight requests get transport errors and are recorded; resume re-sends them | `results.jsonl`, `service_stderr.txt` |
| A label is unknown | The row is classified but not evaluated; its value is listed | `metrics.coverage.unknown_label_values` |
| A metric cannot be computed | `null` with a reason | `metrics.json`, `metrics.md` |
