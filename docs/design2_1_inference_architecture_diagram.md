# Design 2_1 — Inference Pipeline: Architecture Diagram

All diagrams are plain ASCII in fenced blocks, so they render unchanged in any Markdown viewer and survive copy-paste into a ticket. Decision ids refer to `design2_1_inference_architectural_decisions.md`.

---

## 1. The code, folder by folder

> **Relocated 2026-12-03.** The folder now stands alone as the repository `BR_SMS_Design2_Inference/`: the contents of `design2_1_inference/` below sit in its root, alongside the shared read-only files, and the calibrated bundle `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` (plus its manifest) sits in the root too, where the default search (`BUNDLE_SEARCH_ROOT = DATA_DIR`) finds it. The default blacklist is now r1 (r0 only if r1 is absent). The live smoke test uses 5 built-in made-up messages (`tests/helpers.py` `LIVE_MESSAGES`), not corpus rows. The diagram below shows the original layout, which still works by setting `DATA_DIR` (D2_1i-01).

```
Deployment_Architecture/
│
├── design2_1_inference/                        ← THIS DESIGN: everything it runs (D2_1i-01)
│   ├── README.md                               quick start, settings, outputs, change log
│   ├── design2_1_inference.ipynb               the pipeline in one notebook (D2_1i-17)
│   ├── docs/                                   decisions · this diagram · process flow
│   │
│   ├── design2_1/      RUNTIME (Phases A + B)  copy of design1_1/ + Design 2's lock (D2_1i-03)
│   │   ├── _paths.py          reads DESIGN2_1_DATA_DIR / _URL_VERDICT_DIR / _MODULES_DIR   ← changed
│   │   ├── config.py          RuntimeConfig (+ require_extractor_match; gate_scope retired) ← changed
│   │   ├── bundle.py          load .pkl, validate calibrators, extractor check             ← changed
│   │   ├── calibration.py     validate · version · apply (Platt / isotonic)
│   │   ├── classifier.py      load() / classify() → 45-key record; blacklist lock (D2-08)  ← changed
│   │   ├── combination.py     the rule table: text verdict × URL class (D2_1i-23 … 27)     ← new
│   │   ├── gate.py            override gate, OVR#2 to OVR#4 (OVR#1 moved to the table)     ← changed
│   │   └── provider · extraction · matrix · scoring · reasons · explanation · placeholders
│   │
│   ├── service/        HTTP SERVICE            copy of Design 2's service/
│   │   ├── __main__.py        python -m service → uvicorn, 1 worker (D2_1i-11)
│   │   ├── settings.py        ServiceSettings (+ path settings, requirements, new policy)  ← changed
│   │   ├── app.py             /healthz /readyz /metrics /classify; fail_closed_vote 503    ← changed
│   │   ├── contract.py        45-key record → 25-key response, benchmark's 23 first (D2_1i-07, 23)  ← changed
│   │   ├── logline.py         content-free line (+ full record on loopback, D2_1i-08)       ← changed
│   │   ├── metrics.py         Prometheus counters and histograms
│   │   └── placeholders.py    size limits, thread pool, sentences
│   │
│   ├── inference/      PIPELINE (client side)  new (D2_1i-04 … D2_1i-16, D2_1i-21, D2_1i-22)
│   │   ├── options.py         every fixed list of values + meanings; validation reads it (D2_1i-21)
│   │   ├── settings.py        PipelineSettings: every path and knob, documented, validated
│   │   ├── envfile.py         copy ONE variable from .env into the environment, never print it
│   │   ├── labels.py          LabelMapping: fraud/benign sets, case-insensitive (D2_1i-13)
│   │   ├── bundle_search.py   explicit path, or search → exactly one calibrated bundle (D2_1i-04)
│   │   ├── dataset.py         read + check a .csv / .json / .txt → payloads (D2_1i-12, D2_1i-22)
│   │   ├── service_proc.py    start the service subprocess, wait ready, stop, read its logs
│   │   ├── client.py          one POST, or N concurrent POSTs → results.jsonl, resume (D2_1i-09)
│   │   ├── evaluate.py        labels + results + records → the metrics dict (D2_1i-15)
│   │   ├── report.py          metrics dict → metrics.json, metrics.md, predictions.csv
│   │   ├── pipeline.py        the 10 stages as functions, shared by batch.py, single.py, the notebook
│   │   ├── single.py          CLI: classify one message, typed or from a one-message file
│   │   └── batch.py           CLI: classify a dataset file, evaluate, write the run folder
│   │
│   ├── tools/build_notebook.py                 regenerates the notebook's code cells from inference/
│   ├── tests/                                  pytest suite (D2_1i-18)
│   └── outputs/<run_id>/                       run folders (gitignored, D2_1i-16)
│
│   SHARED, READ-ONLY — located through settings, never copied, never written (D2_1i-01)
├── Whitelist_v1.4.json  blacklist_v1.1_r0.json  brand_canonical_map_v12.json
├── curated_legitimate_domains_v14.json  SenderID_Database_full.json        ← DATA_DIR
├── url_verdict_v2_1.py                                                        ← URL_VERDICT_DIR
├── Additional Production Modules/  senderid_verdict.py  brand_matching.py     ← MODULES_DIR
├── outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_<RUN_STAMP>.pkl   ← BUNDLE_SEARCH_ROOT
└── mode1_2_production_notebook_hybridA_v3.ipynb      read by the parity tests only
```

---

## 2. Processes and the boundary between them

```
 ┌───────────────────────── pipeline process ─────────────────────────┐        ┌──────────── service process (python -m service) ────────────┐
 │  batch.py / single.py / the notebook                               │        │  uvicorn, 1 worker, bound to 127.0.0.1:<free port>           │
 │                                                                    │        │                                                              │
 │  settings ─> bundle_search ─> dataset ─> spend check               │ spawn  │  startup hook returns at once (bind first, D2-02)            │
 │                                   │                                │ ─────> │  background thread: Classifier.load()                        │
 │                                   v                                │  env:  │     reference data ─> guards ─> bundle ─> calibrators ─>     │
 │                           service_proc.start()                     │  SETTINGS JSON  extractor check ─> extractor                     │
 │                              poll ready event ◄────────────────────┼─ log ──│  ready event (load timings, memory, versions)                │
 │                              GET /readyz  ─────────────────────────┼──────> │  /readyz: model_version, calibration_version, extractor      │
 │                                   │                                │  key   │                                                              │
 │                                   v                                │        │  /classify (async):                                          │
 │   client.run_batch: CONCURRENCY threads, keep-alive sessions       │ HTTP   │    checks ─> run_in_threadpool(classify) ─> policy ─>        │
 │     POST /classify {event_id, sender, message, country}  ──────────┼──────> │    translate (25 keys) ─> log line (+ full record)           │
 │     ◄── 200 response | 503 extraction_unavailable  ◄───────────────┼─────── │                                                              │
 │     append to results.jsonl (lock)                                 │        │  thread pool (40) ──> Claude Messages API  ─────────> vendor │
 │                                   │                                │ SIGTERM│                                                              │
 │                           service_proc.stop()  ────────────────────┼──────> │  drain in-flight, dump blacklist mutations, shutdown event   │
 │                                   │                                │        └──────────────────────────────────────────────────────────────┘
 │                                   v                                │
 │   read service logs (records) ─> evaluate ─> report                 │
 │   metrics.json · metrics.md · predictions.csv                      │
 └────────────────────────────────────────────────────────────────────┘
```

The pipeline never imports the runtime. Everything it knows about a message arrives over HTTP (the response) or from the service's own log (the record).

---

## 3. Bundle selection (D2_1i-04, D2_1i-05)

```
                         BUNDLE_PATH set?
                        ┌──── yes ────┐────────────── no ───────────────┐
                        v                                               v
                 file exists? ──no──> STOP            rglob BUNDLE_GLOB under BUNDLE_SEARCH_ROOT
                        │yes                                            │
                        │                           for each candidate .pkl:
                        │                             manifest = derive name (stamped or unstamped)
                        │                             ├─ manifest missing / unreadable ........ reject
                        │                             ├─ REQUIRE_CALIBRATORS and no
                        │                             │  calibration_artefacts (or "disabled") . reject
                        │                             ├─ REQUIRE_EXTRACTOR_MATCH and
                        │                             │  artefacts.extractor.model_name ≠ CLAUDE_MODEL  reject
                        │                             ├─ BUNDLE_DATASET_PREFIX set, stamp ≠ prefix_*  reject
                        │                             ├─ BUNDLE_RUN_STAMP set, stamp ≠ it ............ reject
                        │                             └─ otherwise ........................... accept
                        │                                               │
                        │                              accepted == 1 ? ─┴─ 0 or ≥2 ─> STOP: table of every
                        │                                     │yes                      candidate + reason
                        v                                     v
                  ┌──────────────────── chosen bundle (path, sha256, stamp, candidates) ───────────────────┐
                  │ service loads it:  REQUIRE_CALIBRATORS ─> calibration.validate ─> extractor match     │
                  │                    any failure ─> load_failed event, process exits 3 ─> pipeline STOP │
                  └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. One message inside the service

```
POST /classify
   │  heartbeat ─> ready? (503 not_ready) ─> x-api-key (401) ─> body ≤ 16 KiB (413)
   │  ─> JSON object, field types (422) ─> event_id present? (200 NOT_CHECKED)
   │  ─> message ≤ 2,000 chars? (200 NOT_CHECKED + OVER_CAP)
   v
Classifier.classify()   (worker thread; Design 1_1's stages)
   guard ─> [lock] URL verdict ─> blacklist apply [unlock] ─> SenderID ─> EXTRACTION (Claude, ≤3 tries)
   ─> feature rows ─> GO · OW · DT ─> majority ─> combined_score ─> calibrators (if any)
   ─> override gate (OVR#2–4) ─> COMBINATION TABLE (text verdict × URL class; D2_1i-23)
   ─> reason codes ─> explanation ─> 45-key record (fired_rule, rule_evidence, user_message)
   │
   v
policy = fail_closed_vote (D2_1i-06)
   extraction failed?
     ├─ no ─────────────────────────────────────────────> translate: full 25-key response, coverage "full"
     └─ yes ─ override fired?  (the gate, or a flagging link row: D2_1i-27)
                ├─ yes ─> translate: verdict "fraud", override reasons;   coverage "degraded"
                │         score, shadow_score, calibrated_score, calibrated_shadow_score,
                │         confidence, risk_band, vote codes ─> null / removed
                └─ no ──> 503 {"error": "extraction_unavailable", "event_id": …}
   │
   v
log line: content-free fields + calibrated fields + status (+ full record, D2_1i-08)
Prometheus: responses by status, decision path, coverage, override arms, combination rule, stage histograms
```

---

## 5. Data: from inputs to outputs

```
INPUTS                                PROCESSES                                OUTPUTS (outputs/<run_id>/)
──────                                ─────────                                ───────
dataset .csv/.json/.txt ───> dataset.load: fields, ids, duplicates ───┐
                              labels.map: fraud / benign / unlabelled ─┼──────────────────────> predictions.csv
settings (+ .env key name) ─> PipelineSettings.validate ───────────────┤                       run_config.json
outputs_hybridA_v3/… ──────> bundle_search: exactly one ───────────────┤
reference data, modules ───> service: load, /classify ─────────────────┼─> results.jsonl (client side)
                                                                       ├─> service/start_n/logs (records)
Claude API ◄──────────────── extraction inside the service ────────────┤   service/start_n/dumps (blacklist)
                                                                       v
                              evaluate: join on event_id ───────────────────────────────────> metrics.json
                                coverage · classification (overall, by path, by coverage,     metrics.md
                                vote-only, per voter) · ranking · calibration · agreement ·
                                reasons · errors · performance · blacklist · provenance
```

---

## 6. Where each metric comes from (D2_1i-15)

```
                      labels   response   record (server log)   client result   ready / shutdown events
coverage                ●         ●                                  ●
final-verdict metrics   ●         ●
 …by decision path      ●         ●
 …by coverage           ●         ●
vote-only view          ●                       ● voters.majority
per voter (GO/OW/DT)    ●                       ● voters.*.vote
ranking (ROC/PR-AUC)    ●         ● score|shadow, calibrated
calibration             ●         ● calibrated  ● calibrated_scores (per voter)
agreement                                       ● score_vote_agree, calibrated_vote_agree
reasons / errors        ●         ●             ● primary_reason
latency, throughput                                                  ● client_ns, wall    ● server_internal_ms
per-stage, retries                              ● timing_ns, extraction.attempts/sleep_s
load, memory, startup                                                                     ●
blacklist build-up                                                                        ● shutdown dump
```

---

## 7. Resume (D2_1i-09)

```
run 1:  rows 1…N ──> results.jsonl:  200 ×k   503 ×m   transport error ×e   (crash / Ctrl-C after j answers)

run 2 (--resume outputs/<run_id>):
        read results.jsonl ─> latest result per event_id
        to_send = rows whose latest status ≠ 200   (503s, errors, never sent)
        new service start ─> service/start_2/ ─> POST to_send ─> append to the same results.jsonl
        evaluate uses the LATEST result per event_id, records from every start_n
```

---

## 8. Input files and the single-message source (D2_1i-22)

```
                       ┌─ .csv   header names the fields ────────────────┐
DATASET_PATH ──suffix──┼─ .json  object or array of objects ─────────────┼─> dataset.load_dataset ─> payloads + labels
(batch)                └─ .txt   one message per line + TXT_SENDER/COUNTRY┘   (same checks for all three)
                                  (id = line number, no labels)

SINGLE_SOURCE
  "text" ─> SINGLE_MESSAGE + SINGLE_SENDER / SINGLE_COUNTRY / SINGLE_LABEL ───────────────────────┐
  "file" ─> SINGLE_MESSAGE_FILE ─> dataset.load_dataset (same loader, MAX_MESSAGES ignored)        │
              ├─ 0 messages  ─> ValueError "holds no message"                                       │
              ├─ >1 messages ─> TooManyMessages: "<file> holds N messages … use batch mode:         │
              │                 RUN_BATCH = True, DATASET_PATH = …"   (nothing loaded, sent, spent) │
              └─ 1 message   ─> payload ───────────────────────────────────────────────────────────┤
                                                                                                    v
                                       bundle search ─> service start ─> POST /classify ─> response.json,
                                                                                            record.json, source.json
```

## 9. Legend

```
──>   data or control flow          ◄──   reply
●     the metric uses this source   STOP  the run ends with an explanatory error, nothing is guessed
[lock] … [unlock]   Design 2's blacklist lock around the read and the write (D2-08)
```
