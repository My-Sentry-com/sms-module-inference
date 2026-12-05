"""
Build design2_1_inference.ipynb from the inference/ modules (D2_1i-17).

    cd BR_SMS_Design2_Inference                # the repository root
    python tools/build_notebook.py            # writes design2_1_inference.ipynb (outputs empty)

WHY A BUILDER. The notebook carries the pipeline's code VERBATIM, so the notebook and the command line
can never compute different metrics. Hand-copying would drift; this script copies instead, and
tests/test_notebook_sync.py fails if any mirrored cell differs from its module.

WHAT IS MIRRORED. Every inference/*.py module the stages use (not batch.py, the CLI wrapper). Two
mechanical edits only, both needed because the notebook is one namespace:
  * lines `from inference.<module> import …` are removed — the names are defined by earlier cells;
  * single.py's `if __name__ == "__main__":` block is removed — in a kernel __name__ is "__main__",
    and the CLI would try to parse the kernel's own arguments.
pipeline.py is split at its `# ── Stage N` markers so each stage function sits in the section that
runs it. Each mirrored cell's metadata records {"design2_1_source": "<file>", "part": n}.

WHAT IS NOT MIRRORED. The runtime (design2_1/) and the service (service/) run in their own process,
started from this folder exactly as the command line starts them (D2_1i-02).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK = CODE_DIR / "design2_1_inference.ipynb"
IMPORT_LINE = re.compile(r"^from inference\.\w+ import .*$")
MAIN_BLOCK = 'if __name__ == "__main__":\n    raise SystemExit(main())\n'
STAGE_MARK = re.compile(r"^# ── (Stage \d+|All stages) ")


def notebook_source(rel: str) -> str:
    """A module's source as the notebook carries it (the two mechanical edits applied)."""
    text = (CODE_DIR / rel).read_text(encoding="utf-8")
    text = text.replace(MAIN_BLOCK, "")
    lines = [ln for ln in text.splitlines(keepends=True) if not IMPORT_LINE.match(ln.rstrip("\n"))]
    return "".join(lines).rstrip("\n") + "\n"


def pipeline_parts() -> dict:
    """pipeline.py split at its stage markers: {"header": …, "Stage 1": …, …, "All stages": …}."""
    parts, key, buf = {}, "header", []
    for ln in notebook_source("inference/pipeline.py").splitlines(keepends=True):
        m = STAGE_MARK.match(ln)
        if m:
            parts[key] = "".join(buf)
            key, buf = m.group(1), []
        buf.append(ln)
    parts[key] = "".join(buf)
    return parts


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str, source: str = None, part: int = 0) -> dict:
    meta = {} if source is None else {"design2_1_source": source, "part": part}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": text.rstrip("\n").splitlines(keepends=True)}


def mirror(rel: str) -> dict:
    return code(notebook_source(rel), rel, 0)


# ═════════════════════════════════════════════════════════════════════════════
#  The notebook, section by section
# ═════════════════════════════════════════════════════════════════════════════

def build() -> dict:
    P = pipeline_parts()
    stage = lambda name, n: code(P[name], "inference/pipeline.py", n)   # noqa: E731
    cells = []
    add = cells.extend

    add([md(TITLE)])
    add([md(S1_MD), code(S1_CODE)])
    add([md(S2_MD), code(S2_CODE)])
    add([md(S3_MD), code(S3_CODE)])
    add([md(S4_MD), mirror("inference/options.py"), mirror("inference/settings.py"), mirror("inference/envfile.py"),
         stage("header", 0), stage("Stage 1", 1), code(S4_RUN)])
    add([md(S5_MD), mirror("inference/labels.py"), code(S5_RUN)])
    add([md(S6_MD), mirror("inference/bundle_search.py"), stage("Stage 2", 2), code(S6_RUN)])
    add([md(S7_MD), mirror("inference/dataset.py"), stage("Stage 3", 3), code(S7_RUN)])
    add([md(S8_MD), stage("Stage 4", 4), code(S8_RUN)])
    add([md(S9_MD), mirror("inference/service_proc.py"), stage("Stage 5", 5), stage("Stage 6", 6), code(S9_RUN)])
    add([md(S10_MD), mirror("inference/client.py"), stage("Stage 7", 7), code(S10_RUN)])
    add([md(S11_MD), stage("Stage 8", 8), code(S11_RUN)])
    add([md(S12_MD), mirror("inference/evaluate.py"), stage("Stage 9", 9), code(S12_RUN)])
    add([md(S13_MD), mirror("inference/report.py"), stage("Stage 10", 10), stage("All stages", 11), code(S13_RUN)])
    add([md(S14_MD), code(S14_TABLES), code(S14_CONFUSION), code(S14_RELIABILITY), code(S14_DRILL)])
    add([md(S15_MD), mirror("inference/single.py"), code(S15_RUN)])
    add([md(CHANGELOG)])
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "fraudDetect_SmsModule", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.18"}}, "nbformat": 4, "nbformat_minor": 5}


# ── Markdown and run cells ───────────────────────────────────────────────────

TITLE = r"""
# Design 2_1 — Inference Pipeline: Single and Batch Classification with Metrics
### SMS Fraud Detection: calibrated v3 bundle · Design 2's HTTP service · live Claude extraction · labelled evaluation

**Sections:**
| Section | Description | Process-flow stage |
|---------|-------------|--------------------|
| 1 | System specifications capture | — |
| 2 | **Configuration ← edit this cell only** — Blocks A–H | — |
| 3 | Dependency and path checks | — |
| 4 | Settings and secrets — `settings.py`, `envfile.py`, Stage 1 | 1 |
| 5 | Label mapping — `labels.py` | 3 (part) |
| 6 | Bundle selection — `bundle_search.py`, exactly one match | 2 |
| 7 | Dataset — `dataset.py`, columns, ids, labels | 3 |
| 8 | Spend estimate and confirmation | 4 |
| 9 | Run folder and service start — `service_proc.py` | 5, 6 |
| 10 | Batch classification — `client.py`, concurrent POSTs, `results.jsonl` | 7 |
| 11 | Stop the service and collect its logs | 8 |
| 12 | Evaluation — `evaluate.py`, every metric | 9 |
| 13 | Outputs — `report.py`: `metrics.json`, `metrics.md`, `predictions.csv` | 10 |
| 14 | Analysis — tables, confusion matrix, reliability, per-message drill-down | — |
| 15 | Single message — `single.py` | — |
| — | Change log | — |

---
> **Usage:** edit **Section 2** only, then *Restart & Run All*. Run the notebook from its own folder, the repository root `BR_SMS_Design2_Inference/` (Jupyter and VS Code do this by default).
>
> **What it does:** finds the one calibrated bundle trained by `mode1_2_production_notebook_hybridA_v3.ipynb`, starts **Design 2's HTTP service** with it in a separate process, sends every row of a labelled CSV to `POST /classify` with **live Claude extraction**, and evaluates the answers against the labels. Everything is written to one run folder: `metrics.json`, `metrics.md`, `predictions.csv`, and the raw logs.
>
> **Same code as the command line:** the code cells tagged with a source file (cell metadata `design2_1_source`) are the `inference/*.py` modules **verbatim**, generated by `tools/build_notebook.py`. `tests/test_notebook_sync.py` fails if they differ, so this notebook and `python -m inference.batch` cannot compute different metrics (D2_1i-17). Edit the `.py` file, then rebuild the notebook. Do not edit those cells by hand.
>
> **Specification:** `docs/design2_1_inference_architectural_decisions.md` (decisions D2_1i-nn), `docs/design2_1_inference_architecture_diagram.md`, `docs/design2_1_inference_process_flow.md`.

---
### Prerequisites

A run needs the following. By default all of it is in this folder, the repository root; the shared files are **read, never written**. Every location is a Section 2 setting, and Section 3 checks the folders before anything runs.

| Needed for a run | Default location (Section 2 setting) | Notes |
|---|---|---|
| Reference data: `Whitelist_v1.4.json`, `blacklist_v1.1_r1.json` (or `blacklist_v1.1_r0.json` if r1 is absent), `brand_canonical_map_v12.json`, `curated_legitimate_domains_v14.json`, `SenderID_Database_full.json` | this folder (`DATA_DIR`) | Every `.json` file is stored with Git LFS: run `git lfs pull` after cloning |
| `url_verdict_v2_1.py` | this folder (`URL_VERDICT_DIR`) | |
| `senderid_verdict.py`, `brand_matching.py` | `Additional Production Modules/` (`MODULES_DIR`) | |
| A **calibrated** bundle `.pkl` plus its manifest `.json` | this folder: `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` and its manifest (found by the search, or set `BUNDLE_PATH`) | Produced by `mode1_2_production_notebook_hybridA_v3.ipynb`; calibrators fitted with `claude-opus-4-6`. The search requires exactly one match under `DATA_DIR`. |
| `ANTHROPIC_API_KEY` | the environment, or this folder's `.env` (`ENV_FILE`) | Never printed or written |
| Your messages: `.csv`, `.json` or `.txt` | `DATASET_PATH` (batch) or `SINGLE_MESSAGE_FILE` (single) | Or type one message in Block H |
| Python environment `fraudDetect_SmsModule` | conda; select it as this notebook's kernel | Packages pinned in **`requirements_25OCT2026_SmsModule.txt`** in this folder (conda export) |

The test suite uses the same files, plus some optional ones (`hybrid_sms_dataset.csv`, the v3 training notebook). They are listed in this folder's `README.md`, under *Prerequisites*.
"""

S1_MD = "## Section 1 — System Specifications Capture\n\nRecorded so a run's figures can be read against the machine that produced them. The same facts go into `metrics.json → provenance.machine`."
S1_CODE = r'''
# =============================================================================
# SECTION 1 — SYSTEM SPECIFICATIONS
# =============================================================================
import os, platform, sys
from pathlib import Path

try:
    import psutil
    _ram = f"{psutil.virtual_memory().total / 1e9:,.1f} GB total, {psutil.virtual_memory().available / 1e9:,.1f} GB free"
except ImportError:
    _ram = "psutil not installed"

print(f"Platform   : {platform.platform()}")
print(f"Python     : {sys.version.split()[0]}  ({sys.executable})")
print(f"CPU count  : {os.cpu_count()}")
print(f"Memory     : {_ram}")
print(f"Working dir: {Path.cwd()}")
'''

S2_MD = r"""
## Section 2 — Configuration  ← Edit This Cell Only

> **Blocks:**
> - **Block A** — What to run: batch, single message, resume
> - **Block B** — Paths to the shared, read-only files (D2_1i-01): reference data, modules, outputs, `.env`
> - **Block C** — Bundle selection (D2_1i-04, D2_1i-05): explicit path or search, the two requirements
> - **Block D** — Extractor (live Claude)
> - **Block E** — Dataset columns and label mapping (D2_1i-12, D2_1i-13)
> - **Block F** — Batch: concurrency, spend confirmation, limits (D2_1i-09)
> - **Block G** — Service: extraction-failure policy (D2_1i-06)
> - **Block H** — Single message (Section 15)
>
> Every name here matches a `PipelineSettings` field (Section 4) in lower case. `inference/settings.py` documents each one.
>
> **Settings with a fixed list of values** (`LLM_METHOD`, `EXTRACTION_FAILURE_POLICY`, the dataset file type, `SINGLE_SOURCE`) list **every** accepted value in their comment below. The same lists, with the same meanings, are in `inference/options.py` (Section 4), which Stage 1 validates against; a value not listed is refused with the full list. `tests/test_options.py` fails if this cell stops naming any accepted value (D2_1i-21). Every `True`/`False` setting says what each value does.
"""
S2_CODE = r'''
# =============================================================================
# ⚙️  SECTION 2 — USER CONFIGURATION — Edit values below, then Restart & Run All
# =============================================================================
from pathlib import Path

# ── BLOCK A — What to run ────────────────────────────────────────────────────
# RUN_BATCH       True  -> Sections 6–13 classify every message in DATASET_PATH and write the run folder.
#                 False -> Sections 6–13 are skipped (use Section 15 for one message).
# RESUME_RUN_DIR  None, or an existing run folder (outputs/<run_id>). Its own settings and bundle are
#                 reused (the bundle's SHA-256 must be unchanged); only rows whose latest answer was
#                 not a 200 are sent again, by a new service start (D2_1i-09).
RUN_BATCH      = True
RESUME_RUN_DIR = None          # e.g. Path("outputs/20261203T101500Z_my_dataset")

# ── BLOCK B — Paths (D2_1i-01) ────────────────────────────────────────────────
# This folder carries its own code but READS files shared with the other designs. Each is a setting,
# so the folder can be pointed elsewhere without code changes. Relative paths are relative to this
# notebook's folder (the repository root), which holds all of them by default.
#   DATA_DIR         reference data (whitelist, blacklist r1 or r0, brand map, curated domains, SenderID
#                    denylist). The service works from this folder, so relative reference paths resolve here.
#   URL_VERDICT_DIR  holds url_verdict_v2_1.py                 (None -> DATA_DIR)
#   MODULES_DIR      holds senderid_verdict.py, brand_matching.py (None -> DATA_DIR/"Additional Production Modules")
#   OUTPUT_ROOT      run folders are created here (gitignored)
#   ENV_FILE         where ANTHROPIC_API_KEY is read from if it is not already in the environment
DATA_DIR        = Path(".")
URL_VERDICT_DIR = None
MODULES_DIR     = None
OUTPUT_ROOT     = Path("outputs")
ENV_FILE        = Path(".env")

# ── BLOCK C — Bundle (D2_1i-04, D2_1i-05) ──────────────────────────────────────
# BUNDLE_PATH set   -> that .pkl is used; no search.
# BUNDLE_PATH None  -> search BUNDLE_SEARCH_ROOT for BUNDLE_GLOB; keep only bundles whose manifest says
#                      they are calibrated with CLAUDE_MODEL; EXACTLY ONE must remain, or the run stops
#                      and lists every candidate. Narrow with BUNDLE_DATASET_PREFIX / BUNDLE_RUN_STAMP.
# The v3 notebook writes outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_<RUN_STAMP>.pkl,
# RUN_STAMP = <dataset prefix>_<model>_<DDMMMYYYY>[_rN], e.g. hybrid_claude-opus-4-6_02DEC2026.
# REQUIRE_CALIBRATORS      True  -> refuse a bundle without calibrators (the run needs calibrated fields).
#                          False -> accept one; every calibrated field is then null.
# REQUIRE_EXTRACTOR_MATCH  True  -> refuse calibrators fitted on another extractor's output than CLAUDE_MODEL.
#                          False -> accept them (their probabilities may not hold for this extractor).
# Switch both to False ONLY to run a bundle without calibrators (v2), e.g. for a smoke test.
BUNDLE_PATH             = None     # e.g. Path("output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl")
BUNDLE_SEARCH_ROOT      = None     # None -> DATA_DIR, searched recursively
BUNDLE_GLOB             = "output_5_direct_inference_bundle*.pkl"
BUNDLE_DATASET_PREFIX   = None     # e.g. "hybrid"
BUNDLE_RUN_STAMP        = None     # e.g. "hybrid_claude-opus-4-6_02DEC2026"
REQUIRE_CALIBRATORS     = True
REQUIRE_EXTRACTOR_MATCH = True

# ── BLOCK D — Extractor ──────────────────────────────────────────────────────
# Live calls to Claude from inside the service. The key is read from ANTHROPIC_API_KEY or ENV_FILE,
# passed to the service process's environment only, and never printed or written (D2_1i-20).
#
# LLM_METHOD — which extractor the service calls.
#   "CLAUDE"  Anthropic's API with CLAUDE_MODEL. The ONLY value this pipeline accepts (D2_1i-21).
#   The runtime and the stand-alone service also know "API" (OpenRouter / DeepSeek) and "LOCAL"
#   (Ollama), but this pipeline's key handling, spend estimate and bundle extractor check are built
#   for Claude only, so they are refused here rather than half-working. Use `python -m service` for them.
# CLAUDE_MODEL — free text (any Claude model id). With REQUIRE_EXTRACTOR_MATCH it must be the model
#   the bundle's calibrators were fitted with (the v3 notebook's extractor), or the run stops.
LLM_METHOD        = "CLAUDE"
CLAUDE_MODEL      = "claude-opus-4-6"
EXTRACTOR_KEY_ENV = "ANTHROPIC_API_KEY"

# (GATE_SCOPE was retired, D2_1i-24: the combination table decides what every kind of link does.
#  See docs/design2_1_inference_combination_rules.md. Its old "non_whitelisted" behaviour is what
#  the table does.)

# NULL_EXTRACTION — switches the Claude extractor OFF. For tests of the plumbing only.
#   False (always, for a real run)  every message is sent to Claude for its feature extraction.
#   True   no Claude call is made and no API key is needed. Every message gets the extractor's
#          FAILURE result (error "NULL_EXTRACTION_MODE"), so the three voters score 0.0 and only
#          the link rules and the hard overrides (SenderID, blacklist) can produce a verdict. Under the
#          fail_closed_vote policy (Block G) a message with no override then gets a 503.
#          The metrics from such a run describe nothing about the model.
NULL_EXTRACTION   = False

# ── BLOCK E — Dataset and labels (D2_1i-12, D2_1i-13) ──────────────────────────
# DATASET_PATH — the messages to classify. Its file type is chosen by suffix (D2_1i-22):
#   ".csv"   headered CSV, one message per row; columns named by the *_COLUMN settings below.
#   ".json"  one object, or an array of objects, one per message; keys named like the CSV columns.
#   ".txt"   one message per non-blank line, message text ONLY: sender / country come from
#            TXT_SENDER / TXT_COUNTRY, event_id is the line number, and there are no labels.
#            (A message containing line breaks needs .csv or .json.)
# All are read as UTF-8. For .csv / .json the sender, message and country fields are required:
#   ID_COLUMN    -> event_id (absent: the 1-based row / object number). Ids must be unique.
#   LABEL_COLUMN -> ground truth (absent: predictions and performance only, no classification metrics).
# Labels are mapped to the classifier's scale, FRAUD being the positive class:
#   FRAUD_LABELS  -> fraud  (1)      BENIGN_LABELS -> benign (0)
#   case-insensitive, surrounding spaces ignored; the two sets must not overlap;
#   empty or unknown -> the row is UNLABELLED: still classified, left out of the metrics, counted.
# An inference dataset never contains training data (D2_1i-14): every labelled row is evaluated.
DATASET_PATH   = None                       # e.g. Path("my_labelled_messages.csv")
SENDER_COLUMN  = "sender"
MESSAGE_COLUMN = "message"
COUNTRY_COLUMN = "receiverISOCountryCode"
ID_COLUMN      = "dataset_row_id"
LABEL_COLUMN   = "label"
FRAUD_LABELS   = ("SPAM", "fraud", "1")
BENIGN_LABELS  = ("HAM", "benign", "0")
TXT_SENDER     = None                       # .txt only: sender for every line (None -> sent as missing)
TXT_COUNTRY    = None                       # .txt only: receiver ISO country for every line, e.g. "US"

# ── BLOCK F — Batch (D2_1i-09) ────────────────────────────────────────────────
# CONCURRENCY    concurrent connections to the service (each one request in flight)
# CONFIRM_SPEND  False -> Section 8 (and Section 15) print the worst-case Claude calls and STOP.
#                True  -> the messages are sent and Claude is paid for.
# MAX_MESSAGES   None, or the first N messages only (a trial run). Not used by Section 15.
#                Pre-flight for a NEW dataset: run once with MAX_MESSAGES = 5 (at most 15 Claude calls). That
#                checks the file's columns and labels with live extraction; then set None for the full run.
#                (The live smoke test, tests/test_live_smoke.py, checks the extraction path on built-in
#                messages after code, model or bundle changes; it does not check your dataset.)
CONCURRENCY       = 4
CONFIRM_SPEND     = False
MAX_MESSAGES      = None
REQUEST_TIMEOUT_S = 900.0                   # far above the extractor's ~186 s worst case
PROGRESS_EVERY    = 25

# ── BLOCK G — Service (D2_1i-06) ──────────────────────────────────────────────
# EXTRACTION_FAILURE_POLICY — what the service answers when the Claude call FAILS for a message
# (a successful call is answered the same way under every policy):
#   "fail_closed_vote"  DEFAULT. Override fired -> 200: the override verdict and its reasons, vote fields
#                       withheld, coverage "degraded". No override -> 503 extraction_unavailable, no verdict.
#   "fail_closed"       Any failed call -> 503 extraction_unavailable, even when an override fired.
#   "degraded"          Override fired -> as fail_closed_vote. No override -> 200 with verdict null
#                       (decision_path "deterministic_only").
#   "design1_parity"    200 with the vote computed on EMPTY indicators, as the design 1 benchmark did.
#                       For benchmark comparisons only, never for production.
EXTRACTION_FAILURE_POLICY = "fail_closed_vote"
THREADPOOL_SIZE           = 40
SERVICE_START_TIMEOUT_S   = 600.0

# ── BLOCK H — Single message (Section 15) ────────────────────────────────────
# Classify ONE message, e.g. to check a message someone reported, or to try the setup before a batch.
# Uses the same bundle search, service, policy and extractor as a batch.
#   RUN_SINGLE      True  -> Section 15 runs (also needs CONFIRM_SPEND = True: up to 3 Claude calls).
#                   False -> Section 15 is skipped.
#   SINGLE_SOURCE   where the message comes from (D2_1i-22):
#     "text"  DEFAULT. SINGLE_MESSAGE as typed below, with SINGLE_SENDER / SINGLE_COUNTRY / SINGLE_LABEL.
#     "file"  SINGLE_MESSAGE_FILE: a .csv, .json or .txt file read exactly as a batch dataset (Block E
#             column names and label mapping). It must hold EXACTLY ONE message; with more, Section 15
#             stops, says how many it holds, and tells you to run it as a batch instead. Nothing is sent.
#             .csv / .json carry their own sender, country, id and label (SINGLE_SENDER / SINGLE_COUNTRY
#             are not used; SINGLE_LABEL only if the file has no label). .txt carries the text only:
#             SINGLE_SENDER / SINGLE_COUNTRY / SINGLE_LABEL fill the rest.
#   SINGLE_SENDER   the sender (phone number or alphanumeric ID);  SINGLE_COUNTRY  the receiver's ISO
#                   country code (the SenderID rules use it);  SINGLE_LABEL  optional ground truth,
#                   mapped with FRAUD_LABELS / BENIGN_LABELS (Block E) -> prints TP/FP/TN/FN.
# The text below is an example scam message; replace it. Writes outputs/single_<timestamp>/.
RUN_SINGLE          = False
SINGLE_SOURCE       = "text"                 # "text" | "file"
SINGLE_MESSAGE      = "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461."
SINGLE_MESSAGE_FILE = None                   # e.g. Path("one_message.json")   (SINGLE_SOURCE = "file")
SINGLE_SENDER       = "+1 (908) 523-1968"
SINGLE_COUNTRY      = "US"
SINGLE_LABEL        = None                   # optional, e.g. "SPAM"

print("Configuration loaded.")
print(f"  Batch            : {RUN_BATCH}  dataset={DATASET_PATH}  resume={RESUME_RUN_DIR}")
print(f"  Bundle           : {'explicit ' + str(BUNDLE_PATH) if BUNDLE_PATH else 'search (exactly one match)'}")
print(f"  Requirements     : calibrators={REQUIRE_CALIBRATORS}  extractor match={REQUIRE_EXTRACTOR_MATCH}")
print(f"  Extractor        : {LLM_METHOD} {CLAUDE_MODEL}")
print(f"  Concurrency      : {CONCURRENCY}   confirm spend: {CONFIRM_SPEND}   max messages: {MAX_MESSAGES}")
print(f"  Policy           : {EXTRACTION_FAILURE_POLICY}")
'''

S3_MD = "## Section 3 — Dependency and Path Checks\n\nFails fast, before anything is loaded or spent: the libraries the pipeline and the service need, and the folder layout the notebook relies on. Runs from `design2_1_inference/` (where `service/` and `design2_1/` are), because the service process is started from here."
S3_CODE = r'''
# =============================================================================
# SECTION 3 — DEPENDENCY AND PATH CHECKS
# =============================================================================
import importlib.util

_missing = [m for m in ("numpy", "requests", "sklearn", "fastapi", "uvicorn", "prometheus_client", "joblib", "torch")
            if importlib.util.find_spec(m) is None]
assert not _missing, f"missing packages: {_missing} — use the fraudDetect_SmsModule environment"

_here = Path.cwd().resolve()
assert (_here / "service" / "app.py").exists() and (_here / "design2_1" / "classifier.py").exists(), (
    f"run this notebook from design2_1_inference/ (it is in {_here}); the service is started from there")
for _p, _what in ((Path(DATA_DIR), "DATA_DIR"), (Path(URL_VERDICT_DIR or DATA_DIR) / "url_verdict_v2_1.py", "url_verdict_v2_1.py")):
    assert _p.resolve().exists(), f"{_what} not found: {_p.resolve()}"
import sklearn
print(f"  ✅ packages present (scikit-learn {sklearn.__version__}; the bundle pins 1.5.1 — checked by the service at load)")
print(f"  ✅ folder: {_here}")
'''

S4_MD = r"""
## Section 4 — Settings and Secrets  (Stage 1)

**What happens.** The Section 2 constants become one `PipelineSettings` object:
- every path is made absolute;
- every default is filled in (`URL_VERDICT_DIR` → `DATA_DIR`, and so on);
- everything is validated: the shared folders and files exist, `CONCURRENCY ≥ 1`, and every setting with a fixed list of values (`LLM_METHOD`, `EXTRACTION_FAILURE_POLICY`, the dataset file type) holds one of them. A refused value is reported with **every** accepted value and its meaning, taken from `inference/options.py` (D2_1i-21).

`prepare_settings` then makes the extractor key available. If `ANTHROPIC_API_KEY` is not already in the environment, that one variable, and only that one, is copied from `ENV_FILE`. The value is never printed.

**The code cells below are the modules, verbatim:** `inference/options.py` (every fixed list of values, with meanings), `inference/settings.py`, `inference/envfile.py`, and the opening of `inference/pipeline.py` with Stage 1. The last cell is the only one written for the notebook: it builds the settings from Section 2.

**Resume.** On a resume (`RESUME_RUN_DIR` set), Sections 6–12 are skipped. Section 13 resumes the run in one call, `run_batch_pipeline(…, resume_dir=…)`, which is exactly what `python -m inference.batch --resume` runs. The run folder's own `run_config.json` supplies the settings and the bundle, so the resumed part uses exactly what the run started with.
"""
S4_RUN = r'''
# ── Run Stage 1 ──────────────────────────────────────────────────────────────
SETTINGS = PipelineSettings(
    data_dir=DATA_DIR, url_verdict_dir=URL_VERDICT_DIR, modules_dir=MODULES_DIR, output_root=OUTPUT_ROOT,
    env_file=ENV_FILE, bundle_path=BUNDLE_PATH, bundle_search_root=BUNDLE_SEARCH_ROOT, bundle_glob=BUNDLE_GLOB,
    bundle_dataset_prefix=BUNDLE_DATASET_PREFIX, bundle_run_stamp=BUNDLE_RUN_STAMP,
    require_calibrators=REQUIRE_CALIBRATORS, require_extractor_match=REQUIRE_EXTRACTOR_MATCH,
    llm_method=LLM_METHOD, claude_model=CLAUDE_MODEL, extractor_key_env=EXTRACTOR_KEY_ENV,
    null_extraction=NULL_EXTRACTION,
    dataset_path=DATASET_PATH, sender_column=SENDER_COLUMN, message_column=MESSAGE_COLUMN,
    country_column=COUNTRY_COLUMN, id_column=ID_COLUMN, label_column=LABEL_COLUMN,
    fraud_labels=FRAUD_LABELS, benign_labels=BENIGN_LABELS, txt_sender=TXT_SENDER, txt_country=TXT_COUNTRY,
    concurrency=CONCURRENCY, max_messages=MAX_MESSAGES,
    confirm_spend=CONFIRM_SPEND, request_timeout_s=REQUEST_TIMEOUT_S, progress_every=PROGRESS_EVERY,
    extraction_failure_policy=EXTRACTION_FAILURE_POLICY, threadpool_size=THREADPOOL_SIZE,
    service_start_timeout_s=SERVICE_START_TIMEOUT_S)

# STEP: Sections 6–12 run a NEW batch stage by stage. A RESUME is one call in Section 13 instead
# (run_batch_pipeline(…, resume_dir=…)), because it reuses the run's own settings and bundle.
STEP = RUN_BATCH and not RESUME_RUN_DIR
RUN = BUNDLE = None
S = prepare_settings(SETTINGS, need_dataset=STEP)
print(f"Settings ready. data_dir={S.data_dir}" + ("   (resume: see Section 13)" if RESUME_RUN_DIR else ""))
print(f"  {S.extractor_key_env}: {'available (value not shown)' if os.environ.get(S.extractor_key_env) else 'not needed (null extraction)'}")
'''

S5_MD = r"""
## Section 5 — Label Mapping  (D2_1i-13)

**Why it is needed.** The dataset says `SPAM` / `HAM`, while the classifier says `fraud` / `benign`, and other datasets may say `1` / `0` or `smishing` / `legit`. `LabelMapping` decides how they meet. **Fraud is the positive class**, so precision means "of the messages flagged, how many were fraud", and recall means "of the fraud, how much was caught". The mapping is case-insensitive and ignores surrounding spaces. A label that is empty, or in neither set, makes its row **unlabelled**: the row is still classified, but it is left out of the metrics and counted, so nothing disappears silently.

The cell below the module shows how the configured mapping treats a few example values.
"""
S5_RUN = r'''
# ── Show the configured mapping ──────────────────────────────────────────────
MAPPING_PREVIEW = LabelMapping(fraud_labels=tuple(S.fraud_labels), benign_labels=tuple(S.benign_labels))
for _v in ("SPAM", " spam ", "HAM", "fraud", "0", "", "smishing"):
    print(f"  {_v!r:12} -> {label_name(MAPPING_PREVIEW.map(_v)) or 'unlabelled'}")
'''

S6_MD = r"""
## Section 6 — Bundle Selection  (Stage 2, D2_1i-04 / D2_1i-05)

**Rules.**
1. If `BUNDLE_PATH` is set, that file is used.
2. Otherwise every `output_5_direct_inference_bundle*.pkl` under the search root is a candidate. Each candidate is judged by **its manifest**; the pickle is not opened here. A candidate is rejected, with the reason recorded, when:
   - its manifest is missing;
   - it is not calibrated;
   - its calibrators were fitted with a different extractor model;
   - it fails the prefix or stamp filter.
3. **Exactly one** candidate must remain. Otherwise the run stops and prints every candidate. In production, two training runs must never silently swap models.

The manifest is only a pre-filter. In Section 9 the service validates the pickled calibrators themselves (D1_1-02) and checks the extractor again (D2_1i-05).
"""
S6_RUN = r'''
# ── Run Stage 2 ──────────────────────────────────────────────────────────────
if STEP:
    BUNDLE = choose_bundle(S)
    print(f"Bundle ({BUNDLE.source}): {BUNDLE.path}")
    print(f"  sha256 {BUNDLE.sha256[:16]}…  stamp {BUNDLE.run_stamp}  calibrated (manifest): {BUNDLE.calibrated_per_manifest}")
    print("Candidates:")
    for _c in BUNDLE.candidates:
        print(f"  {'ACCEPTED' if _c['accepted'] else 'rejected'}  {_c['path']}\n            {_c['reason']}")
'''

S7_MD = r"""
## Section 7 — Dataset  (Stage 3, D2_1i-12)

`DATASET_PATH` is read and checked before anything is sent. Its type is chosen by suffix (D2_1i-22):
- **`.csv`**: one message per row;
- **`.json`**: one object, or an array of objects;
- **`.txt`**: one message per non-blank line. It holds the text only, so `TXT_SENDER` / `TXT_COUNTRY` fill sender and country, the line number is the id, and there are no labels.

All three go through the same checks:
- for `.csv` / `.json`, the three input fields must be present;
- ids, from `ID_COLUMN` or the row / object / line number, must be non-empty and unique;
- empty cells become `null`;
- labels are mapped with Section 5's rules.

**Output:** the payloads to POST, and a label table keyed by `event_id`.
"""
S7_RUN = r'''
# ── Run Stage 3 ──────────────────────────────────────────────────────────────
if STEP:
    DATASET, MAPPING = load_inputs(S)
    PAYLOADS = DATASET.payloads
    _m = [v["mapped"] for v in DATASET.labels.values()]
    print(f"Dataset: {DATASET.path}   (file type {DATASET.file_type})")
    print(f"  rows {len(DATASET.payloads):,} (file {DATASET.n_rows_in_file:,})  ids from {DATASET.id_source}  "
          f"labels: {'yes' if DATASET.has_labels else 'NO — predictions only'}")
    if DATASET.has_labels:
        print(f"  fraud {_m.count(1):,} · benign {_m.count(0):,} · unlabelled {_m.count(None):,}")
    print(f"  to send now: {len(PAYLOADS):,}")
'''

S8_MD = r"""
## Section 8 — Spend Estimate and Confirmation  (Stage 4)

Every message calls Claude, overridden ones included: shadow scoring needs the vote even when an override decides (D-16). The worst case is **3 calls per message**, because the runtime retries up to twice; usually it is 1. With `CONFIRM_SPEND = False` this cell stops the notebook here, before anything is sent. Set it to `True` in Section 2 and re-run.
"""
S8_RUN = r'''
# ── Run Stage 4 ──────────────────────────────────────────────────────────────
if STEP:
    ESTIMATE = spend_estimate(len(PAYLOADS), S)
    require_confirmation(ESTIMATE, S)                    # raises SpendNotConfirmed (stops Run All) if not confirmed
    print("Spend confirmed.")
'''

S9_MD = r"""
## Section 9 — Run Folder and Service Start  (Stages 5–6, D2_1i-02)

1. **Run folder.** `outputs/<UTC timestamp>_<dataset name>/` is created, with `run_config.json`: every setting, the bundle choice and the dataset's SHA-256. Secret values are never written, only the names of the variables that hold them. (A resume, Section 13, reuses its folder and adds `service/start_<n+1>/`.)
2. **Service start.** The service is launched as `python -m service --settings-json …` from this folder:
   - a **random API key** for this start, in the subprocess environment only;
   - loopback `127.0.0.1` on a free port, **one worker**, policy `fail_closed_vote`;
   - full 45-key records in its log, and the blacklist dump at shutdown.

   The service binds at once and loads in the background. It writes a **ready** event (load timings per file, memory, `model_version`, `calibration_version`) once the bundle and its calibrators have passed every check. If the load fails, for example because the calibrators were fitted with another extractor, the service exits and this cell prints its error.

The `/readyz` reply is saved as `readyz.json`: it is exactly what is answering.
"""
S9_RUN = r'''
# ── Run Stages 5–6 ───────────────────────────────────────────────────────────
PROC = None
if STEP and PAYLOADS:
    RUN = new_run_folder(S, Path(S.dataset_path).stem)
    write_run_config(RUN, S, DATASET, BUNDLE, MAPPING, ESTIMATE)
    START_N = RUN.next_start_n()
    PROC, SERVICE_KEY, START_INFO = start_service(S, BUNDLE, RUN.start_dir(START_N), START_N)
    print(f"Run folder: {RUN.path}")
    print(f"readyz: { {k: START_INFO['readyz'].get(k) for k in ('model_version', 'calibration_version', 'calibration_label')} }")
elif STEP:
    print("The dataset has no rows to send.")
'''

S10_MD = r"""
## Section 10 — Batch Classification  (Stage 7, D2_1i-09)

`CONCURRENCY` threads each hold one keep-alive connection and take the next payload, so at most `CONCURRENCY` requests are in flight. Inside the service, each message goes through Design 1_1's stages:
1. URL verdict and blacklist update, under the lock;
2. SenderID verdict;
3. **live Claude extraction**;
4. feature rows;
5. GO, OW and DT, the 2-of-3 majority and the calibrated values;
6. the override gate, reason codes and explanation.

The result is then translated to the **25-key response**.

**Every answer is appended to `results.jsonl` the moment it arrives**, so an interruption loses at most the in-flight requests, and a resume sends only what is missing. If anything goes wrong here, the service is stopped before the error is re-raised: a leftover service would hold memory and could keep spending.
"""
S10_RUN = r'''
# ── Run Stage 7 ──────────────────────────────────────────────────────────────
BATCH_SUMMARY = None
if PROC is not None:
    try:
        BATCH_SUMMARY = classify_payloads(PROC, SERVICE_KEY, PAYLOADS, S, RUN, START_N)
        print(f"Batch done: {BATCH_SUMMARY}")
    except BaseException:
        stop_service(PROC, START_INFO, BATCH_SUMMARY)    # never leave a service running
        PROC = None
        raise
'''

S11_MD = r"""
## Section 11 — Stop the Service and Collect  (Stage 8)

1. One `/metrics` (Prometheus) scrape is saved as `prometheus.txt`.
2. The service gets SIGTERM. uvicorn lets in-flight requests finish, then the shutdown hook writes the blacklist working copy's mutations and the memory at shutdown.
3. `start_summary.json` records this start: startup-to-ready, the batch summary, the Prometheus totals and the exit code.
"""
S11_RUN = r'''
# ── Run Stage 8 ──────────────────────────────────────────────────────────────
if PROC is not None:
    STOP_SUMMARY = stop_service(PROC, START_INFO, BATCH_SUMMARY)
    PROC = None
    print(f"Service stopped (exit code {STOP_SUMMARY['exit_code']}); prometheus: {STOP_SUMMARY['prometheus']}")
'''

S12_MD = r"""
## Section 12 — Evaluation  (Stage 9, D2_1i-14 / D2_1i-15)

Three inputs are joined on `event_id`:
- the **labels** (Section 7);
- the **latest client result** per row (`results.jsonl`);
- the **latest full record** per row (the service's logs).

**Who is evaluated:** a row with a mapped label **and** a `fraud` / `benign` verdict. Every other row is counted in `coverage` under exactly one reason: `not_sent`, `transport_error`, `no_verdict_extraction_unavailable` (503), `other_http_error`, `not_checked`, `no_verdict`, `dataset_has_no_labels` or `unlabelled`.

**What is computed:**

| Group | Metrics |
|---|---|
| Classification | Confusion matrix, accuracy, balanced accuracy, precision, recall, specificity, NPV, F1, FPR, FNR, MCC. Computed for the final verdict, by decision path, by coverage, for the vote alone (ignoring overrides) and for each voter. |
| Ranking | ROC-AUC and average precision for the threshold-normalised combined score and the calibrated combined score |
| Calibration | Brier score, log loss, ECE and 10 reliability bins, for the calibrated combined probability and each calibrated voter |
| Agreement | `score_vote_agree` / `calibrated_vote_agree` rates |
| Reasons | Reason codes, including the primary reasons behind false positives and false negatives |
| Errors | The event ids in each error group |
| Performance | Client, server and transport latency; throughput; per-stage latency; retries and tokens; startup, load decomposition, memory |
| Blacklist | The working copy's build-up |

A metric that cannot be computed is `null`, with the reason beside it, never 0.
"""
S12_RUN = r'''
# ── Run Stage 9 ──────────────────────────────────────────────────────────────
if STEP and RUN is not None:
    METRICS, PREDICTIONS = evaluate_run(RUN, S, DATASET, BUNDLE, MAPPING)
    print(headline(METRICS))
'''

S13_MD = r"""
## Section 13 — Outputs  (Stage 10, D2_1i-16)

- `metrics.json`: the metrics dict exactly as Section 12 computed it.
- `metrics.md`: the same figures as readable tables. Nothing is recomputed in it, so the two files cannot disagree.
- `predictions.csv`: one row per dataset row, with the label, verdict, scores, reasons and outcome (TP/FP/TN/FN or `excluded:<reason>`).

`run_batch_pipeline` (after Stage 10) is Sections 4–13 in one call; it is what `python -m inference.batch` runs, and what a **resume** runs here.
"""
S13_RUN = r'''
# ── Run Stage 10 (or a whole resume) ─────────────────────────────────────────
from IPython.display import Markdown, display

if RUN_BATCH and RESUME_RUN_DIR:
    # Resume: Stages 1–10 in one call, with the run's own settings and bundle; only rows whose latest
    # answer was not a 200 are sent, by a new service start. Then re-evaluate for Section 14's views.
    SETTINGS.confirm_spend = CONFIRM_SPEND
    METRICS, RUN, PATHS = run_batch_pipeline(SETTINGS, resume_dir=RESUME_RUN_DIR)
    _, S, BUNDLE = open_run_folder(RESUME_RUN_DIR, confirm_spend=CONFIRM_SPEND)
    S = prepare_settings(S, need_dataset=True)
    DATASET, MAPPING = load_inputs(S)
    METRICS, PREDICTIONS = evaluate_run(RUN, S, DATASET, BUNDLE, MAPPING)
elif STEP and RUN is not None:
    PATHS = write_outputs(RUN, METRICS, PREDICTIONS)
if RUN_BATCH and RUN is not None:
    for _k, _v in PATHS.items():
        print(f"  {_k:16} {_v}")
    display(Markdown(Path(PATHS["metrics_md"]).read_text(encoding="utf-8").split("## Coverage")[0]))
'''

S14_MD = r"""
## Section 14 — Analysis

Notebook-only views of the run above. They read `METRICS` and `PREDICTIONS` and compute nothing new: every number shown is already in `metrics.json` / `predictions.csv`.
- **Predictions table**, filterable: for example, all false negatives.
- **Confusion matrices** for the final verdict and the vote alone.
- **Reliability** of the calibrated probability.
- **Drill-down:** the response and the full 45-key record for any `event_id`.
"""
S14_TABLES = r'''
# ── Predictions as a table (filter it as you like) ───────────────────────────
if RUN_BATCH and RUN is not None:
    import pandas as pd
    PRED_DF = pd.DataFrame(PREDICTIONS)
    display(PRED_DF["outcome"].value_counts().rename("rows").to_frame())
    display(PRED_DF[PRED_DF["outcome"].isin(["FN", "FP"])].head(25))
'''
S14_CONFUSION = r'''
# ── Confusion matrices: final verdict vs the vote alone ──────────────────────
if RUN_BATCH and RUN is not None and METRICS["classification"]["has_labels"]:
    for _name, _m in (("final verdict", METRICS["classification"]["final_verdict"]),
                      ("vote only", METRICS["classification"]["vote_only"])):
        _c = _m["confusion_matrix"]
        display(pd.DataFrame([[_c["tp"], _c["fn"]], [_c["fp"], _c["tn"]]],
                             index=["actual fraud", "actual benign"], columns=["predicted fraud", "predicted benign"])
                .style.set_caption(f"{_name}: accuracy {_m['accuracy']}, precision {_m['precision']}, "
                                   f"recall {_m['recall']}, F1 {_m['f1']}"))
'''
S14_RELIABILITY = r'''
# ── Reliability of the calibrated probability (well calibrated: the two columns agree) ──
if RUN_BATCH and RUN is not None:
    if METRICS["calibration"]["present"]:
        display(pd.DataFrame(METRICS["calibration"]["calibrated_combined_score"]["bins"]))
    else:
        print(f"No calibration metrics: {METRICS['calibration']['reason']}")
'''
S14_DRILL = r'''
# ── Drill-down: everything known about one message ───────────────────────────
def drill_down(event_id: str) -> None:
    """The client result (25-key response) and the service's full 45-key record for one event_id."""
    import json as _json
    _latest, _records, _ = collect(RUN)
    print("── client result ──")
    print(_json.dumps(_latest.get(str(event_id)), indent=2, default=str))
    print("── full record (service log) ──")
    print(_json.dumps(_records.get(str(event_id)), indent=2, default=str)[:6000])

if RUN_BATCH and RUN is not None and PREDICTIONS:
    drill_down(PREDICTIONS[0]["event_id"])          # change the id to inspect any message
'''

S15_MD = r"""
## Section 15 — Single Message

The same settings, bundle search, service and client as a batch, for one message (`RUN_SINGLE = True` in Block H).

**Where the message comes from** (`SINGLE_SOURCE`, D2_1i-22):
- **`"text"`**: `SINGLE_MESSAGE`, typed in Block H, with `SINGLE_SENDER`, `SINGLE_COUNTRY` and `SINGLE_LABEL`.
- **`"file"`**: `SINGLE_MESSAGE_FILE`, a `.csv`, `.json` or `.txt` file read by the **batch loader** (Section 7), so the column names and the label mapping are the batch's. The file must hold **exactly one** message. With more, the run stops before anything is sent or spent: the error gives the count and the settings that run the file as a batch. `.csv` / `.json` supply their own sender, country, id and label. A `.txt` file supplies the text, and Block H supplies the rest.

What happens next:
- A service is started for it, so loading takes roughly 10–30 s.
- The message is classified with live Claude extraction.
- Its full record is read from the service log, and the service is stopped.
- `response.json`, `record.json` and `source.json` (typed text, or the file's path, type and SHA-256) are written to `outputs/single_<timestamp>/`.

With `SINGLE_LABEL` set, the outcome (TP/FP/TN/FN) is printed beside the verdict. One message costs at most 3 Claude calls and needs `CONFIRM_SPEND = True`.

The module below is `inference/single.py` verbatim, without its command-line `__main__` block.
"""
S15_RUN = r'''
# ── Run a single message ─────────────────────────────────────────────────────
if RUN_SINGLE:
    _bad = check("SINGLE_SOURCE", SINGLE_SOURCE, SINGLE_SOURCES)        # D2_1i-21: every value listed
    assert not _bad, _bad[0]
    if SINGLE_SOURCE == "file":
        assert SINGLE_MESSAGE_FILE is not None, 'SINGLE_SOURCE = "file" needs SINGLE_MESSAGE_FILE'
        SINGLE = classify_single(SETTINGS, message_file=SINGLE_MESSAGE_FILE, sender=SINGLE_SENDER,
                                 country=SINGLE_COUNTRY, label=SINGLE_LABEL)
    else:                                                               # "text"
        SINGLE = classify_single(SETTINGS, message=SINGLE_MESSAGE, sender=SINGLE_SENDER,
                                 country=SINGLE_COUNTRY, label=SINGLE_LABEL)
    import json as _json
    print(_json.dumps(SINGLE["response"]["response"], indent=2, default=str))
    if SINGLE["outcome"]:
        print(f"outcome against the label: {SINGLE['outcome']}")
    print(f"written to {SINGLE['folder']}")
'''

CHANGELOG = r"""
## Change log

### 2026-12-03 — notebook created

- **Created with `tools/build_notebook.py`** from `inference/*.py`. *Why:* one place to understand, troubleshoot and analyse the pipeline, without a second copy of the code that could drift (D2_1i-17).
- **Mirrored cells are generated.** The code cells tagged `design2_1_source` are the modules verbatim, with two mechanical edits: imports between pipeline modules are removed, and `single.py`'s `__main__` block is removed. `tests/test_notebook_sync.py` enforces this. To change the code, edit the `.py` file and re-run `python tools/build_notebook.py`.
- **Not mirrored:** the runtime and the service. They run in their own process, started from this folder exactly as the command line starts them (D2_1i-02).

### 2026-12-03 — options, file inputs, the 23-key response, decision ids

- **Decision ids renamed** from `D2_1-nn` to `D2_1i-nn`. *Why:* the design 2_1 benchmark (`Design 2_1 Architecture_02DEC2026/`) uses `D2_1-nn` for different decisions.
- **The service response has 23 keys**, in the design 2_1 benchmark's order. It adds `calibrated_vote_agree` and `calibrated_risk_band`, and `calibration_label` is withheld with the vote. *Why:* one response contract for design 2_1. The metrics are unchanged, because they are computed from the full record.
- **Every fixed list of values is documented and enforced** (D2_1i-21): `inference/options.py` (Section 4) and the Section 2 comments; `tests/test_options.py` keeps them complete. `LLM_METHOD` is restricted to `"CLAUDE"` in this pipeline.
- **File inputs** (D2_1i-22): a batch reads a `.csv`, `.json` or `.txt` file (Section 7). A single message can be typed or read from one of those files (`SINGLE_SOURCE = "file"`), which must hold exactly one message.
- **Comments clarified:** `GATE_SCOPE` lists both values, `NULL_EXTRACTION` says what it switches off, and Block H says what it is for. Every `True`/`False` setting explains both values.

### 2026-12-05 — combination rules; GATE_SCOPE retired

- **The verdict now comes from one explicit table** of text verdict × link class (`design2_1/combination.py`, D2_1i-23 to D2_1i-27; spec: `docs/design2_1_inference_combination_rules.md`). *Why:* the Notion task "Combination rules (merge text verdict and URL verdict)" asked for the three rules to exist as a rule, not as a side effect of the override gate.
- **`GATE_SCOPE` removed** from Block D (D2_1i-24). *Why:* the table fixes what an unknown link does, so the setting had nothing left to choose.
- **The response has 25 keys** (`fired_rule`, `user_message` appended) and the record 45 (`fired_rule`, `rule_evidence`, `user_message` added, `gate_scope` removed). `metrics.json` and `metrics.md` count the rule behind each answer and behind each false positive and negative.
"""


def main() -> int:
    nb = build()
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    mirrored = sum(1 for c in nb["cells"] if c["metadata"].get("design2_1_source"))
    print(f"wrote {NOTEBOOK} — {len(nb['cells'])} cells, {mirrored} mirrored from inference/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
