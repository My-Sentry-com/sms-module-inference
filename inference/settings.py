"""
PipelineSettings — every path and knob of the inference pipeline, in one validated object.

Stage 1 of the process flow. The command-line tools (batch.py, single.py) and the
notebook's Section 2 configuration cell all build one of these; nothing else in the
pipeline reads a setting from anywhere else.

PATH SETTINGS (D2_1i-01) — this folder is independent: it carries its own copy of all
code, but READS (never writes) files shared with the other designs. Each location is a
setting, so the folder can be pointed at data elsewhere without editing code:

    data_dir          reference data (whitelist, blacklist r1 or r0, brand map, curated domains,
                      SenderID denylist). Default: this folder (the repository root).
                      The service chdirs here, so relative reference paths resolve against it.
    url_verdict_dir   folder holding url_verdict_v2_1.py.            Default: data_dir.
    modules_dir       folder holding senderid_verdict.py and brand_matching.py.
                      Default: data_dir / "Additional Production Modules".
    *_path (5 files)  reference file names/paths. None = the runtime's default name.
    bundle_*          where the model bundle is found (D2_1i-04). Default search root: data_dir.
    output_root       where run folders are written. Default: this folder's outputs/.
    env_file          .env holding the extractor key. Default: this folder's .env.

The three folder settings reach the SERVICE subprocess as environment variables
(service_env() below), because a uvicorn worker cannot receive Python objects; the
runtime's design2_1/_paths.py reads them.

SETTINGS WITH A FIXED LIST OF VALUES (D2_1i-21) — llm_method,
extraction_failure_policy, and the dataset file type — are listed with EVERY accepted value and
its meaning in inference/options.py; validate() refuses anything else. Booleans have their True and
False meaning written beside the field below.

Relative paths given by the user are resolved against data_dir (reference files, bundle
search root) or the current directory (dataset, bundle path, output root) — see resolved().
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from inference.options import CHOICE_SETTINGS, DEFAULT_LLM_METHOD, DEFAULT_POLICY, FILE_TYPES, check

try:
    CODE_DIR = Path(__file__).resolve().parent.parent        # the repository root
except NameError:
    # In the notebook there is no __file__. The notebook lives in the repository root and
    # Jupyter starts its kernel in the notebook's folder, so the working directory is CODE_DIR.
    CODE_DIR = Path.cwd().resolve()

# Environment variables read by design2_1/_paths.py inside the service process (D2_1i-01).
ENV_DATA_DIR = "DESIGN2_1_DATA_DIR"
ENV_URL_VERDICT_DIR = "DESIGN2_1_URL_VERDICT_DIR"
ENV_MODULES_DIR = "DESIGN2_1_MODULES_DIR"
# The service's own API key variable (D2-15). Its value is random per service start (D2_1i-02).
SERVICE_KEY_ENV = "DESIGN2_1_SERVICE_API_KEY"

# The accepted values of llm_method and extraction_failure_policy are in
# inference/options.py (D2_1i-21), with what each one does.
# The runtime's extraction retry loop makes at most this many calls per message (design 1 #13).
EXTRACTION_ATTEMPTS_PER_MESSAGE = 3


@dataclass
class PipelineSettings:
    # ── Paths (D2_1i-01) ──────────────────────────────────────────────────────
    data_dir: Path = CODE_DIR                           # reference data, modules and the bundle live here
    url_verdict_dir: Optional[Path] = None              # None -> data_dir
    modules_dir: Optional[Path] = None                  # None -> data_dir / "Additional Production Modules"
    output_root: Path = CODE_DIR / "outputs"
    env_file: Path = CODE_DIR / ".env"                  # repository root (gitignored)
    # Reference files. None = the runtime's default name (Whitelist_v1.4.json, blacklist_v1.1_r1.json —
    # or blacklist_v1.1_r0.json when r1 is not in data_dir —
    # brand_canonical_map_v12.json, curated_legitimate_domains_v14.json, SenderID_Database_full.json).
    whitelist_path: Optional[str] = None
    blacklist_path: Optional[str] = None
    brand_canonical_map_path: Optional[str] = None
    curated_domains_path: Optional[str] = None
    senderid_db_path: Optional[str] = None

    # ── Bundle (D2_1i-04, D2_1i-05) ────────────────────────────────────────────
    bundle_path: Optional[Path] = None                  # set -> used as-is, no search
    bundle_search_root: Optional[Path] = None           # None -> data_dir (searched recursively)
    bundle_glob: str = "output_5_direct_inference_bundle*.pkl"
    bundle_dataset_prefix: Optional[str] = None         # e.g. "hybrid": keep stamps "hybrid_*"
    bundle_run_stamp: Optional[str] = None              # e.g. "hybrid_claude-opus-4-6_02DEC2026"
    # True  -> refuse a bundle without calibrators (a v2 bundle).   False -> accept it; calibrated fields null.
    require_calibrators: bool = True
    # True  -> refuse calibrators whose manifest/bundle records a different extractor model than claude_model.
    # False -> accept them (calibrated values may then be wrong for this extractor). Smoke tests only.
    require_extractor_match: bool = True

    # ── Extractor (D2_1i-05, live calls) ──────────────────────────────────────
    llm_method: str = DEFAULT_LLM_METHOD                # options.LLM_METHODS: "CLAUDE" only in this pipeline
    claude_model: str = "claude-opus-4-6"               # free text; must be the bundle's extractor model
    extractor_key_env: str = "ANTHROPIC_API_KEY"        # read from the environment or env_file
    # False -> every message is sent to Claude (every real run).
    # True  -> NO Claude call, no key needed: every message gets the extractor's failure result
    #          (error "NULL_EXTRACTION_MODE"), the voters score 0, only overrides can decide.
    #          Tests of the plumbing only; the metrics describe nothing about the model.
    null_extraction: bool = False

    # ── Dataset (D2_1i-12) ────────────────────────────────────────────────────
    dataset_path: Optional[Path] = None                 # required for batch; .csv | .json | .txt (options.FILE_TYPES)
    sender_column: str = "sender"
    message_column: str = "message"
    country_column: str = "receiverISOCountryCode"
    id_column: str = "dataset_row_id"                   # absent -> 1-based row number
    label_column: str = "label"                         # absent -> predictions only, no classification metrics
    # A .txt dataset carries the message text only; these fill sender / country for every line.
    # None -> sent as null (the runtime treats a missing sender / country as missing, D-22).
    txt_sender: Optional[str] = None
    txt_country: Optional[str] = None

    # ── Labels (D2_1i-13) — see inference/labels.py for the full rules ────────
    # Fraud is the POSITIVE class. Matching is case-insensitive and ignores surrounding spaces.
    fraud_labels: tuple = ("SPAM", "fraud", "1")
    benign_labels: tuple = ("HAM", "benign", "0")

    # ── Batch (D2_1i-09) ──────────────────────────────────────────────────────
    concurrency: int = 4                                # concurrent connections to the service
    max_messages: Optional[int] = None                  # first N rows only
    # False -> Stage 4 prints the worst-case Claude calls and STOPS.  True -> the run proceeds.
    confirm_spend: bool = False
    request_timeout_s: float = 900.0                    # far above the extractor's ~186 s worst case
    progress_every: int = 25                            # progress line every N answers

    # ── Service (D2_1i-02, D2_1i-06, D2_1i-11) ──────────────────────────────────
    extraction_failure_policy: str = DEFAULT_POLICY     # options.POLICIES (4 values)
    threadpool_size: int = 40
    service_start_timeout_s: float = 600.0

    # Not a setting: filled by resolved(), recorded in run_config.json.
    notes: dict = field(default_factory=dict)

    # ── Derived values ───────────────────────────────────────────────────────
    def resolved(self) -> "PipelineSettings":
        """
        A copy with every default filled in and every path absolute:
          * data_dir, output_root, env_file, dataset_path, bundle_path: against the working directory;
          * url_verdict_dir, modules_dir, bundle_search_root: default from data_dir, else as given;
          * the five reference paths stay as given (the service resolves them against data_dir).
        """
        s = dataclasses.replace(self)
        s.data_dir = Path(s.data_dir).expanduser().resolve()
        s.url_verdict_dir = Path(s.url_verdict_dir or s.data_dir).expanduser().resolve()
        s.modules_dir = Path(s.modules_dir or (s.data_dir / "Additional Production Modules")).expanduser().resolve()
        s.output_root = Path(s.output_root).expanduser().resolve()
        s.env_file = Path(s.env_file).expanduser().resolve()
        root = s.bundle_search_root or s.data_dir
        root = Path(root).expanduser()
        s.bundle_search_root = (root if root.is_absolute() else s.data_dir / root).resolve()
        if s.bundle_path is not None:
            s.bundle_path = Path(s.bundle_path).expanduser().resolve()
        if s.dataset_path is not None:
            s.dataset_path = Path(s.dataset_path).expanduser().resolve()
        s.fraud_labels = tuple(str(v) for v in s.fraud_labels)
        s.benign_labels = tuple(str(v) for v in s.benign_labels)
        return s

    def validate(self, *, need_dataset: bool) -> None:
        """Refuse anything that would make the run wrong or unsafe. Call on a resolved() copy."""
        problems = []
        for name, options in CHOICE_SETTINGS.items():       # D2_1i-21: every value from options.py
            problems += check(name, getattr(self, name), options)
        if self.concurrency < 1:
            problems.append("concurrency must be at least 1")
        if self.max_messages is not None and self.max_messages < 1:
            problems.append("max_messages must be at least 1, or None")
        if self.request_timeout_s <= 0 or self.service_start_timeout_s <= 0:
            problems.append("timeouts must be positive")
        for name in ("data_dir", "url_verdict_dir", "modules_dir"):
            if not Path(getattr(self, name)).is_dir():
                problems.append(f"{name} is not a folder: {getattr(self, name)}")
        if not (Path(self.url_verdict_dir) / "url_verdict_v2_1.py").exists():
            problems.append(f"url_verdict_v2_1.py not found in url_verdict_dir {self.url_verdict_dir}")
        if not (Path(self.modules_dir) / "senderid_verdict.py").exists():
            problems.append(f"senderid_verdict.py not found in modules_dir {self.modules_dir}")
        if self.bundle_path is not None and not Path(self.bundle_path).is_file():
            problems.append(f"bundle_path does not exist: {self.bundle_path}")
        if need_dataset:
            if self.dataset_path is None:
                problems.append("dataset_path is required for a batch run")
            elif not Path(self.dataset_path).is_file():
                problems.append(f"dataset_path does not exist: {self.dataset_path}")
            else:
                problems += check("dataset_path's file type", Path(self.dataset_path).suffix.lower(), FILE_TYPES)
        if problems:
            raise ValueError("invalid settings:\n  - " + "\n  - ".join(problems))

    def service_env(self) -> dict:
        """The path settings as the environment variables design2_1/_paths.py reads (D2_1i-01)."""
        return {ENV_DATA_DIR: str(self.data_dir), ENV_URL_VERDICT_DIR: str(self.url_verdict_dir),
                ENV_MODULES_DIR: str(self.modules_dir)}

    def reference_paths(self) -> dict:
        """The reference-file overrides to hand to the service (only those that are set)."""
        names = ("whitelist_path", "blacklist_path", "brand_canonical_map_path",
                 "curated_domains_path", "senderid_db_path")
        return {n: str(getattr(self, n)) for n in names if getattr(self, n) is not None}

    def to_manifest(self) -> dict:
        """JSON-safe snapshot for run_config.json / metrics.json. Names key variables, never values."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = str(v) if isinstance(v, Path) else (list(v) if isinstance(v, tuple) else v)
        return out

    @classmethod
    def from_manifest(cls, data: dict) -> "PipelineSettings":
        """
        Rebuild settings from run_config.json (used by --resume). Unknown keys are ignored,
        except a retired setting: a run started under gate_scope ran with the override gate,
        not the combination table (D2_1i-24), so resuming it would mix two rule sets.
        """
        if "gate_scope" in data:
            raise ValueError(
                "this run was started before gate_scope was retired (D2_1i-24): its answers came "
                "from URL Hard Override #1, not the combination table, and resuming it would mix "
                "the two. Start a new run instead.")
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        for k in ("fraud_labels", "benign_labels"):
            if k in kwargs:
                kwargs[k] = tuple(kwargs[k])
        return cls(**kwargs)


def dumps(obj) -> str:
    """JSON with Paths and other objects stringified — for files the pipeline writes."""
    return json.dumps(obj, indent=2, sort_keys=True, default=str)
