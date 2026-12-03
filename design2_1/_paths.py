"""
Make the shared, as-built modules importable without moving, copying or modifying them.

design2_1_inference is an independent folder (D2_1i-01): it carries its own copy of
all code, but three things are SHARED with the other designs and are only READ:

    DATA_DIR         the reference data (whitelist, blacklist r1 or r0, brand map, curated
                     domains, SenderID denylist) and, by default, the bundles. The
                     runtime's file paths are relative (the training notebook's
                     Path(".") convention), so the service chdirs here before loading.
    URL_VERDICT_DIR  holds url_verdict_v2_1.py — used byte-for-byte unchanged (D-05).
    MODULES_DIR      holds senderid_verdict.py and brand_matching.py (D-05, D-06).

Each is a SETTING. Resolution order, for each one:
    1. the environment variable below, if set (the pipeline sets all three for the
       service subprocess, because a uvicorn worker cannot receive Python objects);
    2. otherwise the default: DATA_DIR = this repository's root folder (CODE_DIR),
       URL_VERDICT_DIR = DATA_DIR, MODULES_DIR = DATA_DIR / "Additional Production Modules".

To point the folder at data elsewhere, set the variables (or the pipeline's
DATA_DIR / URL_VERDICT_DIR / MODULES_DIR settings, which set them). No code changes.

Default layout (paths resolved from this file, so the working directory does not matter):

    BR_SMS_Design2_Inference/                   <- CODE_DIR = DATA_DIR (default): reference data, bundle
        url_verdict_v2_1.py                     <- URL_VERDICT_DIR (default)
        Additional Production Modules/          <- MODULES_DIR (default)
        design2_1/                              <- DESIGN2_1_DIR: this package
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_DATA_DIR = "DESIGN2_1_DATA_DIR"
ENV_URL_VERDICT_DIR = "DESIGN2_1_URL_VERDICT_DIR"
ENV_MODULES_DIR = "DESIGN2_1_MODULES_DIR"

DESIGN2_1_DIR = Path(__file__).resolve().parent
CODE_DIR = DESIGN2_1_DIR.parent


def _dir_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


DEPLOYMENT_DIR = _dir_from_env(ENV_DATA_DIR, CODE_DIR)                 # DATA_DIR (name kept for callers)
URL_VERDICT_DIR = _dir_from_env(ENV_URL_VERDICT_DIR, DEPLOYMENT_DIR)
MODULES_DIR = _dir_from_env(ENV_MODULES_DIR, DEPLOYMENT_DIR / "Additional Production Modules")

for _p in (URL_VERDICT_DIR, MODULES_DIR):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
