"""
Read ONE secret from a .env file into the environment, without ever revealing it (D2_1i-20).

The extractor key (ANTHROPIC_API_KEY for Claude) is needed by the SERVICE process,
which inherits the pipeline's environment. If the variable is already set, nothing is
read. Otherwise the named variable — and only that one — is copied from the file.

The value is never printed, logged, returned or written anywhere: callers learn only
whether it is available. run_config.json and metrics.json name the variable, never
its value.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env_key(env_file: Path, name: str) -> bool:
    """
    Make `name` available in os.environ. Returns True if it is (already, or now from
    `env_file`), False if it is set nowhere. Accepts `NAME=value`, `export NAME=value`,
    and values wrapped in matching single or double quotes. Comments (#) and blank lines
    are skipped. Other variables in the file are ignored.
    """
    if os.environ.get(name):
        return True
    env_file = Path(env_file)
    if not env_file.exists():
        return False
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() != name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if value:
            os.environ[name] = value
            return True
    return False
