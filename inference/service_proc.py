"""
Start, watch and stop the service as a separate process (D2_1i-02). Stages 6 and 8.

The pipeline is a CLIENT. It launches `python -m service` from this folder, exactly as an
operator would, waits until the service says it is ready, and stops it with SIGTERM. It never
imports the runtime or the service: the settings travel as JSON (`--settings-json`), which the
service validates itself, so a bad setting fails in the service with the service's own message.

What each start gets (all inside the run folder's service/start_<n>/):
    logs/requests_<pid>.jsonl     the ready event (load timings, memory, versions), one line per
                                  request with the full 43-key record (full_trace_log, D2_1i-08),
                                  and the shutdown event
    dumps/blacklist_mutations_<pid>.json   the working copy's mutations + memory at shutdown (D2_1i-10)
    service_stdout.txt / service_stderr.txt
    readyz.json                   the /readyz reply: model_version, calibration_version, extractor
    prometheus.txt                one /metrics scrape, taken just before stopping

Secrets: the service's API key and the extractor key are passed in the subprocess ENVIRONMENT
only; neither is written to any of these files (D2_1i-20).

READY means the ready event is in the log: the background load finished, the bundle and its
calibrators passed every check. A service that fails its load exits non-zero; start() then
raises with the tail of the service's stderr, which says why (for example, "bundle calibrators
were fitted with extractor model …").
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

from inference.settings import CODE_DIR


def free_port() -> int:
    """A port the OS says is free right now, on loopback only."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def service_settings_dict(settings, bundle_path: str, *, port: int, log_dir: Path, dump_dir: Path) -> dict:
    """
    The service's settings (service/settings.py ServiceSettings fields) for one start.
    Fixed choices: loopback only, one worker (D2_1i-11), full records in the log (D2_1i-08),
    the blacklist lock on (D2-08), mutations dumped at shutdown (D2_1i-10).
    """
    return {
        "gate_scope": settings.gate_scope,
        "llm_method": None if settings.null_extraction else settings.llm_method,
        "null_extraction": settings.null_extraction,
        "bundle_path": str(bundle_path),
        "require_calibrators": settings.require_calibrators,
        "require_extractor_match": settings.require_extractor_match,
        "claude_model": settings.claude_model,
        **settings.reference_paths(),
        "host": "127.0.0.1",
        "port": port,
        "workers": 1,
        "threadpool_size": settings.threadpool_size,
        "extraction_failure_policy": settings.extraction_failure_policy,
        "blacklist_lock": True,
        "api_key_env": "DESIGN2_1_SERVICE_API_KEY",
        "log_dir": str(log_dir),
        "full_trace_log": True,
        "mutation_dump_dir": str(dump_dir),
    }


class ServiceProcess:
    def __init__(self, service_settings: dict, work_dir: Path, env: dict):
        """
        service_settings: from service_settings_dict(). env: extra environment for the subprocess —
        the path variables (settings.service_env()), the service key and, if needed, the extractor key.
        """
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.settings = dict(service_settings)
        self.log_dir = Path(self.settings["log_dir"])
        self.dump_dir = Path(self.settings["mutation_dump_dir"])
        self.env = {**os.environ, **env}
        self.env.pop("PROMETHEUS_MULTIPROC_DIR", None)        # one worker: per-process metrics are complete
        self.proc: Optional[subprocess.Popen] = None
        self.base_url = f"http://127.0.0.1:{self.settings['port']}"

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self, timeout_s: float = 600.0) -> dict:
        """Launch, then wait for the ready event. Returns startup-to-ready as seen from outside."""
        self._out = open(self.work_dir / "service_stdout.txt", "w")
        self._err = open(self.work_dir / "service_stderr.txt", "w")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "service", "--settings-json", json.dumps(self.settings)],
            cwd=str(CODE_DIR), env=self.env, stdout=self._out, stderr=self._err)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the service exited with code {self.proc.returncode} before it was ready. "
                                   f"Its error output ends with:\n{self.stderr_tail()}")
            if time.perf_counter() - t0 > timeout_s:
                self.stop()
                raise RuntimeError(f"the service was not ready after {timeout_s:.0f} s:\n{self.stderr_tail()}")
            if self.ready_events():
                return {"startup_to_ready_s_outside": round(time.perf_counter() - t0, 3)}
            time.sleep(0.05)

    def stop(self, timeout_s: float = 300.0) -> Optional[int]:
        """SIGTERM, then wait: uvicorn drains in-flight requests, the shutdown hook dumps the blacklist."""
        try:
            if self.proc is None or self.proc.poll() is not None:
                return None if self.proc is None else self.proc.returncode
            self.proc.send_signal(signal.SIGTERM)
            try:
                return self.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                return self.proc.wait()
        finally:
            for f in (getattr(self, "_out", None), getattr(self, "_err", None)):
                if f is not None and not f.closed:
                    f.close()

    # ── talking to it ────────────────────────────────────────────────────────
    def readyz(self, api_key: str) -> dict:
        r = requests.get(self.base_url + "/readyz", headers={"x-api-key": api_key}, timeout=60)
        return {"status": r.status_code, **(r.json() if r.content else {})}

    def metrics_text(self) -> str:
        return requests.get(self.base_url + "/metrics", timeout=60).text

    # ── reading what it wrote ────────────────────────────────────────────────
    def log_lines(self) -> list:
        return read_log_lines(self.log_dir)

    def ready_events(self) -> list:
        return [ln for ln in self.log_lines() if ln.get("event") == "ready"]

    def stderr_tail(self, n: int = 40) -> str:
        p = self.work_dir / "service_stderr.txt"
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else ""


def read_log_lines(log_dir: Path) -> list:
    """Every JSON line of every requests_<pid>.jsonl in a log folder, in file order."""
    out = []
    for p in sorted(Path(log_dir).glob("requests_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def read_dumps(dump_dir: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(Path(dump_dir).glob("blacklist_mutations_*.json"))]


def metric_total(text: str, name: str) -> Optional[float]:
    """Sum of every sample of one metric (all label sets) in a Prometheus text exposition."""
    total, found = 0.0, False
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        head, _, value = line.rpartition(" ")
        if head.split("{", 1)[0] == name:
            total += float(value)
            found = True
    return total if found else None
