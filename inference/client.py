"""
The HTTP client: one POST, or many concurrent POSTs, written down as they arrive (D2_1i-09).

Stage 7 of the process flow.

SINGLE: classify_one() posts one payload and returns one result.

BATCH: run_batch() starts CONCURRENCY threads. Each has its own keep-alive session and takes
the next payload from a shared list, so at most CONCURRENCY requests are in flight. There is no
batch endpoint: every message goes through the same per-message contract production uses.

ONE RESULT per answer (a line of results.jsonl):
    event_id      joins to the dataset row and to the service's record
    status        HTTP status (200, 503 extraction_unavailable, …), or null for a transport error
    response      the 25-key body on 200 (D2_1i-07, D2_1i-23), the error body otherwise
    error         "Timeout: …" / "ConnectionError: …" when there was no HTTP answer
    client_ms     the whole HTTP call as the client saw it (serialise, transport, service, parse)
    sent_at / answered_at   UTC ISO timestamps
    start_n       which service start answered it (a resumed run adds starts)

DURABILITY AND RESUME. Each result is appended to results.jsonl under a lock the moment it
arrives, and flushed, so a crash loses at most the requests that were in flight. A resumed run
reads the file back (latest_by_event), and sends again only the rows whose latest status is not
200 — 503s, transport errors, and rows never sent (pending_payloads).

The client's timeout (default 900 s) is far above the extractor's worst case inside the service
(~186 s: 3 attempts × 60 s + backoff), so the client never gives up on a request the service is
still working on.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import requests


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultWriter:
    """Thread-safe, line-buffered append to results.jsonl."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)

    def write(self, result: dict) -> None:
        line = json.dumps(result, default=str) + "\n"
        with self._lock:
            self._f.write(line)
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            self._f.close()


def classify_one(base_url: str, api_key: str, payload: dict, *, timeout_s: float = 900.0,
                 session: Optional[requests.Session] = None, start_n: int = 1) -> dict:
    """POST one payload to /classify. Never raises for HTTP or transport problems: they are results."""
    post = (session or requests).post
    sent_at = _now()
    t0 = time.perf_counter_ns()
    try:
        r = post(base_url + "/classify", json=payload, headers={"x-api-key": api_key}, timeout=timeout_s)
        status, error = r.status_code, None
        try:
            body = r.json()
        except ValueError:
            body, error = None, f"non-JSON body (HTTP {r.status_code})"
    except requests.RequestException as e:
        status, body, error = None, None, f"{type(e).__name__}: {e}"
    client_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
    return {"event_id": payload.get("event_id"), "status": status, "response": body, "error": error,
            "client_ms": client_ms, "sent_at": sent_at, "answered_at": _now(), "start_n": start_n}


def run_batch(base_url: str, api_key: str, payloads: list, *, concurrency: int, writer: ResultWriter,
              start_n: int = 1, timeout_s: float = 900.0, progress_every: int = 25,
              on_progress: Callable[[str], None] = print) -> dict:
    """
    POST every payload over `concurrency` connections; append each result to `writer`.
    Returns a summary of this start: counts by status, wall time, throughput.
    """
    next_index = iter(range(len(payloads)))
    take = threading.Lock()
    counts: dict = {}
    done = [0]
    count_lock = threading.Lock()
    t_start = time.perf_counter()

    def worker() -> None:
        with requests.Session() as session:
            while True:
                with take:
                    i = next(next_index, None)
                if i is None:
                    return
                result = classify_one(base_url, api_key, payloads[i], timeout_s=timeout_s,
                                      session=session, start_n=start_n)
                writer.write(result)
                with count_lock:
                    key = str(result["status"]) if result["status"] is not None else "transport_error"
                    counts[key] = counts.get(key, 0) + 1
                    done[0] += 1
                    n = done[0]
                if progress_every and (n % progress_every == 0 or n == len(payloads)):
                    rate = n / max(time.perf_counter() - t_start, 1e-9)
                    on_progress(f"  {n:,}/{len(payloads):,} answered  ({rate:.2f}/s)  {dict(sorted(counts.items()))}")

    threads = [threading.Thread(target=worker, daemon=True, name=f"client-{k}")
               for k in range(min(concurrency, max(len(payloads), 1)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_s = time.perf_counter() - t_start
    answered = done[0]
    return {"start_n": start_n, "sent": len(payloads), "answered": answered, "by_status": counts,
            "wall_s": round(wall_s, 3), "throughput_per_s": round(answered / wall_s, 4) if wall_s > 0 else None,
            "concurrency": concurrency}


def read_results(path: Path) -> list:
    """Every result line of results.jsonl, in the order written. A missing file is an empty list."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_by_event(results: list) -> dict:
    """event_id -> its LAST result (a resumed run's retry supersedes the earlier 503 or error)."""
    latest = {}
    for r in results:
        latest[str(r.get("event_id"))] = r
    return latest


def pending_payloads(payloads: list, latest: dict) -> list:
    """Payloads still to send on a resume: never sent, or whose latest status is not 200."""
    return [p for p in payloads if (latest.get(str(p["event_id"])) or {}).get("status") != 200]
