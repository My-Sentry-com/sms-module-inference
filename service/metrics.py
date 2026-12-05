"""
Prometheus metrics (D2-11) and the invocation heartbeat (D2-12).

`prometheus_client` keeps metric values per process. With more than one uvicorn
worker, `/metrics` would return whichever worker answered the scrape, so the
heartbeat would undercount and jump between scrapes. When the environment
variable PROMETHEUS_MULTIPROC_DIR is set (`__main__` sets it whenever
workers > 1), every worker writes its values to that directory and `/metrics`
aggregates them all.

The variable must be set before this module is imported, which is why
`__main__` sets it before uvicorn spawns any worker.
"""

from __future__ import annotations

import os

from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram,
                               generate_latest, multiprocess)
from prometheus_client import REGISTRY as _DEFAULT_REGISTRY

MULTIPROCESS = bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR"))

# Seconds; spans a sub-millisecond deterministic stage to a retried vendor call (D2-06).
_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1,
            0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)

HEARTBEAT = Counter("sms_classify_invocations",
                    "Every /classify invocation, whatever its outcome (D2-12). Content-free.")
RESPONSES = Counter("sms_classify_responses", "/classify responses by HTTP status.", ["status"])
DECISION_PATH = Counter("sms_decision_path", "Routing split by decision_path (D2-16).", ["decision_path"])
COVERAGE = Counter("sms_coverage", "Responses by coverage (D2-16).", ["coverage"])
OVERRIDE_ARM = Counter("sms_override_arm_fires", "Override arm fires (internal arm names).", ["arm"])
FIRED_RULE = Counter("sms_combination_rule_fires",
                     "Which combination rule decided each answered message (D2_1i-23).", ["rule"])
STAGE_SECONDS = Histogram("sms_stage_seconds", "Classifier stage timings (design 1 stages plus "
                          "blacklist_lock_wait).", ["stage"], buckets=_BUCKETS)
SERVER_INTERNAL_SECONDS = Histogram("sms_server_internal_seconds",
                                    "Design 1's `total`: guard to record assembly (D2-05).",
                                    buckets=_BUCKETS)
STARTUP_TO_READY = Gauge("sms_startup_to_ready_seconds",
                         "Process start to ready, as measured inside the process (D2-04).",
                         multiprocess_mode="max")
LOAD_STAGE_SECONDS = Gauge("sms_load_stage_seconds", "Per-set load decomposition (D-14).",
                           ["set", "stage"], multiprocess_mode="max")


def observe_record_timings(timing_ns: dict) -> None:
    for stage, ns in timing_ns.items():
        if ns is None:
            continue
        if stage == "total":
            SERVER_INTERNAL_SECONDS.observe(ns / 1e9)
        else:
            STAGE_SECONDS.labels(stage=stage).observe(ns / 1e9)


def set_load_timings(load_timings_ns: dict) -> None:
    for set_name, stages in (load_timings_ns.get("reference_data") or {}).items():
        for stage, ns in (stages or {}).items():
            if ns is not None:
                LOAD_STAGE_SECONDS.labels(set=set_name, stage=stage).set(ns / 1e9)
    for stage, ns in (load_timings_ns.get("bundle") or {}).items():
        if ns is not None:
            LOAD_STAGE_SECONDS.labels(set="bundle", stage=stage).set(ns / 1e9)


def render() -> tuple[bytes, str]:
    if MULTIPROCESS:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(_DEFAULT_REGISTRY), CONTENT_TYPE_LATEST
