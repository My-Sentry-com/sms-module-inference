"""
service — Design 2's HTTP service around the design2_1 runtime, as used by the
design2_1_inference pipeline.

Specification: `design2_1_inference/docs/design2_1_inference_*.md` (D2_1i-nn), on top of
`Design 2 Architecture_25OCT2026/design2_service_*.md` (D2-nn) and design 1 (D-nn).

    settings.py      ServiceSettings: every knob, validated, passed to workers as JSON
    placeholders.py  every provisional service value, in one place (as design 1's D-18)
    contract.py      45-key record -> the 25-key response (D2-16, D2_1i-07, D2_1i-23), and the policies
                     (D2-18 plus fail_closed_vote, D2_1i-06)
    metrics.py       Prometheus metrics, multiprocess-aware (D2-11, D2-12)
    logline.py       one structured JSON line per request, content-free by default (D2-11)
    app.py           FastAPI app: bind first, load in the background (D2-02)
    __main__.py      `python -m service ...` — runs uvicorn

This package imports the design2_1 runtime and never the measurement harness.
"""

__version__ = "2.1"
