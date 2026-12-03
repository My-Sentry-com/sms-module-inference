"""
Batch inference from the command line: classify every message of a .csv / .json / .txt file
(inference/options.py FILE_TYPES, D2_1i-22), evaluate, write the run folder.

    cd BR_SMS_Design2_Inference                                          # the repository root
    python -m inference.batch --dataset labelled.csv                     # prints the spend, stops (exit 2)
    python -m inference.batch --dataset labelled.csv --confirm-spend     # runs
    python -m inference.batch --resume outputs/<run_id> --confirm-spend  # sends only unanswered rows

Every flag sets the PipelineSettings field of the same name (inference/settings.py documents each).
Without --bundle, the bundle is SEARCHED for (under the repository root by default) and exactly one
calibrated match is required (D2_1i-04); today that is output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl.
With a bundle that has no calibrators (v2), both requirements must be switched off explicitly:
    --bundle path/to/output_5_direct_inference_bundle.pkl --no-require-calibrators --no-require-extractor-match

Exit codes: 0 done · 2 spend not confirmed · 1 any other failure (the message says why).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    _CODE_DIR = Path(__file__).resolve().parent.parent
    if str(_CODE_DIR) not in sys.path:                       # `python inference/batch.py` from anywhere
        sys.path.insert(0, str(_CODE_DIR))
except NameError:
    pass

from inference.settings import PipelineSettings  # noqa: E402
from inference.options import FILE_TYPES, GATE_SCOPES, POLICIES, describe  # noqa: E402
from inference.pipeline import SpendNotConfirmed, run_batch_pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Design 2_1 batch inference and evaluation")
    g = p.add_argument_group("dataset (D2_1i-12, D2_1i-13)")
    g.add_argument("--dataset", type=Path,
                   help=f"file to classify, {describe(FILE_TYPES)} (required unless --resume)")
    g.add_argument("--sender-column"); g.add_argument("--message-column"); g.add_argument("--country-column")
    g.add_argument("--id-column"); g.add_argument("--label-column")
    g.add_argument("--fraud-labels", help="comma-separated, e.g. SPAM,fraud,1")
    g.add_argument("--benign-labels", help="comma-separated, e.g. HAM,benign,0")
    g.add_argument("--max-messages", type=int)
    g.add_argument("--txt-sender", help=".txt dataset only: the sender for every line")
    g.add_argument("--txt-country", help=".txt dataset only: the receiver country for every line")
    g = p.add_argument_group("bundle (D2_1i-04, D2_1i-05)")
    g.add_argument("--bundle", type=Path, help="explicit bundle .pkl; skips the search")
    g.add_argument("--bundle-search-root", type=Path); g.add_argument("--bundle-glob")
    g.add_argument("--bundle-dataset-prefix"); g.add_argument("--bundle-run-stamp")
    g.add_argument("--no-require-calibrators", action="store_true")
    g.add_argument("--no-require-extractor-match", action="store_true")
    g = p.add_argument_group("paths (D2_1i-01)")
    g.add_argument("--data-dir", type=Path); g.add_argument("--url-verdict-dir", type=Path)
    g.add_argument("--modules-dir", type=Path); g.add_argument("--output-root", type=Path)
    g.add_argument("--env-file", type=Path)
    g = p.add_argument_group("run (D2_1i-09)")
    g.add_argument("--concurrency", type=int); g.add_argument("--request-timeout-s", type=float)
    g.add_argument("--policy", dest="extraction_failure_policy", choices=list(POLICIES),
                   help="inference/options.py POLICIES explains each (default fail_closed_vote)")
    g.add_argument("--gate-scope", choices=list(GATE_SCOPES),
                   help="inference/options.py GATE_SCOPES explains each (default non_whitelisted)")
    g.add_argument("--claude-model"); g.add_argument("--confirm-spend", action="store_true")
    g.add_argument("--null-extraction", action="store_true", help="tests only: no extractor calls")
    g.add_argument("--resume", type=Path, help="an existing run folder: send only unanswered rows")
    return p


def settings_from_args(a: argparse.Namespace) -> PipelineSettings:
    s = PipelineSettings()
    simple = {"dataset": "dataset_path", "sender_column": "sender_column", "message_column": "message_column",
              "country_column": "country_column", "id_column": "id_column", "label_column": "label_column",
              "max_messages": "max_messages", "bundle": "bundle_path", "bundle_search_root": "bundle_search_root",
              "bundle_glob": "bundle_glob", "bundle_dataset_prefix": "bundle_dataset_prefix",
              "bundle_run_stamp": "bundle_run_stamp", "data_dir": "data_dir", "url_verdict_dir": "url_verdict_dir",
              "modules_dir": "modules_dir", "output_root": "output_root", "env_file": "env_file",
              "concurrency": "concurrency", "request_timeout_s": "request_timeout_s",
              "extraction_failure_policy": "extraction_failure_policy", "claude_model": "claude_model",
              "gate_scope": "gate_scope", "txt_sender": "txt_sender", "txt_country": "txt_country"}
    for arg, field_name in simple.items():
        value = getattr(a, arg, None)
        if value is not None:
            setattr(s, field_name, value)
    if a.fraud_labels:
        s.fraud_labels = tuple(v.strip() for v in a.fraud_labels.split(",") if v.strip())
    if a.benign_labels:
        s.benign_labels = tuple(v.strip() for v in a.benign_labels.split(",") if v.strip())
    s.require_calibrators = not a.no_require_calibrators
    s.require_extractor_match = not a.no_require_extractor_match
    s.confirm_spend = a.confirm_spend
    s.null_extraction = a.null_extraction
    return s


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.resume is None and a.dataset is None:
        build_parser().error("--dataset is required (or --resume an existing run)")
    try:
        run_batch_pipeline(settings_from_args(a), resume_dir=a.resume)
    except SpendNotConfirmed:
        print("Nothing was sent. Re-run with --confirm-spend to proceed.")
        return 2
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
