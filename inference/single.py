"""
Single-message inference from the command line (or from Python via classify_single()).

    cd BR_SMS_Design2_Inference                    # the repository root
    python -m inference.single --message "WINNER!! Claim at http://…" --sender "+15555550100" --country US
    python -m inference.single --message "…" --label SPAM                       # also prints TP/FP/TN/FN
    python -m inference.single --message "…" --url http://127.0.0.1:8000 --service-key-env MY_KEY_VAR
    python -m inference.single --message-file one_message.json --confirm-spend      # read it from a file

WHERE THE MESSAGE COMES FROM (D2_1i-22) — exactly one of (options.SINGLE_SOURCES):
  * text: --message (notebook: SINGLE_SOURCE = "text", SINGLE_MESSAGE), with --sender / --country /
    --label (SINGLE_SENDER / SINGLE_COUNTRY / SINGLE_LABEL).
  * file: --message-file (notebook: SINGLE_SOURCE = "file", SINGLE_MESSAGE_FILE): a .csv, .json or
    .txt file read by the SAME loader as a batch dataset (inference/dataset.py), so the column
    names and label mapping are the batch's. The file must hold EXACTLY ONE message:
      - none            -> stops: "holds no message";
      - more than one   -> stops with TooManyMessages, naming the count and how to run the file
                           as a batch instead (nothing is sent, nothing is spent);
      - .csv / .json    -> sender, country, id and label come from the file; --sender / --country
                           are not used (a note says so). --label is used only when the file has no
                           label (no label column/key, or an empty value);
      - .txt            -> the file is the message text; --sender / --country / --label fill the rest,
                           and its event_id is "single-<timestamp>" as for typed text.

Two modes:
  * no --url: choose the bundle (D2_1i-04), start a service (it loads everything: roughly 10–30 s), classify,
    read the message's full 43-key record from the service log, stop the service. Writes
    outputs/single_<run_id>/response.json and record.json, and the service's own folder.
  * --url: post to a service that is already running (start one with `python -m service …` for
    repeated single calls). Its key is read from the environment variable named by --service-key-env.
    The full record stays in that service's log; only response.json is written.

The single-message path uses the same settings, bundle search, service and client code as a batch.
No metrics are computed for one message; with --label its outcome is printed beside the verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    _CODE_DIR = Path(__file__).resolve().parent.parent
    if str(_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(_CODE_DIR))
except NameError:
    pass

from inference.settings import PipelineSettings, dumps  # noqa: E402
from inference.labels import LabelMapping, verdict_to_int  # noqa: E402
from inference.client import classify_one  # noqa: E402
from inference.service_proc import read_log_lines  # noqa: E402
from inference.dataset import load_dataset  # noqa: E402
from inference.options import FILE_TYPES, SINGLE_SOURCES  # noqa: E402
from inference.pipeline import RunFolder, SpendNotConfirmed, choose_bundle, prepare_settings, require_confirmation, spend_estimate, start_service, stop_service  # noqa: E402


class TooManyMessages(ValueError):
    """The single-message file holds more than one message (D2_1i-22): run it as a batch instead."""


def read_single_file(settings: PipelineSettings, path, *, sender: Optional[str] = None,
                     country: Optional[str] = None, label: Optional[str] = None,
                     log=print) -> tuple[dict, Optional[str], dict]:
    """
    Read the ONE message in a .csv / .json / .txt file with the batch loader (D2_1i-22).
    Returns (payload without event_id for .txt, raw label or None, source description).
    MAX_MESSAGES is ignored here: the file itself must hold exactly one message.
    """
    path = Path(path).expanduser().resolve()
    s = settings.resolved()
    mapping = LabelMapping(fraud_labels=tuple(s.fraud_labels), benign_labels=tuple(s.benign_labels))
    ds = load_dataset(s, mapping, path=path, txt_sender=sender, txt_country=country, apply_max_messages=False)
    n = ds.n_rows_in_file
    if n == 0:
        raise ValueError(f"{path.name} holds no message; single-message mode needs exactly one")
    if n > 1:
        raise TooManyMessages(
            f"{path.name} holds {n:,} messages; single-message mode classifies exactly ONE. "
            f"To classify all {n:,}, use batch mode instead — in the notebook set RUN_SINGLE = False, "
            f"RUN_BATCH = True and DATASET_PATH = Path({str(path)!r}); from the command line run "
            f"`python -m inference.batch --dataset \"{path}\"` (add --confirm-spend after checking the spend). "
            f"Nothing was sent.")
    payload = dict(ds.payloads[0])
    if ds.file_type == ".txt":
        payload.pop("event_id")                        # a line number is not a useful id for one message
    elif sender is not None or country is not None:
        log(f"Note: SINGLE_SENDER / SINGLE_COUNTRY (--sender / --country) are not used: "
            f"{path.name} carries its own sender and country.")
    file_label = ds.labels[ds.payloads[0]["event_id"]]["raw"] if ds.has_labels else None
    if file_label is not None and str(file_label).strip():      # the file's own label wins
        raw_label, label_from = file_label, "file"
    elif label is not None:                                      # else SINGLE_LABEL / --label
        raw_label, label_from = label, "argument"
    else:
        raw_label, label_from = None, None
    source = {"kind": "file", "path": str(path), "file_type": ds.file_type, "sha256": ds.sha256,
              "label_from": label_from}
    return payload, raw_label, source


def classify_single(settings: PipelineSettings, *, message: Optional[str] = None, sender: Optional[str] = None,
                    country: Optional[str] = None, event_id: Optional[str] = None, label: Optional[str] = None,
                    url: Optional[str] = None, service_key_env: Optional[str] = None,
                    message_file=None, log=print) -> dict:
    """
    Classify one message; returns {response, record, outcome, folder, source}.
    Give EITHER `message` (typed text) OR `message_file` (a .csv / .json / .txt holding exactly
    one message, see read_single_file). Giving both, or neither, is refused.
    """
    if (message is None) == (message_file is None):
        raise ValueError("give exactly one of message (typed text) or message_file (SINGLE_SOURCE "
                         f"must be one of {tuple(SINGLE_SOURCES)})")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if message_file is not None:
        payload, label, source = read_single_file(settings, message_file, sender=sender, country=country,
                                                  label=label, log=log)
        payload["event_id"] = event_id or payload.get("event_id") or f"single-{stamp}"
        event_id = payload["event_id"]
    else:
        event_id = event_id or f"single-{stamp}"
        payload = {"event_id": event_id, "sender": sender, "message": message, "receiverISOCountryCode": country}
        source = {"kind": "text"}
    record = None
    if url:                                                     # an already-running service
        s = settings.resolved()
        key = os.environ.get(service_key_env or "")
        if not key:
            raise RuntimeError(f"--url needs the service's key in the environment variable named by "
                               f"--service-key-env (got {service_key_env!r}, which is not set)")
        result = classify_one(url.rstrip("/"), key, payload, timeout_s=s.request_timeout_s)
        folder = Path(s.output_root) / f"single_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
    else:                                                       # start our own service
        s = prepare_settings(settings, need_dataset=False)
        require_confirmation(spend_estimate(1, s), s, log)
        bundle = choose_bundle(s)
        folder = Path(s.output_root) / f"single_{stamp}"
        folder.mkdir(parents=True, exist_ok=False)
        run = RunFolder(path=folder, run_id=f"single_{stamp}")
        proc, key, info = start_service(s, bundle, run.start_dir(1), 1, log)
        result = None
        try:
            result = classify_one(proc.base_url, key, payload, timeout_s=s.request_timeout_s)
        finally:
            stop_service(proc, info, None if result is None else {"sent": 1, "answered": 1})
        for ln in read_log_lines(run.start_dir(1) / "logs"):
            if (ln.get("record") or {}).get("event_id") == event_id:
                record = ln["record"]
        (folder / "record.json").write_text(dumps(record) + "\n", encoding="utf-8")
    (folder / "response.json").write_text(dumps(result) + "\n", encoding="utf-8")
    (folder / "source.json").write_text(dumps(source) + "\n", encoding="utf-8")   # where the message came from
    outcome = None
    if label is not None:
        mapping = LabelMapping(fraud_labels=tuple(s.fraud_labels), benign_labels=tuple(s.benign_labels))
        y, p = mapping.map(label), verdict_to_int((result.get("response") or {}).get("verdict"))
        outcome = None if y is None or p is None else (("TP" if p else "FN") if y else ("FP" if p else "TN"))
    return {"response": result, "record": record, "outcome": outcome, "folder": str(folder), "source": source}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Design 2_1 single-message inference")
    src = p.add_mutually_exclusive_group(required=True)                # options.SINGLE_SOURCES
    src.add_argument("--message", help="the SMS text (SINGLE_SOURCE 'text')")
    src.add_argument("--message-file", type=Path,
                     help=f"a file holding exactly ONE message (SINGLE_SOURCE 'file'): {' | '.join(FILE_TYPES)}")
    p.add_argument("--sender", help="typed text or .txt file only"); p.add_argument("--country", help="typed text or .txt file only")
    p.add_argument("--event-id"); p.add_argument("--label", help="optional ground truth, mapped like a batch")
    p.add_argument("--url", help="an already-running service, e.g. http://127.0.0.1:8000")
    p.add_argument("--service-key-env", default="DESIGN2_1_SERVICE_API_KEY")
    p.add_argument("--bundle", type=Path); p.add_argument("--bundle-run-stamp")
    p.add_argument("--no-require-calibrators", action="store_true")
    p.add_argument("--no-require-extractor-match", action="store_true")
    p.add_argument("--confirm-spend", action="store_true", help="required unless --url (1 message, ≤3 calls)")
    p.add_argument("--null-extraction", action="store_true", help="tests only")
    a = p.parse_args(argv)
    s = PipelineSettings(bundle_path=a.bundle, bundle_run_stamp=a.bundle_run_stamp,
                         require_calibrators=not a.no_require_calibrators,
                         require_extractor_match=not a.no_require_extractor_match,
                         confirm_spend=a.confirm_spend, null_extraction=a.null_extraction)
    try:
        out = classify_single(s, message=a.message, message_file=a.message_file, sender=a.sender,
                              country=a.country, event_id=a.event_id, label=a.label, url=a.url,
                              service_key_env=a.service_key_env)
    except TooManyMessages as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    except SpendNotConfirmed:
        print("Nothing was sent. Re-run with --confirm-spend (one message, at most 3 extractor calls).")
        return 2
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out["response"], indent=2, default=str))
    if out["outcome"]:
        print(f"outcome against the label: {out['outcome']}")
    print(f"written to {out['folder']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
