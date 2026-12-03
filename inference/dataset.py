"""
Read and check a dataset (D2_1i-12, D2_1i-13, D2_1i-22). Stage 3 of the process flow; also the
file input of the single-message path.

INPUT FILE TYPES — chosen by suffix, the full list with meanings is inference/options.py FILE_TYPES:

    .csv    headered CSV, one message per row (column names are settings, below)
    .json   one object, or an array of objects, one per message; keys named like the CSV columns
    .txt    one message per non-blank line; the message text only

All are read as UTF-8; a leading byte-order mark (Excel's "CSV UTF-8") is ignored.

FIELDS (.csv columns / .json keys):

    name                        required   use
    ──────────────────────────  ─────────  ─────────────────────────────────────────────────────
    sender                      yes        the classifier's inputs; sent to the service as-is
    message                     yes        (a .json value may be null; a CSV cell may be empty)
    receiverISOCountryCode      yes
    dataset_row_id (ID_COLUMN)  no         becomes `event_id`; absent -> the 1-based row / object number
    label (LABEL_COLUMN)        no         ground truth, mapped by LabelMapping; absent -> no
                                           classification metrics, predictions only

  .json values that are numbers or booleans are turned into text (a label 1 becomes "1"); a nested
  object or list is refused, because it cannot be a sender, message, country, id or label.

  .txt has no columns: each non-blank line is a message, its event_id is its LINE NUMBER in the
  file (so it can be found again), and sender / country are the `txt_sender` / `txt_country`
  values passed in (settings TXT_SENDER / TXT_COUNTRY for a batch; SINGLE_SENDER / SINGLE_COUNTRY
  for a single message). A .txt file has no labels.

CHECKS, before anything is sent (a failed check stops the run):
  * the file type is one of FILE_TYPES;
  * the three input fields are present (.csv / .json);
  * ids are non-empty and unique (a duplicate would make two answers indistinguishable).
  The single-message path adds one more: the file holds exactly one message (pipeline.read_single_file).

OUTPUT: a Dataset — payloads ready to POST, and a label table keyed by event_id. Empty input
cells become JSON null, which the runtime treats as missing (D-22). event_id is always a
string, so it joins the same way to client results and to the service's records.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from inference.bundle_search import sha256_file
from inference.labels import LabelMapping
from inference.options import FILE_TYPES


@dataclass
class Dataset:
    path: str
    sha256: str
    columns: list
    id_source: str                              # "column:<name>", "row_number" or "line_number" (.txt)
    has_labels: bool
    n_rows_in_file: int
    payloads: list = field(default_factory=list)     # [{event_id, sender, message, receiverISOCountryCode}]
    labels: dict = field(default_factory=dict)       # event_id -> {"raw": str|None, "mapped": 1|0|None}
    truncated_to: Optional[int] = None                # max_messages, when applied
    file_type: str = ".csv"                           # a key of options.FILE_TYPES

    def describe(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "file_type": self.file_type, "columns": self.columns,
                "id_source": self.id_source, "has_labels": self.has_labels,
                "rows_in_file": self.n_rows_in_file, "rows_used": len(self.payloads),
                "truncated_to": self.truncated_to}


def _cell(row: dict, column: str) -> Optional[str]:
    """A cell's text, or None when the column is absent or the cell is empty/whitespace."""
    value = row.get(column)
    if value is None:
        return None
    return value if value.strip() else None


def file_type_of(path) -> str:
    """The file's suffix in lower case, refused unless it is one of options.FILE_TYPES."""
    suffix = Path(path).suffix.lower()
    if suffix not in FILE_TYPES:
        raise ValueError(f"{Path(path).name}: file type {suffix or '(none)'!r} is not accepted; "
                         f"use one of {tuple(FILE_TYPES)} (see inference/options.py FILE_TYPES)")
    return suffix


def _json_text(value, where: str) -> Optional[str]:
    """A .json value as text: null stays None; numbers / booleans become text; nesting is refused."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    raise ValueError(f"{where}: a {type(value).__name__} cannot be a field value (text, number or null only)")


def read_rows(path, settings, *, txt_sender: Optional[str] = None, txt_country: Optional[str] = None):
    """
    Read any accepted file into (file_type, columns, rows, id_source_default), where each row is
    {field name -> text or None} using the settings' column names, so every type is checked and
    turned into payloads by the same code below.
    """
    path = Path(path)
    kind = file_type_of(path)
    if kind == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
        return kind, columns, rows, "row_number"

    if kind == ".json":
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]                                  # one object = one message
        if not isinstance(data, list):
            raise ValueError(f"{path.name}: expected a JSON object or an array of objects, "
                             f"got {type(data).__name__}")
        rows, columns = [], []
        for i, obj in enumerate(data, start=1):
            if not isinstance(obj, dict):
                raise ValueError(f"{path.name}: item {i} is a {type(obj).__name__}, not an object")
            rows.append({k: _json_text(v, f"{path.name} item {i} key {k!r}") for k, v in obj.items()})
            columns += [k for k in obj if k not in columns]
        # A field must be present in EVERY object to count as a column (a value may still be null).
        columns = [c for c in columns if all(c in r for r in rows)] if rows else columns
        return kind, columns, rows, "row_number"

    # .txt: one message per non-blank line; the line number is the id.
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.rstrip("\r\n")
            if text.strip():
                rows.append({settings.message_column: text, settings.sender_column: txt_sender,
                             settings.country_column: txt_country, "__line__": str(line_no)})
    columns = [settings.message_column]
    return kind, columns, rows, "line_number"


def load_dataset(settings, mapping: LabelMapping, *, path=None, txt_sender: Optional[str] = None,
                 txt_country: Optional[str] = None, apply_max_messages: bool = True) -> Dataset:
    """
    Read and check `path` (default: settings.dataset_path). `txt_sender` / `txt_country` default
    to settings.txt_sender / settings.txt_country and only matter for a .txt file.
    """
    path = Path(path if path is not None else settings.dataset_path)
    if txt_sender is None:
        txt_sender = getattr(settings, "txt_sender", None)
    if txt_country is None:
        txt_country = getattr(settings, "txt_country", None)
    kind, columns, rows, default_id_source = read_rows(path, settings, txt_sender=txt_sender,
                                                       txt_country=txt_country)

    if kind != ".txt":
        required = (settings.sender_column, settings.message_column, settings.country_column)
        missing = [c for c in required if c not in columns]
        if missing:
            what = "column(s)" if kind == ".csv" else "key(s) (in every object)"
            raise ValueError(f"{path.name}: required {what} {missing} not found; found {columns}. "
                             f"Set SENDER_COLUMN / MESSAGE_COLUMN / COUNTRY_COLUMN if they are named differently.")

    use_id_column = kind != ".txt" and settings.id_column in columns
    has_labels = kind != ".txt" and settings.label_column in columns
    n_in_file = len(rows)
    max_messages = settings.max_messages if apply_max_messages else None
    if max_messages is not None:
        rows = rows[: max_messages]

    payloads, labels, seen = [], {}, set()
    for i, row in enumerate(rows, start=1):
        if use_id_column:
            event_id = (row.get(settings.id_column) or "").strip()
        else:
            event_id = row.get("__line__") or str(i)       # .txt: the line number; else the row number
        if not event_id:
            raise ValueError(f"{path.name}: row {i} has an empty {settings.id_column!r}; every row needs an id")
        if event_id in seen:
            raise ValueError(f"{path.name}: duplicate id {event_id!r} in {settings.id_column!r} (row {i}); "
                             f"ids must be unique so each answer joins to exactly one row")
        seen.add(event_id)
        payloads.append({
            "event_id": event_id,
            "sender": _cell(row, settings.sender_column),
            "message": _cell(row, settings.message_column),
            "receiverISOCountryCode": _cell(row, settings.country_column),
        })
        raw = row.get(settings.label_column) if has_labels else None
        labels[event_id] = {"raw": raw, "mapped": mapping.map(raw) if has_labels else None}

    return Dataset(path=str(path), sha256=sha256_file(path), columns=columns,
                   id_source=f"column:{settings.id_column}" if use_id_column else default_id_source,
                   has_labels=has_labels, n_rows_in_file=n_in_file, payloads=payloads, labels=labels,
                   truncated_to=max_messages if max_messages is not None
                   and max_messages < n_in_file else None,
                   file_type=kind)
