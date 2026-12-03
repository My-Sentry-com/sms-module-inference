"""
D2_1i-22: a batch reads .csv, .json or .txt; a single message can be read from one of those files,
which must hold exactly one message.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.dataset import load_dataset
from inference.labels import LabelMapping
from inference.settings import PipelineSettings
from inference.single import TooManyMessages, classify_single, read_single_file

ROW = {"dataset_row_id": "a1", "sender": "+15550100", "message": "Your parcel is held: http://x.example",
       "receiverISOCountryCode": "US", "label": "SPAM"}


def _load(path: Path, **kw):
    return load_dataset(PipelineSettings(dataset_path=path, **kw).resolved(), LabelMapping())


def _write_csv(path: Path, rows: list, bom: bool = False) -> Path:
    head = ",".join(rows[0])
    body = "\n".join(",".join(r[k] for k in rows[0]) for r in rows)
    path.write_text(("﻿" if bom else "") + head + "\n" + body + "\n", encoding="utf-8")
    return path


# ── batch loader ─────────────────────────────────────────────────────────────

def test_csv_with_a_byte_order_mark(tmp_path):
    ds = _load(_write_csv(tmp_path / "d.csv", [ROW], bom=True))
    assert ds.file_type == ".csv" and ds.payloads[0]["event_id"] == "a1"      # BOM not glued to the id column
    assert ds.labels["a1"]["mapped"] == 1


def test_json_array_object_and_value_types(tmp_path):
    arr = tmp_path / "d.json"
    arr.write_text(json.dumps([ROW, dict(ROW, dataset_row_id="a2", label=0, sender=None)]), encoding="utf-8")
    ds = _load(arr)
    assert ds.file_type == ".json" and [p["event_id"] for p in ds.payloads] == ["a1", "a2"]
    assert ds.payloads[1]["sender"] is None
    assert ds.labels["a2"] == {"raw": "0", "mapped": 0}                       # a number label becomes "0"

    one = tmp_path / "one.json"
    one.write_text(json.dumps({k: v for k, v in ROW.items() if k != "dataset_row_id"}), encoding="utf-8")
    ds = _load(one)
    assert len(ds.payloads) == 1 and ds.payloads[0]["event_id"] == "1" and ds.id_source == "row_number"


@pytest.mark.parametrize("content,match", [
    ("[1, 2]", "not an object"),
    ('"text"', "object or an array"),
    (json.dumps([dict(ROW, message={"nested": 1})]), "cannot be a field value"),
    (json.dumps([ROW, {k: v for k, v in ROW.items() if k != "sender"}]), r"required key\(s\)"),
])
def test_json_refusals(tmp_path, content, match):
    p = tmp_path / "d.json"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        _load(p)


def test_txt_one_message_per_line(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("first message\n\n   \nsecond, with a comma\r\n", encoding="utf-8")
    ds = _load(p, txt_sender="BANK", txt_country="GB")
    assert ds.file_type == ".txt" and ds.id_source == "line_number" and not ds.has_labels
    assert [(q["event_id"], q["message"], q["sender"], q["receiverISOCountryCode"]) for q in ds.payloads] == [
        ("1", "first message", "BANK", "GB"), ("4", "second, with a comma", "BANK", "GB")]


def test_unknown_suffix_is_refused(tmp_path):
    p = tmp_path / "d.tsv"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match=r"'\.tsv' is not accepted"):
        _load(p)


# ── single message from a file ───────────────────────────────────────────────

def test_single_file_with_one_message(tmp_path):
    s = PipelineSettings()
    payload, label, source = read_single_file(s, _write_csv(tmp_path / "one.csv", [ROW]), log=lambda *_: None)
    assert payload["event_id"] == "a1" and payload["sender"] == "+15550100" and label == "SPAM"
    assert source["file_type"] == ".csv" and source["label_from"] == "file"


def test_single_txt_takes_sender_country_and_label_from_the_arguments(tmp_path):
    p = tmp_path / "one.txt"
    p.write_text("\nURGENT: verify your account\n", encoding="utf-8")
    payload, label, source = read_single_file(PipelineSettings(), p, sender="+1555", country="US", label="HAM")
    assert "event_id" not in payload                                          # set by classify_single
    assert (payload["message"], payload["sender"], payload["receiverISOCountryCode"]) == \
        ("URGENT: verify your account", "+1555", "US")
    assert label == "HAM" and source["label_from"] == "argument"


def test_single_file_label_falls_back_to_the_argument_when_empty(tmp_path):
    p = _write_csv(tmp_path / "one.csv", [dict(ROW, label="")])
    _, label, source = read_single_file(PipelineSettings(), p, label="HAM", log=lambda *_: None)
    assert label == "HAM" and source["label_from"] == "argument"


@pytest.mark.parametrize("suffix", [".csv", ".json", ".txt"])
def test_more_than_one_message_is_refused_with_the_count_and_batch_advice(tmp_path, suffix):
    rows = [dict(ROW, dataset_row_id=f"a{i}") for i in range(3)]
    p = tmp_path / f"three{suffix}"
    if suffix == ".csv":
        _write_csv(p, rows)
    elif suffix == ".json":
        p.write_text(json.dumps(rows), encoding="utf-8")
    else:
        p.write_text("\n".join(r["message"] for r in rows), encoding="utf-8")
    # max_messages must not hide the extra messages
    with pytest.raises(TooManyMessages) as e:
        classify_single(PipelineSettings(max_messages=1), message_file=p)    # stops before any service start
    text = str(e.value)
    assert "holds 3 messages" in text and "RUN_BATCH = True" in text and "inference.batch --dataset" in text


def test_empty_file_is_refused(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no message"):
        read_single_file(PipelineSettings(), p)


def test_exactly_one_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one of message"):
        classify_single(PipelineSettings())
    with pytest.raises(ValueError, match="exactly one of message"):
        classify_single(PipelineSettings(), message="x", message_file=tmp_path / "x.txt")
