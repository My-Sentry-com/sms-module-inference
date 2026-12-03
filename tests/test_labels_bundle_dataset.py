"""Label mapping (D2_1i-13), bundle search (D2_1i-04) and the dataset contract (D2_1i-12) — synthetic files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.bundle_search import BundleSearchError, find_bundle, manifest_path_for, run_stamp_of
from inference.dataset import load_dataset
from inference.labels import BENIGN, FRAUD, LabelMapping, verdict_to_int
from inference.settings import PipelineSettings

from helpers import write_bundle

OPUS = "claude-opus-4-6"


# ── labels ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("SPAM", FRAUD), ("spam", FRAUD), ("  Spam ", FRAUD), ("fraud", FRAUD), ("1", FRAUD),
    ("HAM", BENIGN), ("ham", BENIGN), ("benign", BENIGN), ("0", BENIGN),
    ("", None), ("   ", None), (None, None), ("smishing", None), ("2", None),
])
def test_default_mapping(raw, expected):
    assert LabelMapping().map(raw) == expected


def test_custom_mapping_and_overlap_refused():
    m = LabelMapping(fraud_labels=("smishing", "scam"), benign_labels=("legit",))
    assert m.map("SCAM") == FRAUD and m.map("Legit") == BENIGN and m.map("SPAM") is None
    with pytest.raises(ValueError, match="overlap"):
        LabelMapping(fraud_labels=("SPAM", "x"), benign_labels=("spam",))
    with pytest.raises(ValueError):
        LabelMapping(fraud_labels=(), benign_labels=("HAM",))


def test_verdict_mapping():
    assert (verdict_to_int("fraud"), verdict_to_int("benign"), verdict_to_int(None)) == (FRAUD, BENIGN, None)


# ── bundle search ────────────────────────────────────────────────────────────

def _s(root: Path, **kw) -> PipelineSettings:
    return PipelineSettings(bundle_search_root=root, **kw).resolved()


def test_stamp_and_manifest_names():
    p = Path("/x/output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl")
    assert run_stamp_of(p) == "hybrid_claude-opus-4-6_02DEC2026"
    assert manifest_path_for(p).name == "output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_02DEC2026.json"
    assert run_stamp_of(Path("output_5_direct_inference_bundle.pkl")) is None
    assert manifest_path_for(Path("/x/output_5_direct_inference_bundle.pkl")).name == \
        "output_5_direct_inference_bundle_manifest.json"


def test_exactly_one_calibrated_match_is_chosen(tmp_path):
    good = write_bundle(tmp_path, f"hybrid_{OPUS}_02DEC2026", None, write_pickle=False)
    write_bundle(tmp_path, f"hybrid_other_02DEC2026", None, extractor_model="other", write_pickle=False)
    write_bundle(tmp_path, f"hybrid_{OPUS}_01DEC2026", None, calibrated=False, write_pickle=False)
    (tmp_path / "orphan").mkdir()
    (tmp_path / "orphan" / "output_5_direct_inference_bundle_orphan.pkl").write_bytes(b"x")
    choice = find_bundle(_s(tmp_path))
    assert choice.path == str(good) and choice.source == "search" and choice.run_stamp == f"hybrid_{OPUS}_02DEC2026"
    reasons = {Path(c["path"]).parent.name: c["reason"] for c in choice.candidates}
    assert reasons[f"hybrid_{OPUS}_02DEC2026"] == "accepted"
    assert "fitted with 'other'" in reasons["hybrid_other_02DEC2026"]
    assert "not calibrated" in reasons[f"hybrid_{OPUS}_01DEC2026"]
    assert "manifest not found" in reasons["orphan"]


def test_several_matches_stop_the_run_until_narrowed(tmp_path):
    write_bundle(tmp_path, f"hybrid_{OPUS}_02DEC2026", None, write_pickle=False)
    write_bundle(tmp_path, f"hybrid_{OPUS}_02DEC2026_r2", None, write_pickle=False)
    write_bundle(tmp_path, f"other_{OPUS}_03DEC2026", None, write_pickle=False)
    with pytest.raises(BundleSearchError, match="3 bundles match"):
        find_bundle(_s(tmp_path))
    with pytest.raises(BundleSearchError, match="2 bundles match"):
        find_bundle(_s(tmp_path, bundle_dataset_prefix="hybrid"))
    c = find_bundle(_s(tmp_path, bundle_run_stamp=f"hybrid_{OPUS}_02DEC2026_r2"))
    assert c.run_stamp == f"hybrid_{OPUS}_02DEC2026_r2"


def test_no_match_and_missing_root(tmp_path):
    write_bundle(tmp_path, "hybrid_x_02DEC2026", None, calibrated=False, write_pickle=False)
    with pytest.raises(BundleSearchError, match="No bundle matches"):
        find_bundle(_s(tmp_path))
    with pytest.raises(BundleSearchError, match="does not exist"):
        find_bundle(_s(tmp_path / "nowhere"))


def test_requirements_off_accept_uncalibrated(tmp_path):
    write_bundle(tmp_path, "hybrid_x_02DEC2026", None, calibrated=False, write_pickle=False)
    c = find_bundle(_s(tmp_path, require_calibrators=False, require_extractor_match=False))
    assert c.calibrated_per_manifest is False


def test_explicit_path_skips_the_search(tmp_path):
    p = write_bundle(tmp_path, "a", None, calibrated=False, write_pickle=False)
    c = find_bundle(_s(tmp_path / "unused", bundle_path=p))
    assert c.source == "explicit" and c.path == str(p) and len(c.sha256) == 64


# ── dataset ──────────────────────────────────────────────────────────────────

def _csv(path: Path, header: str, rows: list) -> Path:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_dataset_ids_labels_and_empty_cells(tmp_path):
    p = _csv(tmp_path / "d.csv", "dataset_row_id,sender,message,receiverISOCountryCode,label",
             ["10,+1555,hello,US,HAM", "11,,win now,US,spam", "12,+1,x,,maybe"])
    ds = load_dataset(PipelineSettings(dataset_path=p).resolved(), LabelMapping())
    assert [x["event_id"] for x in ds.payloads] == ["10", "11", "12"]
    assert ds.payloads[1]["sender"] is None and ds.payloads[2]["receiverISOCountryCode"] is None
    assert [ds.labels[k]["mapped"] for k in ("10", "11", "12")] == [BENIGN, FRAUD, None]
    assert ds.has_labels and ds.id_source == "column:dataset_row_id" and len(ds.sha256) == 64


def test_dataset_without_ids_or_labels(tmp_path):
    p = _csv(tmp_path / "d.csv", "sender,message,receiverISOCountryCode", ["a,b,US", "c,d,US"])
    ds = load_dataset(PipelineSettings(dataset_path=p, max_messages=1).resolved(), LabelMapping())
    assert [x["event_id"] for x in ds.payloads] == ["1"] and not ds.has_labels
    assert ds.id_source == "row_number" and ds.truncated_to == 1


@pytest.mark.parametrize("header,rows,match", [
    ("sender,message", ["a,b"], "required column"),
    ("dataset_row_id,sender,message,receiverISOCountryCode", ["1,a,b,US", "1,c,d,US"], "duplicate id"),
    ("dataset_row_id,sender,message,receiverISOCountryCode", [",a,b,US"], "empty"),
])
def test_dataset_refusals(tmp_path, header, rows, match):
    p = _csv(tmp_path / "d.csv", header, rows)
    with pytest.raises(ValueError, match=match):
        load_dataset(PipelineSettings(dataset_path=p).resolved(), LabelMapping())


def test_settings_validation(tmp_path):
    with pytest.raises(ValueError, match="dataset_path is required"):
        PipelineSettings().resolved().validate(need_dataset=True)
    with pytest.raises(ValueError, match="concurrency"):
        PipelineSettings(concurrency=0).resolved().validate(need_dataset=False)
    s = PipelineSettings().resolved()
    s.validate(need_dataset=False)                     # the real shared folders exist
    assert set(s.service_env()) == {"DESIGN2_1_DATA_DIR", "DESIGN2_1_URL_VERDICT_DIR", "DESIGN2_1_MODULES_DIR"}
    assert json.loads(json.dumps(s.to_manifest()))["fraud_labels"] == ["SPAM", "fraud", "1"]
