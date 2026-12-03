"""
The default blacklist (D2_1i-01, amended 2026-12-03): blacklist_v1.1_r1.json when DATA_DIR holds it,
blacklist_v1.1_r0.json otherwise. An explicit blacklist_path is used as given.
"""

from __future__ import annotations

from pathlib import Path

from design2_1 import _paths, config
from design2_1.config import RuntimeConfig, default_blacklist_path


def _cfg(**kw) -> RuntimeConfig:
    return RuntimeConfig(gate_scope="non_whitelisted", llm_method=None, null_extraction=True, **kw)


def test_r1_is_the_default_when_present(tmp_path, monkeypatch):
    (tmp_path / "blacklist_v1.1_r1.json").write_text("{}")
    (tmp_path / "blacklist_v1.1_r0.json").write_text("{}")
    monkeypatch.setattr(_paths, "DEPLOYMENT_DIR", tmp_path)
    assert default_blacklist_path() == Path("blacklist_v1.1_r1.json")
    assert _cfg().blacklist_path == Path("blacklist_v1.1_r1.json")


def test_r0_is_the_fallback_when_r1_is_absent(tmp_path, monkeypatch):
    (tmp_path / "blacklist_v1.1_r0.json").write_text("{}")
    monkeypatch.setattr(_paths, "DEPLOYMENT_DIR", tmp_path)
    assert default_blacklist_path() == Path("blacklist_v1.1_r0.json")
    assert _cfg().blacklist_path == Path("blacklist_v1.1_r0.json")


def test_explicit_path_is_used_as_given(tmp_path, monkeypatch):
    (tmp_path / "blacklist_v1.1_r1.json").write_text("{}")
    monkeypatch.setattr(_paths, "DEPLOYMENT_DIR", tmp_path)
    assert _cfg(blacklist_path="blacklist_v1.1_r0.json").blacklist_path == Path("blacklist_v1.1_r0.json")


def test_this_repository_serves_r1(classifier):
    """DATA_DIR here holds r1, so the session's classifier loaded it (the bundle's manifest names r1)."""
    if not (_paths.DEPLOYMENT_DIR / config.BLACKLIST_PREFERRED).is_file():
        import pytest
        pytest.skip("blacklist_v1.1_r1.json is not in DATA_DIR")
    assert classifier.config.blacklist_path == Path("blacklist_v1.1_r1.json")
    assert classifier.manifest()["reference_data"]["blacklist"]["file"] == "blacklist_v1.1_r1.json"
