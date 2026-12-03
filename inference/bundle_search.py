"""
Bundle selection — an explicit path, or a search that must find EXACTLY ONE match (D2_1i-04).

Stage 2 of the process flow.

WHERE BUNDLES COME FROM. The v3 training notebook (mode1_2_production_notebook_hybridA_v3.ipynb)
writes each training run into its own folder, with a run stamp in every file name:

    outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_<RUN_STAMP>.pkl
    outputs_hybridA_v3/<RUN_STAMP>/output_5_direct_inference_bundle_manifest_<RUN_STAMP>.json

    RUN_STAMP = <dataset prefix>_<model>_<DDMMMYYYY>[_rN]   e.g. hybrid_claude-opus-4-6_02DEC2026

Older bundles have no stamp: output_5_direct_inference_bundle.pkl + …_manifest.json.

THE RULES, in order:
  1. settings.bundle_path set  -> that file, no search (it must exist).
  2. otherwise                 -> every file matching settings.bundle_glob under
                                  settings.bundle_search_root, recursively.
  3. each candidate is judged by its MANIFEST (JSON; the pickle is never opened here) and
     rejected — with the reason recorded — when:
       * the manifest is missing or unreadable;
       * require_calibrators and the manifest has no calibration_artefacts (or they say disabled);
       * require_extractor_match and the calibrators' extractor model ≠ settings.claude_model;
       * bundle_dataset_prefix is set and the stamp does not start with "<prefix>_";
       * bundle_run_stamp is set and the stamp is not exactly it.
  4. EXACTLY ONE accepted candidate is required. Zero or several -> BundleSearchError with a table
     of every candidate and its reason. Nothing is ever chosen implicitly: two training runs must
     never silently swap models in production.

The manifest is only a pre-filter. The service still validates the pickled calibrators at load
(design2_1/bundle.py: D1_1-02 validation and the D2_1i-05 extractor check), so a manifest that
misdescribes its bundle cannot slip through.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

BUNDLE_STEM = "output_5_direct_inference_bundle"
MANIFEST_STEM = BUNDLE_STEM + "_manifest"


class BundleSearchError(RuntimeError):
    """No bundle, or more than one, matches the settings. The message lists every candidate."""


@dataclass
class Candidate:
    path: str
    manifest_path: Optional[str]
    run_stamp: Optional[str]
    accepted: bool
    reason: str                                  # "accepted", or why it was rejected
    calibrated: Optional[bool] = None
    extractor_model: Optional[str] = None


@dataclass
class BundleChoice:
    path: str
    sha256: str
    source: str                                  # "explicit" (bundle_path) or "search"
    run_stamp: Optional[str]
    manifest_path: Optional[str]
    calibrated_per_manifest: Optional[bool]
    extractor_model_per_manifest: Optional[str]
    candidates: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stamp_of(bundle: Path) -> Optional[str]:
    """'output_5_direct_inference_bundle_<stamp>.pkl' -> '<stamp>'; the unstamped name -> None."""
    stem = Path(bundle).stem
    if stem == BUNDLE_STEM:
        return None
    if stem.startswith(BUNDLE_STEM + "_"):
        return stem[len(BUNDLE_STEM) + 1:]
    return None


def manifest_path_for(bundle: Path) -> Path:
    """The manifest the v3 notebook writes next to a bundle (stamped or unstamped pair)."""
    bundle = Path(bundle)
    stamp = run_stamp_of(bundle)
    name = f"{MANIFEST_STEM}_{stamp}.json" if stamp else f"{MANIFEST_STEM}.json"
    return bundle.with_name(name)


def _calibration_from_manifest(manifest: dict) -> tuple[bool, Optional[str]]:
    """(calibrated?, extractor model the calibrators were fitted with) as the manifest states them."""
    art = manifest.get("calibration_artefacts")
    if not isinstance(art, dict) or "maps" not in art:      # absent, or {"note": "calibration disabled …"}
        return False, None
    extractor = art.get("extractor") or {}
    return True, extractor.get("model_name")


def judge(bundle: Path, settings) -> Candidate:
    """Accept or reject one candidate, by its manifest alone (rule 3)."""
    bundle = Path(bundle)
    stamp = run_stamp_of(bundle)
    mpath = manifest_path_for(bundle)
    base = dict(path=str(bundle), manifest_path=str(mpath), run_stamp=stamp)
    if not mpath.exists():
        return Candidate(**base, accepted=False, reason=f"manifest not found ({mpath.name})")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return Candidate(**base, accepted=False, reason=f"manifest unreadable: {type(e).__name__}")
    calibrated, model = _calibration_from_manifest(manifest)
    base.update(calibrated=calibrated, extractor_model=model)
    if settings.require_calibrators and not calibrated:
        return Candidate(**base, accepted=False, reason="not calibrated (no calibration_artefacts)")
    if settings.require_extractor_match and calibrated and model != settings.claude_model:
        return Candidate(**base, accepted=False,
                         reason=f"calibrators fitted with {model!r}, not {settings.claude_model!r}")
    if settings.bundle_dataset_prefix and not (stamp or "").startswith(settings.bundle_dataset_prefix + "_"):
        return Candidate(**base, accepted=False,
                         reason=f"stamp {stamp!r} does not start with {settings.bundle_dataset_prefix + '_'!r}")
    if settings.bundle_run_stamp and stamp != settings.bundle_run_stamp:
        return Candidate(**base, accepted=False, reason=f"stamp {stamp!r} is not {settings.bundle_run_stamp!r}")
    return Candidate(**base, accepted=True, reason="accepted")


def format_candidates(candidates: list) -> str:
    """A plain-text table for errors and the console."""
    if not candidates:
        return "  (no files matched)"
    rows = [f"  {'ACCEPTED' if c.accepted else 'rejected'}  {c.path}\n            {c.reason}" for c in candidates]
    return "\n".join(rows)


def find_bundle(settings) -> BundleChoice:
    """Rules 1–4. `settings` is a resolved PipelineSettings."""
    if settings.bundle_path is not None:                           # rule 1
        path = Path(settings.bundle_path)
        if not path.is_file():
            raise BundleSearchError(f"bundle_path does not exist: {path}")
        cand = judge(path, settings)       # for provenance only: an explicit path is never rejected here
        return BundleChoice(path=str(path), sha256=sha256_file(path), source="explicit",
                            run_stamp=cand.run_stamp,
                            manifest_path=cand.manifest_path if Path(cand.manifest_path).exists() else None,
                            calibrated_per_manifest=cand.calibrated,
                            extractor_model_per_manifest=cand.extractor_model,
                            candidates=[asdict(cand)])

    root = Path(settings.bundle_search_root)                       # rule 2
    if not root.is_dir():
        raise BundleSearchError(
            f"bundle search root does not exist: {root}\n"
            f"Run mode1_2_production_notebook_hybridA_v3.ipynb to produce a calibrated bundle, "
            f"or set BUNDLE_PATH / --bundle.")
    candidates = [judge(p, settings) for p in sorted(root.rglob(settings.bundle_glob)) if p.is_file()]
    accepted = [c for c in candidates if c.accepted]               # rules 3–4
    if len(accepted) != 1:
        what = "No bundle matches" if not accepted else f"{len(accepted)} bundles match"
        raise BundleSearchError(
            f"{what} under {root} (pattern {settings.bundle_glob!r}); exactly one is required (D2_1i-04).\n"
            f"{format_candidates(candidates)}\n"
            f"Narrow the search with BUNDLE_RUN_STAMP / --bundle-run-stamp or BUNDLE_DATASET_PREFIX, "
            f"or name the file with BUNDLE_PATH / --bundle.")
    c = accepted[0]
    return BundleChoice(path=c.path, sha256=sha256_file(Path(c.path)), source="search",
                        run_stamp=c.run_stamp, manifest_path=c.manifest_path,
                        calibrated_per_manifest=c.calibrated, extractor_model_per_manifest=c.extractor_model,
                        candidates=[asdict(x) for x in candidates])
