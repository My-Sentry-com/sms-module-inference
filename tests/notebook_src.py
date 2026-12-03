"""
Pull reference definitions straight out of the notebook, so parity tests
compare the port against the notebook's own code rather than a copy of it.

Most cells cannot be exec'd whole: they loop over DataFrames, read files or
depend on earlier cells. This walks a cell's AST, takes only the function and
class definitions (at any nesting depth — cell 38 defines its model class
inside an if/else) and any named top-level assignments, and execs just those
into a namespace whose globals the test supplies.
"""

from __future__ import annotations

import ast
import json
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

# The runtime ports the v3 training notebook (D1_1-09): v2 plus Section 13b (calibration). v3 inserts two
# cells after v2's cell 58, so v2 cells 0-58 keep their index and every later v2 cell moves up by 2.
# Its location is a setting (D2_1i-01): env DESIGN2_1_TRAINING_NOTEBOOK, default DATA_DIR / the v3 file name.
# When it is absent the parity tests SKIP (the folder stays usable on its own); they never fail for that.
import os  # noqa: E402

from design2_1 import _paths  # noqa: E402

NOTEBOOK = Path(os.environ.get("DESIGN2_1_TRAINING_NOTEBOOK")
                or _paths.DEPLOYMENT_DIR / "mode1_2_production_notebook_hybridA_v3.ipynb")

# Section 13b's code cell in the v3 notebook (calibration helpers _cal_normalise / _cal_apply).
CALIBRATION_CELL = 60
ENSEMBLE_CELL = 69     # v2 cell 67: _dt_decision_path, _identify_dissenter


@lru_cache(maxsize=None)
def _cells() -> tuple:
    if not NOTEBOOK.exists():
        import pytest
        pytest.skip(f"training notebook not found: {NOTEBOOK} (set DESIGN2_1_TRAINING_NOTEBOOK)")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return tuple("".join(c["source"]) for c in nb["cells"])


def cell_source(index: int) -> str:
    return _cells()[index]


def _segment(lines: list[str], node: ast.AST) -> str:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return textwrap.dedent("\n".join(lines[start - 1:node.end_lineno]))


def extract(index: int, defs: Iterable[str], assigns: Iterable[str] = ()) -> str:
    """Source for the named defs (anywhere in the cell) and top-level assignments."""
    src = cell_source(index)
    lines = src.splitlines()
    tree = ast.parse(src)
    want_defs, want_assigns = set(defs), set(assigns)
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            for n in names & want_assigns:
                found[n] = _segment(lines, node)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in want_defs:
            found.setdefault(node.name, _segment(lines, node))
    missing = (want_defs | want_assigns) - set(found)
    if missing:
        raise LookupError(f"cell {index}: definitions not found: {sorted(missing)}")
    ordered = [found[n] for n in list(want_assigns) + list(want_defs) if n in found]
    return "\n\n".join(dict.fromkeys(ordered))


def load(index: int, defs: Iterable[str], assigns: Iterable[str] = (),
         namespace: Optional[dict] = None) -> dict:
    ns = dict(namespace or {})
    exec(compile(extract(index, defs, assigns), f"<notebook cell {index}>", "exec"), ns)
    return ns
