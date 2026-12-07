"""Find the three neighboring checkouts every later test reads, and put wl-xpreproc on the path.

wl-xeval reads what wl-xpreproc (wl-preproc until 2026-12-06) writes, through its own readers; a task's analysis
declaration from wl-xtasks; and the citation keys a declaration's basis names from wl-xcon's
`docs/references/library.bib`. None of the three is installed: each is a checkout, found

1. beside this repository (`../wl-xpreproc`), the natural layout on a laptop;
2. inside it (`./wl-xpreproc`), where CI checks it out -- `actions/checkout` resolves its `path`
   against `$GITHUB_WORKSPACE` and refuses anything that escapes it, so `path: ../wl-xpreproc`
   fails the step (wl-xcon's `tests/conftest.py` records how that was found);
3. or at the path named by `WLXE_PREPROC`, `WLXE_XTASKS` or `WLXE_XCON`, which wins when set.

wl-xpreproc goes on `sys.path` as wl-xcon's tests put it there: its readers are imported from the
checkout, and `pip install -e ./wl-xpreproc` would pull its whole pipeline stack.

**A missing checkout skips the tests that need it, locally. Under `WLXE_REQUIRE_PREPROC=1`,
`WLXE_REQUIRE_XTASKS=1` or `WLXE_REQUIRE_XCON=1` it fails them instead**, as CI sets all three: a
contract test that is allowed to not run is not a contract test.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Each neighbor: (its directory name, the variable naming its path, the variable that makes its
#: absence a failure, a file whose presence says this is the right checkout).
_NEIGHBORS = {
    "wl-xpreproc": ("WLXE_PREPROC", "WLXE_REQUIRE_PREPROC", Path("wl_xpreproc") / "__init__.py"),
    "wl-xtasks": ("WLXE_XTASKS", "WLXE_REQUIRE_XTASKS", Path("tasks")),
    "wl-xcon": ("WLXE_XCON", "WLXE_REQUIRE_XCON", Path("docs") / "references" / "library.bib"),
}


def find_checkout(name: str) -> Path | None:
    """The first candidate for `name` holding its marker file: the variable's path, beside this
    repository, then inside it. None when no candidate does."""
    variable, _, marker = _NEIGHBORS[name]
    candidates = []
    if os.environ.get(variable):
        candidates.append(Path(os.environ[variable]).expanduser())
    candidates += [ROOT.parent / name, ROOT / name]
    return next((c.resolve() for c in candidates if (c / marker).exists()), None)


PREPROC = find_checkout("wl-xpreproc")
if PREPROC is not None and str(PREPROC) not in sys.path:
    sys.path.insert(0, str(PREPROC))


def _required(name: str) -> Path:
    """The checkout, or a skip -- a failure instead when its `WLXE_REQUIRE_*` variable is `1`."""
    variable, require, marker = _NEIGHBORS[name]
    found = find_checkout(name)
    if found is not None:
        return found
    where = f"${variable}, {ROOT.parent / name} or {ROOT / name}"
    if os.environ.get(require) == "1":
        pytest.fail(
            f"{require}=1 but no {name} checkout holding {marker} was found at {where}; "
            f"a test that needs it would report a check nobody ran"
        )
    pytest.skip(f"no {name} checkout holding {marker} at {where}")


@pytest.fixture(scope="session")
def preproc_root() -> Path:
    """The wl-xpreproc checkout, already on `sys.path`."""
    return _required("wl-xpreproc")


@pytest.fixture(scope="session")
def xtasks_root() -> Path:
    """The wl-xtasks checkout, whose `tasks/<task name>/` hold the analysis declarations."""
    return _required("wl-xtasks")


@pytest.fixture(scope="session")
def library_path() -> Path:
    """wl-xcon's `docs/references/library.bib`, the lab's citation library."""
    return _required("wl-xcon") / "docs" / "references" / "library.bib"
