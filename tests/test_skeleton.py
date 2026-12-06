"""The skeleton holds: the package imports, the license is the lab's, no retired navy is written
anywhere, and the manifest names this package as the registry knows it."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The navies retired by the lab's style (wl-style's BRAND.md §2), in each spelling they were
#: written in. Matched case-insensitively.
RETIRED_NAVIES = ("#050c19", "#0d1b33", "rgb(5, 12, 25)", "rgb(13, 27, 51)")

#: The folders whose text is checked. `.venv` and the neighboring checkouts are not ours.
CHECKED = ("wl_xeval", "tests", "docs", "tools")

#: Files that name the retired values only to forbid them: this test, and the plan, whose Global
#: Constraints and Task 0 spell them out. Each by its path, so a new file is never exempt.
_FORBIDDERS = {
    Path(__file__).resolve(),
    (ROOT / "docs" / "superpowers" / "plans" / "2026-12-06-wl-xeval.md").resolve(),
}


def _text_files():
    for folder in CHECKED:
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.resolve() not in _FORBIDDERS:
                try:
                    yield path, path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue


def test_the_package_imports():
    import wl_xeval

    assert wl_xeval.__version__ == "0.0.1"


def test_the_license_is_wl_xcons(library_path):
    """The same Apache-2.0 text as wl-xcon's, wl-xtasks' and wl-xviz's, byte for byte."""
    xcon = library_path.parents[2]
    assert (ROOT / "LICENSE").read_bytes() == (xcon / "LICENSE").read_bytes()


def test_no_retired_navy_and_no_color_words():
    """`#050C19` and `#0D1B33` are retired, and the word "navy" is `#000080` to every library that
    reads it: the lab's navy is written `#030711`, by hex, always."""
    found = [
        (str(path.relative_to(ROOT)), value)
        for path, text in _text_files()
        for value in RETIRED_NAVIES
        if value in text.lower()
    ]
    assert found == [], f"retired navies written: {found}"

    words = []
    for path in sorted((ROOT / "wl_xeval").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.strip().lower() == "navy":
                    words.append((str(path.relative_to(ROOT)), node.lineno))
    assert words == [], f'"navy" passed as a color (it is #000080; write #030711): {words}'


def test_the_manifest_names_this_package():
    import yaml

    manifest = yaml.safe_load((ROOT / "wl.yaml").read_text(encoding="utf-8"))
    assert manifest["slug"] == "wl-xeval"
    assert manifest["lifecycle"] == "scaffolded"
    assert manifest["visibility"] == "public"
    assert manifest["class"] == "pipeline"
