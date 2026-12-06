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

    words = [(str(path.relative_to(ROOT)), line, value) for path in sorted((ROOT / "wl_xeval").rglob("*.py"))
             for line, value in _strings(path) if _not_the_labs_color(value)]
    assert words == [], f'colors not written as the lab\'s hex ("navy" is #000080; write #030711): {words}'


def _strings(path: Path):
    """Each string a module writes, with its line, less the names in its `__all__` (`"NAVY"` names
    a constant there, not a color)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    exported = {id(node) for statement in tree.body if isinstance(statement, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__all__" for target in statement.targets)
                for node in ast.walk(statement)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exported:
            yield node.lineno, node.value


def _not_the_labs_color(value: str) -> bool:
    """A color word matplotlib reads (`"navy"`, `"white"`, `"tab:blue"`, `"xkcd:..."`), or a hex
    color that is not one of `figures`' constants."""
    import matplotlib.colors as mcolors

    from wl_xeval import figures

    lab = {value.upper() for name, value in vars(figures).items()
           if name.isupper() and isinstance(value, str) and value.startswith("#")}
    word = value.strip().lower()
    if word in {name.lower() for name in mcolors.CSS4_COLORS} or word.startswith(("tab:", "xkcd:")):
        return True
    return word.startswith("#") and mcolors.is_color_like(word) and word.upper() not in lab


def test_the_color_check_finds_what_it_is_for():
    assert [value for value in ("navy", " Navy ", "white", "tab:blue", "xkcd:navy", "#000080", "#0a6e6b",
                                "#030711", "NAVY_LIKE", "center", "#1") if _not_the_labs_color(value)] == [
        "navy", " Navy ", "white", "tab:blue", "xkcd:navy", "#000080"]


def test_the_manifest_names_this_package():
    import yaml

    manifest = yaml.safe_load((ROOT / "wl.yaml").read_text(encoding="utf-8"))
    assert manifest["slug"] == "wl-xeval"
    assert manifest["lifecycle"] == "scaffolded"
    assert manifest["visibility"] == "public"
    assert manifest["class"] == "pipeline"
