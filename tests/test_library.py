"""The citation library's keys, read as wl-xcon's own reader reads them.

An entry starts on a line that is `@type{key,` alone (wl-xcon's `_ENTRY_START`); any other line is
read past. A declaration's citation is checked against these keys (`declaration.check`).
"""

from __future__ import annotations

from wl_xeval import library

BIB = """\
% a comment line, read past
@article{levitt1971transformed,
  title = {Transformed up-down methods in psychoacoustics},
}

@book{another2000key,  
  title = {A book},
}
@misc{inline2001key, title = {One line, not wl-xcon's format}}
  @article{indented2002key,
@article{two words,
@Article{mixedcase2003key,
"""


def test_each_entry_line_gives_its_key(tmp_path):
    path = tmp_path / "library.bib"
    path.write_text(BIB, encoding="utf-8")
    assert library.library_keys(path) == frozenset({"levitt1971transformed", "another2000key", "mixedcase2003key"})


def test_an_empty_library_has_no_keys(tmp_path):
    path = tmp_path / "library.bib"
    path.write_text("", encoding="utf-8")
    assert library.library_keys(path) == frozenset()


def test_the_lab_library_holds_the_fixtures_key(library_path):
    """`tests/fixtures/declarations/full.toml` cites this key; wl-xcon's library holds it."""
    keys = library.library_keys(library_path)
    assert "levitt1971transformed" in keys and len(keys) > 100
