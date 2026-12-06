"""The lab's citation library, wl-xcon's `docs/references/library.bib`, as the keys a basis may cite.

A declaration's expectation may rest on a paper, written `[@key]`; the key must be in this library
(the plan, "The declaration"). T1 wrote `library_keys`, which the documents' citation test reads;
it is all the declaration's checks need (T3): `declaration.load` and `declaration.check` take its
keys as `library_keys`, or None to skip the citation check (wl-xonline's ask XE6).

Entries are found as wl-xcon's own reader finds them: an entry starts on a line that is
`@type{key,` alone, matched by `_ENTRY_START`, copied from wl-xcon's `wl_xcon/library.py` (branch
`paradigms`, f52868d9, 2026-12-06). wl-xcon's checks, not this module, hold the library to that
format; a line here that does not start an entry is read past.
"""

from __future__ import annotations

import re
from pathlib import Path

#: `@type{key,` alone on its line (wl-xcon's `_ENTRY_START`).
_ENTRY_START = re.compile(r"^@(?P<type>[A-Za-z]+)\{(?P<key>[^,\s{}]+),[ \t]*$")


def library_keys(path: Path) -> frozenset[str]:
    """Every entry's key in the library at `path`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return frozenset(start["key"] for line in lines if (start := _ENTRY_START.match(line)))
