"""The documents hold: every paper cited resolves to the lab's library, and each file of asks of
another repository names its asks in order, each with its reason and the date it was sent.

Citations are Pandoc's `[@key]`, keyed to wl-xcon's `docs/references/library.bib` (the plan's
Global Constraints). A key absent from the library renders as a bare key, and the claim beside it
has no source. They are read from prose only, as wl-xcon reads them: an example of citing, in a
code block or a code span, is never a citation.

`prose` and `citations` are copied from wl-xcon's `tests/test_references.py` at its `main` commit
7b70ab8e (2026-12-06), unchanged but for this docstring's pointer; their reasons, and the cases
that pin pandoc's behavior, are there. A fix made there is not made here unless it is copied.

The asks are `docs/pending-*-amendments.md` (the plan's "The asks of other repositories", T1). Each
ask is a `## ` heading starting with its ID, in the plan's order, so `ReaderUnpublished` (T2) can
name "P1" and a reader can grep it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from wl_xeval import library

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

# ---------------------------------------------------------------------------
# Citations, read from prose only (wl-xcon's rule)
# ---------------------------------------------------------------------------

FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)\1(?!`)", re.DOTALL)
TOKENS = re.compile(r"\[|\]|\n[ \t]*\n|@")
PANDOC_KEY = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_]|[:.#$%&+?<>~/-](?=[A-Za-z0-9_]))*")
LIBRARY_SHAPED = re.compile(r"[a-z0-9]+[0-9]{4}[a-z]+(?![A-Za-z0-9_])")
BRACED_KEY = re.compile(r"\{([^{}\s]*)\}")


def prose(text: str) -> str:
    """`text` with fenced code blocks and inline code spans blanked, newlines kept, so
    an example of citing is never read as a citation and line numbers still hold."""
    lines, fence = [], None
    for line in text.split("\n"):
        opening = FENCE.match(line)
        if fence is None and opening:
            fence = opening[1]
            lines.append("")
        elif fence is not None:
            closing = line.strip()
            if closing and set(closing) == {fence[0]} and len(closing) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append(line)
    return CODE_SPAN.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), "\n".join(lines))


def citations(text: str) -> list[tuple[int, str]]:
    """`(line, key)` for every key cited in `text`'s prose: every Pandoc key in brackets whose `@`
    is not inside a word, and outside brackets anything shaped like this library's keys, failing
    closed on a form the bracket scan would otherwise skip."""
    text = prose(text)
    found, depth = [], 0
    for token in TOKENS.finditer(text):
        if token[0] == "[":
            depth += 1
        elif token[0] == "]":
            depth = max(0, depth - 1)
        elif token[0] != "@":
            depth = 0
        else:
            at = token.start()
            start = at - 1 if depth and at and text[at - 1] == "-" else at
            before = text[start - 1] if start else " "
            if depth:
                starts_word = not (before.isalnum() or before in "_.@")
                bare = starts_word and PANDOC_KEY.match(text, at + 1) or None
            else:
                inside_word = before.isalnum() or before in "_.@"
                bare = None if inside_word else LIBRARY_SHAPED.match(text, at + 1)
            braced = None if (before.isalnum() or before in "_.@") else BRACED_KEY.match(text, at + 1)
            if braced and (not depth or starts_word):
                found.append((text.count("\n", 0, at) + 1, braced[1]))
            elif bare:
                found.append((text.count("\n", 0, at) + 1, bare[0]))
    return found


def test_citations_are_read_from_prose_only():
    """The scan copied from wl-xcon reads what it read there: prose, not code (wl-xcon's own case,
    shortened)."""
    text = "\n".join(
        [
            "Prose cites [@alpha1990one] and [see @beta1991two, p. 3; -@gamma1992three].",
            "A code span `[@delta1993four]` is not a citation, nor is ``[@eps1994five]``.",
            "```markdown",
            "- **Basis:** [@zeta1995six] in an example",
            "```",
            "An address [mail a@b.org] is not one; a split one [see",
            "@theta1997eight] is, and so is @lambda2000eleven in text, but not @dataclass.",
        ]
    )
    assert citations(text) == [
        (1, "alpha1990one"),
        (1, "beta1991two"),
        (1, "gamma1992three"),
        (7, "theta1997eight"),
        (7, "lambda2000eleven"),
    ]


def test_every_citation_resolves(library_path):
    """Every key cited in prose under `docs/` is in wl-xcon's library."""
    keys = library.library_keys(library_path)
    unresolved = [
        f"{path.relative_to(ROOT)}:{line}: {key}"
        for path in sorted(DOCS.rglob("*.md"))
        for line, key in citations(path.read_text(encoding="utf-8"))
        if key not in keys
    ]
    assert unresolved == [], unresolved


# ---------------------------------------------------------------------------
# The asks of other repositories
# ---------------------------------------------------------------------------

#: Each file of asks, and its asks' IDs in the plan's order.
ASKS = {
    "pending-wl-preproc-amendments.md": ["P1", "P2", "P3", "P4", "P5"],
    "pending-wl-works-amendments.md": ["W1", "W2", "W3", "W4", "W5", "W6"],
    "pending-wl-xtasks-amendments.md": ["X1", "X2"],
}

ASK_HEADING = re.compile(r"^## (?P<id>[A-Z][0-9]+)\b")
SECTION = re.compile(r"^#{1,2} ")
WHY = re.compile(r"^\*\*Why:\*\* \S")
STATUS = re.compile(r"^\*\*Status:\*\* sent \d{4}-\d{2}-\d{2}\b")


def asks(text: str) -> list[tuple[str, list[str]]]:
    """`(id, lines)` for each `## <ID>` heading in `text`'s prose, its lines running to the next
    `#` or `##` heading. Headings inside a code block are not asks."""
    found: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    for line in prose(text).split("\n"):
        heading = ASK_HEADING.match(line)
        if heading:
            current = []
            found.append((heading["id"], current))
        elif SECTION.match(line):
            current = None
        elif current is not None:
            current.append(line)
    return found


def test_the_ask_reader_reads_headings_and_their_lines():
    text = "\n".join(
        [
            "# Asks",
            "## P1. First",
            "**Why:** a reason.",
            "```",
            "## P9. Not an ask: an example in a code block",
            "```",
            "## Read against",
            "**Why:** not P1's, after another heading.",
            "## P2. Second",
            "**Status:** sent 2026-12-06",
        ]
    )
    found = asks(text)
    assert [ask for ask, _ in found] == ["P1", "P2"]
    assert [line for line in found[0][1] if line] == ["**Why:** a reason."]
    assert [line for line in found[1][1] if line] == ["**Status:** sent 2026-12-06"]


@pytest.mark.parametrize("name", sorted(ASKS))
def test_each_ask_file_names_its_asks(name):
    """Each file holds a heading per ask, in the plan's order and no others, and each ask says why
    it is asked and when it was sent."""
    path = DOCS / name
    assert path.exists(), f"{name} is missing"
    found = asks(path.read_text(encoding="utf-8"))
    assert [ask for ask, _ in found] == ASKS[name]
    for ask, lines in found:
        assert any(WHY.match(line) for line in lines), f"{name} {ask}: no **Why:** line"
        assert any(STATUS.match(line) for line in lines), f"{name} {ask}: no **Status:** sent YYYY-MM-DD line"
