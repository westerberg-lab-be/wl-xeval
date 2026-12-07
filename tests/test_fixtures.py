"""The fixtures carry no one's home folder and no one's name, because wl-xeval is public.

The session fixtures were written on lab machines by wl-xcon, which records the paths it loaded
and the name a person typed in the page's box. They were scrubbed when copied (T3; their
`PROVENANCE.md` says what was replaced): home folders became `/placeholder-root/`, and the box
actor's typed name became a role. This holds every file under `tests/fixtures` to that, so a
fixture copied in later is scrubbed before it is committed.

Three checks, each on every file:
- no `/Users/` or `/home/`, the heads of a macOS and a Linux home folder, and no host's private
  temporary folder (`/private/`, `/var/folders/`, a session's `/tmp/claude-` scratchpad): a path
  only one machine has, which says whose machine wrote it (the final review's Minor 2);
- every actor, a record's `{"kind": ..., "name": ...}` (`by`, `acknowledged_by`), and every
  `stopped by <name> (` line names a role, not a person;
- no part of the name of the person this repository's `LICENSE` names as its copyright holder,
  nor the short form of it the records carried, in any case.

The first check also runs over everything else this public repository publishes that is not a
test (`PUBLISHED`: the docs, the package, the tools and the top-level files), where a plan once
named a home folder (the final review's Minor 1). Names are not checked there: the lab's
organization and copyright line carry them by design.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

#: The heads of a home folder on macOS and on Linux.
HOME_HEADS = ("/Users/", "/home/")
#: The heads of a host's private temporary folders: macOS's `/private/` (behind its `/tmp` and
#: `/var`), its per-user `/var/folders/`, and a session's scratchpad under `/tmp/claude-`. A plain
#: `/tmp/` path written as an example (`--root /tmp/dry-run`) names no machine, and passes.
TEMP_HEADS = ("/private/", "/var/folders/", "/tmp/claude-")
#: What else the repository publishes, checked for both: every file under these, but the tests.
PUBLISHED = ("docs", "wl_xeval", "tools", ".github", "README.md", "CLAUDE.md", "wl.yaml", "pyproject.toml")

#: What an actor may be named: the role the scrub wrote, and the fuzzer's own name.
ROLES = frozenset({"experimenter", "fuzz"})

#: The short form of the copyright holder's name that the records carried as the box actor. It
#: is public already (the plan's example declaration); the LICENSE does not spell it.
SHORT_NAMES = ("jake",)

STOPPED_BY = re.compile(r"stopped by (\S+) \(")
COPYRIGHT = re.compile(r"^\s*Copyright \d{4}(?:-\d{4})? (?P<holder>.+?)\s*$", re.MULTILINE)


def fixture_files() -> list[Path]:
    return sorted(p for p in FIXTURES.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def names() -> tuple[str, ...]:
    """Each part of the LICENSE's copyright holder's name long enough to be one (an initial is
    not), lowercased, then the short forms above."""
    holder = COPYRIGHT.search((ROOT / "LICENSE").read_text(encoding="utf-8"))
    assert holder, "the LICENSE names its copyright holder"
    return (*(part.lower() for part in re.findall(r"[A-Za-z]{3,}", holder["holder"])), *SHORT_NAMES)


def actors(value: object):
    """Every `{"kind", "name"}` object anywhere in a parsed record."""
    if isinstance(value, dict):
        if set(value) == {"kind", "name"}:
            yield value
        for item in value.values():
            yield from actors(item)
    elif isinstance(value, list):
        for item in value:
            yield from actors(item)


def records(path: Path) -> list[object]:
    """The parsed records of a `.json` or `.jsonl` file; none for any other file."""
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".json":
        return [json.loads(path.read_text(encoding="utf-8"))]
    return []


def folders(text: str) -> list[str]:
    """One line per head of a home folder or a host's temporary folder in `text`."""
    return ([f"a home folder ({head})" for head in HOME_HEADS if head in text]
            + [f"a host's temporary folder ({head})" for head in TEMP_HEADS if head in text])


def published_files() -> list[Path]:
    """Every file of `PUBLISHED`, but caches."""
    out = []
    for name in PUBLISHED:
        path = ROOT / name
        out += [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return sorted(out)


def leaks(path: Path, people: tuple[str, ...]) -> list[str]:
    """One line per home folder, person's name, or actor that is not a role, in `path`."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    found = folders(text)
    found += [f"a person's name ({name!r})" for name in people if name in text.lower()]
    found += [f"stopped by {name!r}, not a role" for name in STOPPED_BY.findall(text) if name not in ROLES]
    found += [f"an actor named {actor['name']!r}, not a role"
              for record in records(path) for actor in actors(record) if actor["name"] not in ROLES]
    return found


def test_the_check_reads_the_fixtures_and_the_license():
    """A check over no files, or with no names, passes on anything."""
    paths = fixture_files()
    assert len(paths) > 50 and sum(path.suffix in (".json", ".jsonl") for path in paths) > 40
    assert len(names()) >= 3 and "jake" in names()


def test_the_fixtures_carry_no_home_folder_and_no_name():
    people = names()
    found = [f"{path.relative_to(ROOT)}: {line}" for path in fixture_files() for line in leaks(path, people)]
    assert not found, "\n".join(found)


def test_what_the_repository_publishes_names_no_home_or_temporary_folder():
    paths = published_files()
    assert len(paths) > 50 and ROOT / "docs" / "superpowers" / "plans" / "2026-12-06-wl-xeval.md" in paths
    found = [f"{path.relative_to(ROOT)}: {line}" for path in paths
             for line in folders(path.read_bytes().decode("utf-8", errors="replace"))]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("line, why", [
    ('{"task_file": "/Users/someone/x.py"}', "a home folder (/Users/)"),
    ('{"bounds": "/home/someone/b.py"}', "a home folder (/home/)"),
    ('{"task": "/private/tmp/x/scratchpad/t.py"}', "a host's temporary folder (/private/)"),
    ('{"task": "/var/folders/ab/T/t.py"}', "a host's temporary folder (/var/folders/)"),
    ('{"task": "/tmp/claude-1/s/t.py"}', "a host's temporary folder (/tmp/claude-)"),
    ('{"by": {"kind": "box", "name": "ann"}}', "an actor named 'ann'"),
    ('{"preflight": [{"acknowledged_by": {"kind": "box", "name": "ann"}}]}', "an actor named 'ann'"),
    ('{"stopped_because": "stopped by ann (box, unverified)"}', "stopped by 'ann'"),
    ('{"note": "Jake was here"}', "a person's name ('jake')"),
])
def test_each_leak_is_found(tmp_path, line, why):
    """Not vacuous: each kind of leak, planted alone in a record, is named once."""
    path = tmp_path / "x.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    found = leaks(path, names())
    assert len(found) == 1 and why in found[0], found


def test_a_role_and_the_fuzzer_pass(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"by": {"kind": "box", "name": "experimenter"}, '
                    '"stopped_because": "stopped by experimenter (box, unverified)"}\n'
                    '{"by": {"kind": "box", "name": "fuzz"}}\n', encoding="utf-8")
    assert leaks(path, names()) == []
