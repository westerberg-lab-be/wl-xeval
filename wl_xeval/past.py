"""The animal's earlier reports on one task: what a block receives, and what flags compare against.

T4 wrote what a block's `run` is handed and what wl-xonline needs live (its ask XE4): `Past`,
`PastSession` and `Past.empty()`, a past holding no sessions, for a caller with no reports tree. T6
(the plan's Task 6) reads a reports tree into one (`read_past`) and gives a metric's history
(`Past.values`).

**What `read_past` reads** (the plan's "Expectations and flags"): every
`<reports root>/<subject>/<identifier>/manifest.json`, then the task's `report.json` and its blocks'
`numbers.json`, for each report whose manifest names the task `analyzed`. So the comparison group is
the same animal on the same task, whatever the probe (spec, call 7); a neural metric's narrower
group is `flags.py`'s to refuse until the past carries area.

- **A replaced canonical counts once** (the plan's Review Focus 1): of reports sharing
  `(session_datetime, montage_id)`, only the highest `activation_id` is kept (none counts below 0,
  then the latest `created_at`), across every report of the animal, so a replaced file is history
  under its new report alone. Two montages of one session are two entries.
- **A demo is left out** unless `include_demo` (Review Focus 2). A past read with its demos keeps
  them apart: `Past.sessions` and `Past.values` leave them out unless asked, and a demo never
  stands for a real report in the count-once rule above (the two are kept apart there too). The
  runner reads the past with its demos, for `history`'s `include_demo`; flags and every other
  block see none.
- **A folder being written is not read**: `write_tree` leaves `<name>.partial-<pid>` and
  `<name>.old-<pid>` beside a folder for a moment, and the identifier's lock is
  `.<identifier>.lock`, a file. Only `<identifier>/` folders and their `<task>/` are read.
- **A side report is never read as past**, with a note (`ReportManifest.side`: one written by
  `wlxe run --past-from DIR`, apart from the live tree DIR; wl-xpreproc writes one for a request
  covering only some of a task's runs, which by the PI's ruling never enters history or flags). A
  side tree is a tree of its own, so a live tree holds none; the note says one was found.
- **Nothing is written, and no lock taken**, in the tree read: it may be another run's `--past-from`
  live tree, which wl-xpreproc locks while it copies.
- **A report that cannot be read is left out, with a note** (`Past.notes`), never failing the run:
  an old report does not stop a new one. A block's `numbers.json` that cannot be read leaves that
  block's numbers out alone.

Each `PastSession` read from a tree carries its `report.json` and each `numbers.json` it read as an
`Input` (role `past_report`, its path relative to the reports root, its size, mtime and sha256 of the
bytes read). For each report a flag compared, the runner lists the `report.json` and the
`numbers.json` the compared value came from, so a re-run with different numbers changes the inputs.
wl.works re-runs a file's history oldest first (its ask W1) because each report's flags read the
reports before it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from wl_xeval.report import (MANIFEST, REPORT, BlockNumbers, Input, ReportManifest, TaskReport, _component,
                             _relative)

__all__ = ["PastSession", "ThisSession", "Past", "read_past", "NOTE_CHARS"]

#: How much of a reader's error a note keeps: an engineering default, so a long validation error
#: cannot outgrow the manifest's bound.
NOTE_CHARS = 200

#: A folder `write_tree` leaves for a moment beside the one it replaces.
_TRANSIENT = re.compile(r"\.(partial|old)-\d+$")


@dataclasses.dataclass(frozen=True)
class PastSession:
    """One earlier session's report on the task: its file, when it was, and what it said.
    `report_input` is its `report.json` as read, and `numbers_inputs` each block's `numbers.json`,
    when it was read from a tree."""

    identifier: str
    session_datetime: dt.datetime | None
    manifest: ReportManifest
    report: TaskReport
    numbers: Mapping[str, BlockNumbers]
    report_input: Input | None = None
    numbers_inputs: Mapping[str, Input] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ThisSession:
    """This session, as far as its run has gone, for a block that reads it (`history`): the
    version of the declaration it runs under, the numbers of the task's other blocks, and whether
    its report is a side report (`wlxe run --past-from`, `ReportManifest.side`), which no later
    session's past will hold. The runner hands a block that `runs_last` every other block's numbers
    that were written; every other block, none."""

    declaration_version: str | None = None
    numbers: Mapping[str, BlockNumbers] = dataclasses.field(default_factory=dict)
    side: bool = False


@dataclasses.dataclass(frozen=True)
class Past:
    """Earlier sessions on one task, in no particular order until asked, a note for each report
    that could not be read, and this session as far as its run has gone."""

    past: tuple[PastSession, ...] = ()
    notes: tuple[str, ...] = ()
    this_session: ThisSession = dataclasses.field(default_factory=ThisSession)

    @classmethod
    def empty(cls) -> Past:
        """A past holding no sessions."""
        return cls(())

    def sessions(self, before: dt.datetime | None = None, *, include_demo: bool = False) -> list[PastSession]:
        """The sessions dated before `before` (every dated one when None), oldest first, demos
        only when `include_demo`. A session with no date is never before anything, so it is left
        out."""
        dated = [session for session in self.past if session.session_datetime is not None
                 and (before is None or session.session_datetime < before)
                 and (include_demo or not session.manifest.demo)]
        return sorted(dated, key=lambda session: session.session_datetime)

    def values(self, metric: str, block_version: int, before: dt.datetime | None) -> list[tuple[str, float]]:
        """`metric` (`<block>.<metric>`) in each session before `before` whose block gave it at
        `block_version`, as `(identifier, value)`, oldest first. A session without a value is
        left out, and so is a demo. **An undated session (`before` None) has no earlier session**:
        it is before nothing and after nothing, as the runner's flags hold it (`UNDATED_NOTE`),
        so none is returned, never every dated one (the final review's Minor 3)."""
        if before is None:
            return []
        block, _, name = metric.partition(".")
        history = []
        for session in self.sessions(before):
            numbers = session.numbers.get(block)
            if numbers is None or numbers.block_version != block_version:
                continue
            value = numbers.metrics.get(name)
            if value is not None:  # `BlockNumbers` holds no NaN or infinity: it writes them null
                history.append((session.identifier, float(value)))
        return history


def _note(path: str, error: Exception, what: str = "it is left out") -> str:
    text = f"{type(error).__name__}: {error}".replace("\n", " ")
    if len(text) > NOTE_CHARS:
        text = text[:NOTE_CHARS] + " [cut]"
    return f"{path} could not be read, so {what}: {text}"


def _input(task: str, path: str, data: bytes, stat) -> Input:
    """A past report's file as read: `path` relative to the reports root, and the sha256 of `data`."""
    return Input(role="past_report", task=task, path=path, size=len(data),
                 mtime_utc=dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc),
                 sha256=hashlib.sha256(data).hexdigest())


def _rank(manifest: ReportManifest) -> tuple:
    return -1 if manifest.activation_id is None else manifest.activation_id, manifest.created_at


def _kept(found: list[tuple[Path, ReportManifest]]) -> list[tuple[Path, ReportManifest]]:
    """Of the manifests (each with its folder) sharing `(session_datetime, montage_id)` and being
    a demo or not, the one of highest `activation_id` (none below 0), then latest `created_at`, in
    the order first met. (The undated share one key too; `Past.sessions` never returns them.)"""
    best: dict[tuple, tuple[Path, ReportManifest]] = {}
    for child, manifest in found:
        key = (manifest.session_datetime, manifest.montage_id, manifest.demo)
        if key not in best or _rank(manifest) > _rank(best[key][1]):
            best[key] = (child, manifest)
    return list(best.values())


def read_past(reports_root: Path, subject: str, task: str, *, include_demo: bool = False) -> Past:
    """The reports of `subject` on `task` under `reports_root`, as the module's docstring says. A
    root or subject with no reports gives an empty past."""
    root = Path(reports_root)
    folder = root / _component("subject", subject)
    task = _component("task", task)
    if not folder.is_dir():
        return Past.empty()
    notes: list[str] = []
    found: list[tuple[Path, ReportManifest]] = []
    for child in sorted(folder.iterdir()):
        path = child / MANIFEST
        # The lock is a file and so holds no manifest; nor yet does a folder whose first write is
        # under way.
        if _TRANSIENT.search(child.name) or not path.is_file():
            continue
        try:
            manifest = ReportManifest.model_validate_json(path.read_bytes())
        except (OSError, ValidationError) as error:
            notes.append(_note(f"{subject}/{child.name}/{MANIFEST}", error))
            continue
        if manifest.side:
            notes.append(f"{subject}/{child.name} is a side report, so it is never read as past")
            continue
        if manifest.subject == subject and (include_demo or not manifest.demo):
            found.append((child, manifest))
    sessions = []
    for child, manifest in _kept(found):
        if not any(row.task == task and row.status == "analyzed" for row in manifest.tasks):
            continue
        where = f"{subject}/{child.name}/{task}"
        task_folder = child / task
        try:
            data = (task_folder / REPORT).read_bytes()
            stat = (task_folder / REPORT).stat()
            report = TaskReport.model_validate_json(data)
        except (OSError, ValidationError) as error:
            notes.append(_note(f"{where}/{REPORT}", error))
            continue
        numbers, numbers_inputs = {}, {}
        for entry in report.blocks:
            if entry.numbers is None:
                continue
            try:
                path = task_folder.joinpath(*_relative(entry.numbers).parts)
                raw, raw_stat = path.read_bytes(), path.stat()
                numbers[entry.name] = BlockNumbers.model_validate_json(raw)
            except (OSError, ValueError) as error:
                notes.append(_note(f"{where}/{entry.numbers}", error, "its numbers are left out"))
                continue
            numbers_inputs[entry.name] = _input(task, f"{where}/{entry.numbers}", raw, raw_stat)
        sessions.append(PastSession(manifest.identifier, manifest.session_datetime, manifest, report, numbers,
                                    _input(task, f"{where}/{REPORT}", data, stat), numbers_inputs))
    return Past(tuple(sessions), tuple(notes))
