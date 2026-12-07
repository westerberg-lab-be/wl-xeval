"""The report tree: its models, its one JSON writer, its atomic writes, its bounds, its schemas.

The plan's "The report tree", published for wl.works (its design for wl-xeval's reports,
`docs/superpowers/specs/2026-12-06-base-analyses-on-wl-works-design.md` section 10, at wl.works
`8740b10e`, approved by the PI 2026-12-06):

    <reports root>/<subject>/<nwb identifier>/
      manifest.json                           ReportManifest
      <task name>/report.json                 TaskReport
      <task name>/<block name>/numbers.json   BlockNumbers
      <task name>/<block name>/<figure name>.png

**A task's folder is replaced whole, and only its own** (wl.works' ask 1). `write_tree(...,
task=name)` builds the folder beside itself as `<task>.partial-<pid>`, renames the one in place to
`<task>.old-<pid>`, renames the new one in, and removes the old: a reader sees the old folder, the
new one, or for a moment none, never half of one. Every other task's folder is left as it was.
`write_manifest` then replaces `manifest.json` (written beside it and renamed over it), its rows for
the tasks just run merged over the rows it held (`merge_manifest`), under a lock on the identifier
(`locked`), so two runs of two tasks of one file do not lose each other's row. Without `task`,
`write_tree` replaces the identifier's whole folder the same way.

**The identifier's lock is a contract with wl-xpreproc** (its P3, the behaviour job): an exclusive
`flock` on `<root>/<subject>/.<identifier>.lock`, held by a run only while it writes the tree and
the manifest, and never held when `wlxe` exits, so wl-xpreproc takes it again after `wlxe` exits
to copy the tree whole. A run takes it in its `--reports` tree alone, never in the `--past-from`
tree it reads (a reader never takes it: a folder is replaced by renames, and `read_past` reads
none half-written).

**A side report** (`ReportManifest.side`, written by `wlxe run --past-from DIR`) reads its past
from the live tree DIR and is written apart from it. `read_past` never reads one as past, and a run
refuses to merge a side report's manifest with a live one's, either way.

**Strict JSON** (the plan's Review Focus 5): every file is written by `dump`, which turns NaN and
infinity into null and numpy scalars into Python numbers, then refuses anything else that is not
plain JSON (`allow_nan=False`).

**Bounds** (wl.works' ask 3). Each file of the tree has a byte bound, stated in its schema as
`x-max-bytes` and in `BOUNDS`. A writer refuses a file over its bound whole, naming the bound
(`ReportTooLarge`), and never cuts it. The bounds are engineering defaults, not measurements: each
is set from the sizes measured by `tools/measure_report_sizes.py` (committed in
`docs/measurements/2026-12-06-report-sizes/`) with headroom, as that file says.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import math
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = ["MANIFEST_MAX_BYTES", "REPORT_MAX_BYTES", "NUMBERS_MAX_BYTES", "FIGURE_MAX_BYTES", "BOUNDS",
           "MANIFEST", "REPORT", "NUMBERS", "ReportTooLarge", "Input", "WlXeval", "TaskEntry", "ExcludedRun",
           "ReportManifest", "FigureEntry", "BlockEntry", "BlockNumbers", "BasisModel", "ExpectationResult",
           "FlagResult", "DeclarationRef", "TaskReport", "plain_json", "dump", "bound_problem", "write_tree",
           "write_manifest", "read_manifest", "merge_manifest", "locked", "export_schemas", "SCHEMA_FILES"]

MANIFEST = "manifest.json"
REPORT = "report.json"
NUMBERS = "numbers.json"

#: The byte bounds: engineering defaults, each a large shape measured by
#: `tools/measure_report_sizes.py` with headroom (`docs/measurements/2026-12-06-report-sizes/`):
#: - `manifest.json`: 57,477 bytes for 6 tasks refused at 30 lines, 60 past reports and 20 notes;
#:   256 KiB is 4.5 times that.
#: - `report.json`: 86,005 bytes for 12 failed blocks of 3 figures, 30 expectations and 30 flags;
#:   256 KiB is 3 times that.
#: - `numbers.json`: `reaction_times`' per-trial table measured 213 to 228 bytes a trial on the
#:   fixture sessions, the sessions' whole trials table 341 to 1,202; at 5,000 trials (an assumed
#:   long session) that is 1.1 MB and 6.0 MB, and 8 MiB holds both.
#: - a figure: 184,129 bytes at 150 dpi and 405,585 at 300 for a page-column figure of 5,000
#:   points; 2 MiB is 5 times the larger.
#: wl.works' 64 KiB cap is on its `POST /jobs` and `PUT /positions` answers, not on these files;
#: its plan 18b sets its pulling cap from these bounds.
MANIFEST_MAX_BYTES = 256 * 1024
REPORT_MAX_BYTES = 256 * 1024
NUMBERS_MAX_BYTES = 8 * 1024 * 1024
FIGURE_MAX_BYTES = 2 * 1024 * 1024

#: Each file kind of the tree, the name of its bound, and the bound.
BOUNDS: Mapping[str, tuple[str, int]] = {
    MANIFEST: ("MANIFEST_MAX_BYTES", MANIFEST_MAX_BYTES),
    REPORT: ("REPORT_MAX_BYTES", REPORT_MAX_BYTES),
    NUMBERS: ("NUMBERS_MAX_BYTES", NUMBERS_MAX_BYTES),
    ".png": ("FIGURE_MAX_BYTES", FIGURE_MAX_BYTES),
}


class ReportTooLarge(ValueError):
    """A file of the tree is over its bound, and is refused whole."""


def _bounded(name: str, bound: int, what: str) -> dict:
    return {"x-max-bytes": bound, "description": (
        f"{what} At most {bound} bytes ({name}, an engineering default): a writer refuses a larger file whole, "
        "never cutting it.")}


# ---------------------------------------------------------------------------
# Plain JSON
# ---------------------------------------------------------------------------

def plain_json(value: Any) -> Any:
    """`value` as plain JSON values, recursively: numpy scalars and arrays as Python values and
    lists, NaN and infinity as None, tuples as lists, dates as ISO text."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_json(item) for item in value]
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


def dump(model: BaseModel) -> bytes:
    """`model` as strict JSON bytes: UTF-8, compact, its fields in order, a newline at the end. A
    missing number is null, never NaN; anything that is not plain JSON raises."""
    data = plain_json(model.model_dump(mode="json", by_alias=True))
    return (json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _tag(name: str) -> Any:
    return Field(f"wl-xeval/{name}/1", alias="schema")


class Input(_Model):
    """A file a report was built from. `task` is the task it was read for; None for the file
    analyzed. A declaration and a past report are hashed (`sha256`, hex). The analyzed file is
    recorded by path, size and mtime, the fallback wl.works' Plan 18 section 2.2 names (ask W1);
    a rig record's folder by the sum of its files' sizes and the latest of their mtimes. A past
    report's path is relative to the tree the past was read from: the reports root, or for a side
    report (`ReportManifest.side`) the live tree its `--past-from` named."""

    role: Literal["nwb", "rig_record", "declaration", "past_report"]
    task: str | None = None
    path: str
    size: int
    mtime_utc: dt.datetime
    sha256: str | None = None


class WlXeval(_Model):
    version: str
    commit: str | None = None


class TaskEntry(_Model):
    """One task the file records, what became of it, and when and by what it was last run.
    `report` is its `report.json`, relative to the identifier's folder; `lines` are a refused
    declaration's problems, one a line."""

    task: str
    status: Literal["analyzed", "no_declaration", "declaration_refused", "no_trials"]
    report: str | None = None
    reason: str = ""
    lines: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    run_at: dt.datetime
    wl_xeval: WlXeval
    wl_xtasks_commit: str | None = None


class ExcludedRun(_Model):
    run_number: int
    task: str
    reason: Literal["marked_bad", "not_selected"]


class ReportManifest(_Model):
    """The file's identity, its inputs and what became of each task it records. The provenance and
    `created_at` here are the last run's; each task's row keeps its own."""

    model_config = ConfigDict(json_schema_extra=_bounded(
        "MANIFEST_MAX_BYTES", MANIFEST_MAX_BYTES,
        "A file's report manifest, manifest.json: its identity, its inputs and what became of each task it records. "
        "The provenance and created_at at its top are the last run's; each task's row keeps its own."))

    schema_: Literal["wl-xeval/report_manifest/1"] = _tag("report_manifest")
    identifier: str
    subject: str
    session_id: str
    session_datetime: dt.datetime | None = None
    rig: str | None = None
    montage_id: str | None = None
    activation_id: int | None = None
    supersedes_activation_id: int | None = None
    demo: bool
    side: bool = Field(False, description=(
        "A side report: written by `wlxe run --past-from DIR` apart from the live tree DIR, whose reports its history "
        "reads. wl-xpreproc writes one for a request covering only some of a task's runs (the PI's ruling, "
        "2026-12-07). A side report raises no flags (its task reports' flags are empty and their flag_notes say "
        "\"flags are not raised on a report covering only some runs\"), is never read as any session's past, and "
        "is never merged with a live report's manifest."))
    source: Literal["nwb", "rig_record", "sim", "live_stream"]
    synthetic: list[str] = Field(default_factory=list)
    inputs: list[Input] = Field(default_factory=list)
    wl_xeval: WlXeval
    wl_xtasks_commit: str | None = None
    created_at: dt.datetime
    tasks: list[TaskEntry] = Field(default_factory=list)
    excluded: list[ExcludedRun] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FigureEntry(_Model):
    """A figure's title, alt text and PNG `file`, relative to the task's folder."""

    model_config = ConfigDict(json_schema_extra=_bounded(
        "FIGURE_MAX_BYTES", FIGURE_MAX_BYTES, "A block's figure: its title, alt text and PNG file, relative to "
        "the task's folder; the bound is the PNG file's."))

    name: str
    title: str
    alt: str
    file: str


class BlockEntry(_Model):
    """A block's outcome. `numbers` is its `numbers.json`, relative to the task's folder: present
    when it ran, and when it failed (its notes then hold the traceback)."""

    name: str
    version: int
    status: Literal["ran", "skipped", "failed"]
    reason: str = ""
    numbers: str | None = None
    figures: list[FigureEntry] = Field(default_factory=list)


class BlockNumbers(_Model):
    """A block's numbers, with each metric's unit beside it (wl.works' ask 2), so one file is read
    for a metric's value, unit and block version."""

    model_config = ConfigDict(json_schema_extra=_bounded(
        "NUMBERS_MAX_BYTES", NUMBERS_MAX_BYTES, "A block's numbers, numbers.json, with each metric's unit beside "
        "it and the block's version."))

    schema_: Literal["wl-xeval/block_numbers/1"] = _tag("block_numbers")
    block: str
    block_version: int
    settings: dict[str, Any] = Field(default_factory=dict)
    #: Each metric as its block gave it: **a count stays a whole number** (`"n_trials": 78`, not
    #: `78.0`; the final review's Minor 8), any other number a float, and None for none. `int`
    #: comes first so pydantic keeps an int an int.
    metrics: dict[str, int | float | None]
    units: dict[str, str]
    tables: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @field_validator("settings", "metrics", "tables", mode="before")
    @classmethod
    def _plain(cls, value: Any) -> Any:
        return plain_json(value)

    @model_validator(mode="after")
    def _a_unit_for_each_metric(self) -> BlockNumbers:
        if set(self.units) != set(self.metrics):
            raise ValueError(f"units name {sorted(self.units)}, metrics {sorted(self.metrics)}; each metric has one "
                             "unit")
        return self


class BasisModel(_Model):
    kind: Literal["citation", "pi_rule", "engineering"]
    keys: list[str] = Field(default_factory=list)
    date: dt.date | None = None
    text: str = ""


class ExpectationResult(_Model):
    id: str
    metric: str
    #: The metric's value and its count as its block's numbers hold them: a count whole.
    value: int | float | None = None
    n: int | float | None = None
    at_least: float | None = None
    at_most: float | None = None
    result: Literal["met", "not_met", "not_evaluable"]
    reason: str = ""
    basis: BasisModel
    note: str = ""


class FlagResult(_Model):
    metric: str
    value: float
    median: float
    scale: float
    z: float
    threshold: float
    window: int
    n_past: int
    direction: Literal["above", "below"]
    compared: list[str]


class DeclarationRef(_Model):
    """The declaration used: its path in wl-xtasks and its version."""

    path: str
    version: str


class TaskReport(_Model):
    model_config = ConfigDict(json_schema_extra=_bounded(
        "REPORT_MAX_BYTES", REPORT_MAX_BYTES, "One task's report, report.json: its blocks' outcomes, its "
        "expectations and its flags."))

    schema_: Literal["wl-xeval/task_report/1"] = _tag("task_report")
    task: str
    task_hashes: list[str]
    runs: list[int]
    declaration: DeclarationRef
    blocks: list[BlockEntry]
    expectations: list[ExpectationResult] = Field(default_factory=list)
    flags: list[FlagResult] = Field(default_factory=list)
    flag_notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Bounds and writing
# ---------------------------------------------------------------------------

def bound_problem(name: str, data: bytes) -> str | None:
    """Why the tree's file `name` (a path in the tree; its last part decides its kind) cannot be
    written with `data`, or None when it can. A kind the tree does not hold is refused too."""
    leaf = PurePosixPath(name).name
    kind = leaf if leaf in BOUNDS else PurePosixPath(leaf).suffix
    if kind not in BOUNDS:
        return f"{name}: the report tree holds no file of this kind ({', '.join(BOUNDS)})"
    label, bound = BOUNDS[kind]
    if len(data) > bound:
        return f"{name} is {len(data)} bytes, over its bound {label} ({bound} bytes)"
    return None


def _component(what: str, text: str) -> str:
    """`text` as one folder name, or `ValueError`."""
    if (not isinstance(text, str) or not text or text in {".", ".."} or "/" in text or "\\" in text
            or "\0" in text or text.startswith(".")):
        raise ValueError(f"{what} {text!r} cannot name a folder")
    return text


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{name!r} is not a path inside the tree")
    return path


def _refuse_oversize(files: Mapping[str, bytes]) -> None:
    problems = [problem for name, data in sorted(files.items()) if (problem := bound_problem(name, data))]
    if problems:
        raise ReportTooLarge("; ".join(problems))


def write_tree(root: Path, subject: str, identifier: str, files: Mapping[str, bytes] | None, *,
               task: str | None = None) -> Path:
    """Replace `<root>/<subject>/<identifier>` (or, given `task`, only its `<task>` folder) whole
    with `files`, each by its path inside that folder; `None` removes the folder. Every file is held
    to its bound before anything is written. Returns the folder."""
    parent = Path(root) / _component("subject", subject)
    name = _component("identifier", identifier)
    if task is not None:
        parent, name = parent / name, _component("task", task)
    folder = parent / name
    if files is not None:
        paths = {name_: _relative(name_) for name_ in files}
        _refuse_oversize(files)
    parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    partial = parent / f"{name}.partial-{pid}"
    old = parent / f"{name}.old-{pid}"
    for leftover in (partial, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    if files is not None:
        partial.mkdir()
        for name_, data in files.items():
            target = partial.joinpath(*paths[name_].parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    had = folder.exists()
    if had:
        os.replace(folder, old)
    if files is not None:
        try:
            os.replace(partial, folder)
        except BaseException:
            if had:
                os.replace(old, folder)
            shutil.rmtree(partial, ignore_errors=True)
            raise
    if had:
        shutil.rmtree(old)
    return folder


def write_manifest(root: Path, subject: str, identifier: str, manifest: ReportManifest) -> Path:
    """Replace `<root>/<subject>/<identifier>/manifest.json` with `manifest`, held to its bound,
    written beside it and renamed over it."""
    folder = Path(root) / _component("subject", subject) / _component("identifier", identifier)
    data = dump(manifest)
    _refuse_oversize({MANIFEST: data})
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{MANIFEST}.partial-{os.getpid()}"
    partial.write_bytes(data)
    try:
        os.replace(partial, folder / MANIFEST)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return folder / MANIFEST


def read_manifest(root: Path, subject: str, identifier: str) -> ReportManifest | None:
    """The manifest under the identifier's folder, or None when there is none yet."""
    path = Path(root) / _component("subject", subject) / _component("identifier", identifier) / MANIFEST
    if not path.is_file():
        return None
    return ReportManifest.model_validate_json(path.read_bytes())


def _merged(old: Sequence[Any], new: Sequence[Any], key, tasks: set[str]) -> list[Any]:
    """`old`'s items for tasks not in `tasks`, in place, and `new`'s for those in it; a task met
    first in `new` goes after the others, in `new`'s order."""
    kept, placed = [], set()
    for item in old:
        task = key(item)
        if task not in tasks:
            kept.append(item)
        elif task not in placed:
            kept += [fresh for fresh in new if key(fresh) == task]
            placed.add(task)
    return kept + [item for item in new if key(item) not in placed]


def merge_manifest(old: ReportManifest | None, new: ReportManifest, tasks: set[str]) -> ReportManifest:
    """`new`, with the rows of `old` for every task not in `tasks` kept: its task rows, its
    excluded runs and its inputs read for those tasks. The file's own inputs, identity and notes
    are `new`'s."""
    if old is None:
        return new
    return new.model_copy(update={
        "tasks": _merged(old.tasks, new.tasks, lambda row: row.task, tasks),
        "excluded": _merged(old.excluded, new.excluded, lambda row: row.task, tasks),
        "inputs": [item for item in new.inputs if item.task is None]
                  + _merged([item for item in old.inputs if item.task is not None],
                            [item for item in new.inputs if item.task is not None], lambda item: item.task, tasks),
    })


@contextlib.contextmanager
def locked(root: Path, subject: str, identifier: str) -> Iterator[None]:
    """Hold the identifier's lock (`<root>/<subject>/.<identifier>.lock`, an exclusive `flock`)."""
    parent = Path(root) / _component("subject", subject)
    parent.mkdir(parents=True, exist_ok=True)
    with open(parent / f".{_component('identifier', identifier)}.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

#: The exported files, in `docs/schemas/`: each report model's JSON Schema, the declaration's, and
#: the block catalogue.
SCHEMA_FILES = ("report_manifest.json", "task_report.json", "block_numbers.json", "declaration.json", "blocks.json")


def _text(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_schemas(directory: Path) -> list[Path]:
    """Write `SCHEMA_FILES` into `directory`, and return their paths in that order."""
    from wl_xeval.blocks import catalogue
    from wl_xeval.declaration import Declaration

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    contents = dict(zip(SCHEMA_FILES, (ReportManifest.model_json_schema(), TaskReport.model_json_schema(),
                                       BlockNumbers.model_json_schema(), Declaration.model_json_schema(),
                                       catalogue()), strict=True))
    paths = []
    for name, content in contents.items():
        path = directory / name
        path.write_text(_text(content), encoding="utf-8")
        paths.append(path)
    return paths
