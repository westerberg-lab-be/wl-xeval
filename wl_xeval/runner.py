"""The run: one file's tasks, each task's blocks, written into the report tree.

The plan's "The run". `run` analyzes every task the file records, or only `task` (wl.works' ask 1):

1. For each task it finds `tasks/<task>/analysis.toml` in wl-xtasks. With none, the task is
   `no_declaration`; with one the checks refuse, `declaration_refused`, with the lines; with no
   trials left in its selected runs, `no_trials`. None of the three runs a block.
2. Each block the declaration uses runs through `run_block` (wl-xonline's ask XE5), the one place a
   block's failure is isolated: unmet `needs` and `Skip` give `skipped` with the reason, any other
   exception `failed` with its type and message, the traceback in the block's numbers' notes, and
   the other blocks still run. A block declared `when = "online"` is wl-xonline's and is reported
   `skipped` here; `offline` and `both` run (XE1).
3. Figures are rendered to PNG (`figures.render_png`, imported when a figure is first drawn, so a
   command that draws nothing never loads matplotlib).
   A file over its bound (`report.BOUNDS`) fails its block, saying which bound, and is not written.
4. Under the identifier's lock, each task's folder is replaced whole, and only its own, then the
   manifest is rewritten with those tasks' rows merged over the rows it held: a run of task A never
   drops task B's report.

**Expectations and flags are T6's** (`wl_xeval/expectations.py`, `wl_xeval/flags.py`, and
`past.read_past`, the plan's Task 6, which wires them in here). Until then a declaration that holds
an expectation or watches a metric is refused by `Unwired`, never reported with its expectations
silently dropped, and the animal's past is read by a `read_past` the caller passes; without one,
the import of T6's raises.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import traceback
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from pydantic import BaseModel, ValidationError

from wl_xeval import __version__, blocks
from wl_xeval.blocks import Block, Figure, Skip, result_problems
from wl_xeval.declaration import DeclarationError, declaration_path, load
from wl_xeval.library import library_keys
from wl_xeval.past import Past
from wl_xeval.report import (NUMBERS, REPORT, BlockEntry, BlockNumbers, DeclarationRef, ExcludedRun, FigureEntry,
                             Input, ReportManifest, ReportTooLarge, TaskEntry, TaskReport, WlXeval, bound_problem,
                             dump, locked, merge_manifest, read_manifest, write_manifest, write_tree)
from wl_xeval.session import SessionView, TaskSlice

__all__ = ["Provenance", "Unwired", "NEED_REASONS", "unmet_needs", "run_block", "run"]

#: Why each need goes unmet, as a skipped block's reason says it.
NEED_REASONS: Mapping[str, str] = {
    "trials": "no trials in this task's selected runs",
    "events": "no strobed events in this task's trials",
    "eye_events": "no eye data in this file",
    "pupil": "no pupil data in this file",
    "units": "no units in this file (the neural blocks wait on wl-preproc's ephys and reader; phase 2)",
    "rf": "no receptive-field map in this file (phase 2)",
}

#: How much of a failed block's traceback its notes keep (the end, where the error is), and of its
#: message the reason keeps. Engineering defaults, so a runaway message cannot outgrow the files'
#: bounds; what is cut is said.
TRACEBACK_CHARS = 20_000
REASON_CHARS = 2_000


@dataclasses.dataclass(frozen=True)
class Provenance:
    """The commits a run read: wl-xeval's own and wl-xtasks', as the job that pulled them passes."""

    wl_xeval_commit: str | None = None
    wl_xtasks_commit: str | None = None


class Unwired(RuntimeError):
    """A part of the run another task writes is asked for before it exists."""


def _clip(text: str, limit: int, *, keep_end: bool = False) -> str:
    if len(text) <= limit:
        return text
    cut = len(text) - limit
    return (f"[{cut} characters cut] " + text[-limit:]) if keep_end else (text[:limit] + f" [{cut} characters cut]")


def unmet_needs(block: type[Block], task: TaskSlice) -> list[str]:
    """The reason for each of `block`'s needs this task's slice cannot meet, in `NEED_REASONS`' order."""
    eye = task.session.eye
    met = {"trials": len(task.trials) > 0, "events": len(task.events) > 0,
           "eye_events": eye is not None and bool(eye.detections), "pupil": eye is not None and bool(eye.pupil),
           "units": False, "rf": False}
    return [reason for need, reason in NEED_REASONS.items() if need in block.needs and not met[need]]


def _failed_numbers(block: type[Block], settings: Mapping, notes: list[str]) -> BlockNumbers:
    return BlockNumbers(block=block.name, block_version=block.version, settings=dict(settings),
                        metrics={key: None for key in block.metrics},
                        units={key: metric.unit for key, metric in block.metrics.items()}, notes=notes)


def run_block(block: type[Block], task: TaskSlice, settings: Mapping, past: Past
              ) -> tuple[BlockEntry, BlockNumbers | None, tuple[Figure, ...]]:
    """Run one block on one task's slice, isolated: never raises for the block's own failing. Its
    entry, its numbers (present when it ran or failed in its `run`) and its figures, unrendered."""
    numbers_file = f"{block.name}/{NUMBERS}"

    def entry(status: str, reason: str = "", numbers: bool = False, figures: Iterable[Figure] = ()) -> BlockEntry:
        return BlockEntry(name=block.name, version=block.version, status=status, reason=reason,
                          numbers=numbers_file if numbers else None,
                          figures=[FigureEntry(name=figure.name, title=figure.title, alt=figure.alt,
                                               file=f"{block.name}/{figure.name}.png") for figure in figures])

    missing = unmet_needs(block, task)
    if missing:
        return entry("skipped", "; ".join(missing)), None, ()
    try:
        resolved: BaseModel = block.Settings.model_validate(dict(settings))
    except ValidationError as error:
        return entry("failed", _clip(f"its settings are refused: {error}", REASON_CHARS)), None, ()
    written = resolved.model_dump(mode="json")
    try:
        result = block().run(task, resolved, past)
    except Skip as skip:
        return entry("skipped", _clip(str(skip) or "the block skipped without a reason", REASON_CHARS)), None, ()
    except Exception as error:
        notes = [_clip(traceback.format_exc(), TRACEBACK_CHARS, keep_end=True)]
        return (entry("failed", _clip(f"{type(error).__name__}: {error}", REASON_CHARS), numbers=True),
                _failed_numbers(block, written, notes), ())
    problems = result_problems(block, result)
    if problems:
        return entry("failed", _clip("; ".join(problems), REASON_CHARS)), None, ()
    try:
        numbers = BlockNumbers(block=block.name, block_version=block.version, settings=written,
                               metrics=dict(result.metrics),
                               units={key: metric.unit for key, metric in block.metrics.items()},
                               tables={name: table.rows() for name, table in result.tables.items()},
                               notes=list(result.notes))
        dump(numbers)  # what cannot be written as strict JSON fails here, isolated, not in the writer
    except (ValidationError, TypeError, ValueError) as error:
        return entry("failed", _clip(f"its result cannot be written: {error}", REASON_CHARS)), None, ()
    return entry("ran", numbers=True, figures=result.figures), numbers, tuple(result.figures)


def _stat_input(role: str, path: Path, recorded: str, task: str | None, hashed: bool) -> Input:
    """An input by its recorded path, size, mtime and (when `hashed`) sha256. A folder's size is
    its files' sum and its mtime their latest."""
    if path.is_dir():
        stats = [item.stat() for item in sorted(path.rglob("*")) if item.is_file()]
        size, mtime = sum(stat.st_size for stat in stats), max((stat.st_mtime for stat in stats), default=0.0)
    else:
        stat = path.stat()
        size, mtime = stat.st_size, stat.st_mtime
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if hashed else None
    return Input(role=role, task=task, path=recorded, size=size,
                 mtime_utc=dt.datetime.fromtimestamp(mtime, dt.timezone.utc), sha256=digest)


def _render_default(figure) -> bytes:
    from wl_xeval.figures import render_png  # here, not at the top: only a run that draws loads matplotlib

    return render_png(figure)


def _past_default(reports_root: Path, subject: str, task: str) -> Past:
    from wl_xeval.past import read_past  # T6's; until it is written this raises

    return read_past(reports_root, subject, task)


@dataclasses.dataclass
class _Task:
    row: TaskEntry
    files: dict[str, bytes] | None
    inputs: list[Input]


def _analyze(view: SessionView, slice_: TaskSlice, *, xtasks_root: Path, reports_root: Path,
             keys: frozenset[str] | None, registry: Mapping[str, type[Block]], render: Callable,
             read_past: Callable, stamp: dict) -> _Task:
    """One task: its row, its folder's files (None for no folder) and the inputs read for it."""
    name = slice_.task
    notes = [] if keys is not None else ["no library was given, so the declaration's citation keys were not checked"]

    def row(status: str, reason: str = "", **more) -> TaskEntry:
        return TaskEntry(task=name, status=status, reason=reason, notes=notes, **stamp, **more)

    try:
        path = declaration_path(xtasks_root, name)
    except ValueError:
        return _Task(row("no_declaration", "its name breaks the name rule, so no declaration can be named by it"),
                     None, [])
    relative = path.relative_to(xtasks_root).as_posix()
    if not path.is_file():
        return _Task(row("no_declaration", f"wl-xtasks holds no {relative}"), None, [])
    inputs = [_stat_input("declaration", path, relative, name, hashed=True)]
    try:
        loaded = load(path, library_keys=keys, registry=registry)
    except DeclarationError as refused:
        return _Task(row("declaration_refused", f"{relative} is refused", lines=refused.lines), None, inputs)
    if len(slice_.trials) == 0:
        return _Task(row("no_trials", NEED_REASONS["trials"]), None, inputs)
    declaration = loaded.declaration
    if declaration.expectations or declaration.flags.watch or any(
            use.flags is not None and use.flags.watch for use in declaration.blocks):
        raise Unwired(f"{relative} holds expectations or watched metrics, which T6 (wl_xeval/expectations.py, "
                      "wl_xeval/flags.py) judges; not yet written")

    past = read_past(reports_root, view.identity.subject, name)
    files: dict[str, bytes] = {}
    entries: list[BlockEntry] = []
    for use in declaration.blocks:
        block = registry[use.name]
        if use.when == "online":
            entries.append(BlockEntry(name=block.name, version=block.version, status="skipped",
                                      reason='when = "online": wl-xonline runs it live, during the session'))
            continue
        entry, numbers, figures = run_block(block, slice_, use.settings, past)
        block_files: dict[str, bytes] = {}
        problems: list[str] = []
        if numbers is not None:
            block_files[entry.numbers] = dump(numbers)
        for figure, listed in zip(figures, entry.figures, strict=True):
            try:
                block_files[listed.file] = bytes(render(figure.figure))
            except Exception as error:
                problems.append(f"figure {figure.name!r} could not be rendered: {type(error).__name__}: {error}")
        problems += [problem for name_, data in block_files.items() if (problem := bound_problem(name_, data))]
        if problems:
            entry = entry.model_copy(update={"status": "failed", "reason": _clip("; ".join(problems), REASON_CHARS),
                                             "figures": [], "numbers": None})
            block_files = {}
        files.update(block_files)
        entries.append(entry)
    run_numbers = set(slice_.run_numbers)
    hashes = sorted({str(value) for number, value in zip(view.runs["run_number"], view.runs["task_hash"], strict=True)
                     if int(number) in run_numbers and value is not None})
    report = TaskReport(task=name, task_hashes=hashes, runs=sorted(run_numbers),
                        declaration=DeclarationRef(path=relative, version=loaded.version), blocks=entries)
    files[REPORT] = dump(report)
    return _Task(row("analyzed", report=f"{name}/{REPORT}"), files, inputs)


def _file_inputs(view: SessionView, source_path: Path | None) -> list[Input]:
    if source_path is None:
        return []
    role = view.identity.source
    if role not in ("nwb", "rig_record"):
        raise ValueError(f"a {role!r} view is read from no file, so none can be recorded as its input")
    return [_stat_input(role, Path(source_path), str(source_path), None, hashed=False)]


def run(view: SessionView, *, xtasks_root: Path, reports_root: Path, library: Path | None,
        runs: Iterable[int] | None = None, provenance: Provenance, task: str | None = None,
        source_path: Path | None = None, registry: Mapping[str, type[Block]] | None = None,
        render: Callable | None = None, read_past: Callable[[Path, str, str], Past] | None = None,
        now: dt.datetime | None = None) -> Path:
    """Analyze the file `view` (each task, or only `task`) into `<reports_root>/<subject>/<identifier>/`,
    and return that folder. `library` is wl-xcon's `library.bib`, or None to skip the citation check;
    `runs` selects run numbers; `source_path` is the file read, recorded as an input; `now` fixes
    `created_at`."""
    xtasks_root, reports_root = Path(xtasks_root), Path(reports_root)
    registry = blocks.BLOCKS if registry is None else registry  # read now, as `declaration.check` reads it
    keys = None if library is None else library_keys(library)
    recorded = view.tasks()
    if task is not None and task not in recorded:
        raise ValueError(f"the file records no task {task!r}; it records {', '.join(recorded) or 'none'}")
    chosen = recorded if task is None else [task]
    created = now or dt.datetime.now(dt.timezone.utc)
    xeval = WlXeval(version=__version__, commit=provenance.wl_xeval_commit)
    stamp = {"run_at": created, "wl_xeval": xeval, "wl_xtasks_commit": provenance.wl_xtasks_commit}
    selected = None if runs is None else [int(number) for number in runs]

    done: list[_Task] = []
    excluded: list[ExcludedRun] = []
    for name in chosen:
        slice_ = view.for_task(name, runs=selected)
        excluded += [ExcludedRun(run_number=item.run_number, task=name, reason=item.reason) for item in slice_.excluded]
        done.append(_analyze(view, slice_, xtasks_root=xtasks_root, reports_root=reports_root, keys=keys,
                             registry=registry, render=render or _render_default,
                             read_past=read_past or _past_default, stamp=stamp))
    problems = [problem for item in done for name_, data in (item.files or {}).items()
                if (problem := bound_problem(f"{item.row.task}/{name_}", data))]
    if problems:
        raise ReportTooLarge("; ".join(problems))

    identity = view.identity
    manifest = ReportManifest(
        identifier=identity.identifier, subject=identity.subject, session_id=identity.session_id,
        session_datetime=identity.session_datetime, rig=identity.rig, montage_id=identity.montage_id,
        activation_id=identity.activation_id, supersedes_activation_id=identity.supersedes_activation_id,
        demo=identity.demo, source=identity.source, synthetic=list(identity.synthetic),
        inputs=_file_inputs(view, source_path) + [item for one in done for item in one.inputs], wl_xeval=xeval,
        wl_xtasks_commit=provenance.wl_xtasks_commit, created_at=created, tasks=[item.row for item in done],
        excluded=excluded, notes=[*view.notes, *view.task_notes()])
    with locked(reports_root, identity.subject, identity.identifier):
        for item in done:
            write_tree(reports_root, identity.subject, identity.identifier, item.files, task=item.row.task)
        merged = merge_manifest(read_manifest(reports_root, identity.subject, identity.identifier), manifest,
                                set(chosen))
        write_manifest(reports_root, identity.subject, identity.identifier, merged)
    return reports_root / identity.subject / identity.identifier
