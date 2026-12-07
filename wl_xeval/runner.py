"""The run: one file's tasks, each task's blocks, written into the report tree.

The plan's "The run". `run` analyzes every task the file records, or only `task` (wl.works' ask 1):

1. For each task it finds `tasks/<task>/analysis.toml` in wl-xtasks. With none, the task is
   `no_declaration`; with one the checks refuse, `declaration_refused`, with the lines; with no
   trials left in its selected runs, `no_trials`. None of the three runs a block.
2. Each block the declaration uses runs through `run_block` (wl-xonline's ask XE5), the one place a
   block's failure is isolated: unmet `needs` and `Skip` give `skipped` with the reason, any other
   exception `failed` with its type and message, the traceback in the block's numbers' notes, and
   the other blocks still run. The traceback names each file from its package (`_where`), never by
   a host's folders, and draws no carets, so a failure reads the same on every host and Python and
   a report carries no one's home folder (the sample trees are committed to this public
   repository). A block declared `when = "online"` is wl-xonline's and is reported `skipped` here;
   `offline` and `both` run (XE1).
3. Figures are rendered to PNG (`figures.render_png`, imported when a figure is first drawn, so a
   command that draws nothing never loads matplotlib).
   A file over its bound (`report.BOUNDS`) fails its block, saying which bound, and is not written.
   Then the task's expectations are judged from its blocks' numbers (`expectations.evaluate`), and
   each watched metric is compared with the animal's past (`flags.flag`, against `Past.values` of the
   same block version, before this session). A demo is compared with nothing, as is a session with
   no date; each report a comparison read is listed as an input (`past_report`).
4. Under the identifier's lock, the manifest is merged and held to its bound first, so a manifest
   over it writes nothing; then each task's folder is replaced whole, and only its own, and the
   manifest is rewritten with those tasks' rows merged over the rows it held: a run of task A never
   drops task B's report.

The animal's past is read once a task, by `past.read_past` unless the caller passes its own
`read_past`, with its demos (which `Past.sessions` and `Past.values` leave out unless asked, so only
`history`'s `include_demo` sees them), and handed both to the blocks and to the flags.

**`past_from` (`wlxe run --past-from DIR`) reads the past from another tree** than the one written:
history reads the live tree DIR, and the report is written under `reports_root`, a side
tree. wl-xpreproc runs one for a request covering only some of a task's runs, which by the PI's
ruling never enters history or flags (its P3 design, 2026-12-07, §5.3). So:
- **Nothing is written into DIR, and no lock is taken there.** The past is read as every run reads
  it, without the identifier's lock (folders are replaced by renames); the lock is taken in the side
  tree alone, while writing. wl-xpreproc's own taking of the lock after `wlxe` exits cannot wait on
  this run.
- DIR must be a folder that exists, and neither it nor `reports_root` may hold the other, so the side
  report can never land in the live tree.
- The manifest says `side: true`. `read_past` never reads a side report as past, and a run refuses
  to merge a side manifest with a live one either way, so a later live run never counts it.
- **Its history shows the live tree's past and then this session, marked partial** (`history`'s
  `partial` column, an open magenta ring, and a note naming the runs it covers).
- **It raises no flags** (the PI, 2026-12-07): a side report shows numbers and history only, and
  flags come from full-session reports. Its `flags` is empty, whatever it watches, and its
  `flag_notes` says why (`SIDE_NOTE`); no past report is compared, so none is listed as an input. Its
  expectations are judged as any report's.

**A block that `runs_last` runs after the task's other blocks** and is handed their numbers, as
written, in `past.this_session` (`history` draws this session's values from them); every block is
handed the declaration's version there. The report lists the blocks in the declaration's order
whatever order they ran in. A watched metric of a neural block is
refused by the declaration's check (`declaration.NEURAL_NEEDS`), so that task alone is
`declaration_refused` and the file's other tasks run.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from pydantic import BaseModel, ValidationError

from wl_xeval import __version__, blocks
from wl_xeval.blocks import Block, Figure, Skip, result_problems
from wl_xeval.declaration import Declaration, DeclarationError, declaration_path, load
from wl_xeval.expectations import evaluate
from wl_xeval.flags import flag, watched
from wl_xeval.library import library_keys
from wl_xeval.past import Past, ThisSession, read_past as _read_past
from wl_xeval.report import (MANIFEST, NUMBERS, REPORT, BlockEntry, BlockNumbers, DeclarationRef, ExcludedRun,
                             FigureEntry, FlagResult, Input, ReportManifest, ReportTooLarge, TaskEntry, TaskReport,
                             WlXeval, bound_problem, dump, locked, merge_manifest, read_manifest, write_manifest,
                             write_tree)
from wl_xeval.session import Identity, SessionView, TaskSlice

__all__ = ["Provenance", "NEED_REASONS", "DEMO_NOTE", "UNDATED_NOTE", "SIDE_NOTE", "PAST_NOTES",
           "unmet_needs", "run_block", "run"]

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


#: The folder holding this package, from which a traceback names this package's files.
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_CAUSE = "\nThe above exception was the direct cause of the following exception:\n\n"
_CONTEXT = "\nDuring handling of the above exception, another exception occurred:\n\n"


def _where(filename: str) -> str:
    """A traceback's file, named from the nearest folder that imports it: this package's from the
    folder holding it, any other from the `sys.path` entry giving the shortest name, else by its
    name alone. A name that is no path (`<string>`) is kept."""
    path = Path(filename)
    if not path.is_absolute():
        return filename
    names = []
    for root in (_PACKAGE_ROOT, *(Path(entry).resolve() for entry in sys.path if entry)):
        if path.is_relative_to(root):
            names.append(path.relative_to(root))
    return min(names, key=lambda name: len(name.parts)).as_posix() if names else path.name


def _traceback(error: BaseException) -> str:
    """`error`'s traceback with its chain, as Python prints it but each file named by `_where`
    and no caret lines under a frame's source (Python 3.11 and 3.13 draw them differently)."""
    def lines(item: traceback.TracebackException) -> list[str]:
        if item.__cause__ is not None:
            head = [*lines(item.__cause__), _CAUSE]
        elif item.__context__ is not None and not item.__suppress_context__:
            head = [*lines(item.__context__), _CONTEXT]
        else:
            head = []
        frames = []
        for frame in item.stack:
            frames.append(f'  File "{_where(frame.filename)}", line {frame.lineno}, in {frame.name}\n')
            if frame.line:
                frames.append(f"    {frame.line.strip()}\n")
        top = ["Traceback (most recent call last):\n"] if frames else []
        return [*head, *top, *frames, *item.format_exception_only()]

    return "".join(lines(traceback.TracebackException.from_exception(error)))


@dataclasses.dataclass(frozen=True)
class Provenance:
    """The commits a run read: wl-xeval's own and wl-xtasks', as the job that pulled them passes."""

    wl_xeval_commit: str | None = None
    wl_xtasks_commit: str | None = None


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
        notes = [_clip(_traceback(error), TRACEBACK_CHARS, keep_end=True)]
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


#: The flag notes of a session compared with nothing.
DEMO_NOTE = "a demo is compared with nothing"
UNDATED_NOTE = "this session has no date, so no earlier session is compared with it"
#: The flag note of a side report (`past_from`), which raises none (the PI, 2026-12-07).
SIDE_NOTE = "flags are not raised on a report covering only some runs"
#: How many of the past's notes a task's row keeps, the rest counted: an engineering default, so a
#: tree of unreadable reports cannot outgrow the manifest's bound.
PAST_NOTES = 5


def _compare(declaration: Declaration, registry: Mapping[str, type[Block]], numbers: Mapping[str, BlockNumbers],
             past: Past, identity: Identity, side: bool = False) -> tuple[list[FlagResult], list[str], list[Input]]:
    """Each watched metric against the past: the flags, the notes, and the past reports compared (each
    `report.json` with the `numbers.json` of each block whose value it gave)."""
    if side:
        return [], [SIDE_NOTE], []
    watch = watched(declaration)
    if not watch:
        return [], [], []
    if identity.demo:
        return [], [DEMO_NOTE], []
    if identity.session_datetime is None:
        return [], [UNDATED_NOTE], []
    flags, notes, compared = [], [], {}
    for metric, settings in watch:
        block, _, name = metric.partition(".")
        value = numbers[block].metrics.get(name) if block in numbers else None
        history = past.values(metric, registry[block].version, identity.session_datetime)
        result = flag(metric, value, history, settings)
        if isinstance(result, str):
            notes.append(f"{metric}: {result}")
        else:
            flags.append(result)
        if value is not None:
            for identifier, _ in history[-settings.window:]:
                compared.setdefault(identifier, set()).add(block)
    inputs = []
    for session in past.sessions(identity.session_datetime):
        if session.identifier in compared and session.report_input is not None:
            inputs.append(session.report_input)
            # A value compared came from a numbers file read, so each block compared has its input.
            inputs += [session.numbers_inputs[block] for block in sorted(compared[session.identifier])]
    return flags, notes, inputs


def _past_notes(past: Past) -> list[str]:
    kept = list(past.notes[:PAST_NOTES])
    if len(past.notes) > PAST_NOTES:
        kept.append(f"and {len(past.notes) - PAST_NOTES} more past reports could not be read")
    return kept


def _runs_last(block: type[Block]) -> bool:
    return getattr(block, "runs_last", False) is True


@dataclasses.dataclass
class _Task:
    row: TaskEntry
    files: dict[str, bytes] | None
    inputs: list[Input]


def _analyze(view: SessionView, slice_: TaskSlice, *, xtasks_root: Path, past_root: Path, side: bool,
             keys: frozenset[str] | None, registry: Mapping[str, type[Block]], render: Callable,
             read_past: Callable, stamp: dict) -> _Task:
    """One task: its row, its folder's files (None for no folder) and the inputs read for it. Its
    past is read from `past_root`; `side` says the report is written apart from it."""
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

    past = read_past(past_root, view.identity.subject, name, include_demo=True)
    notes += _past_notes(past)
    kept: dict[str, BlockNumbers] = {}
    files: dict[str, bytes] = {}
    by_index: dict[int, BlockEntry] = {}
    uses = list(enumerate(declaration.blocks))
    for index, use in [*((index, use) for index, use in uses if not _runs_last(registry[use.name])),
                       *((index, use) for index, use in uses if _runs_last(registry[use.name]))]:
        block = registry[use.name]
        if use.when == "online":
            by_index[index] = BlockEntry(name=block.name, version=block.version, status="skipped",
                                        reason='when = "online": wl-xonline runs it live, during the session')
            continue
        this = ThisSession(loaded.version, dict(kept) if _runs_last(block) else {}, side=side)
        entry, numbers, figures = run_block(block, slice_, use.settings,
                                            dataclasses.replace(past, this_session=this))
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
        elif numbers is not None:
            kept[entry.name] = numbers
        files.update(block_files)
        by_index[index] = entry
    entries = [by_index[index] for index, _ in uses]
    catalogue = {f"{use.name}.{key}": metric for use in declaration.blocks
                 for key, metric in registry[use.name].metrics.items()}
    judged = evaluate(declaration.expectations, kept, {entry.name: entry for entry in entries}, catalogue)
    flags, flag_notes, compared = _compare(declaration, registry, kept, past, view.identity, side)
    run_numbers = set(slice_.run_numbers)
    hashes = sorted({str(value) for number, value in zip(view.runs["run_number"], view.runs["task_hash"], strict=True)
                     if int(number) in run_numbers and value is not None})
    report = TaskReport(task=name, task_hashes=hashes, runs=sorted(run_numbers),
                        declaration=DeclarationRef(path=relative, version=loaded.version), blocks=entries,
                        expectations=judged, flags=flags, flag_notes=flag_notes)
    files[REPORT] = dump(report)
    return _Task(row("analyzed", report=f"{name}/{REPORT}"), files, inputs + compared)


def _file_inputs(view: SessionView, source_path: Path | None) -> list[Input]:
    if source_path is None:
        return []
    role = view.identity.source
    if role not in ("nwb", "rig_record"):
        raise ValueError(f"a {role!r} view is read from no file, so none can be recorded as its input")
    return [_stat_input(role, Path(source_path), str(source_path), None, hashed=False)]


def _side_problem(past_from: Path, reports_root: Path) -> str | None:
    """Why a side report cannot be written under `reports_root` with its past read from `past_from`."""
    if not past_from.is_dir():
        return f"--past-from {past_from} is not a folder that exists: the live tree is read, never made"
    live, side = past_from.resolve(), reports_root.resolve()
    if live == side or live in side.parents or side in live.parents:
        return (f"--reports {reports_root} and --past-from {past_from} are one tree or one holds the other: a side "
                "report is written apart from the live tree it reads")
    return None


def run(view: SessionView, *, xtasks_root: Path, reports_root: Path, library: Path | None,
        runs: Iterable[int] | None = None, provenance: Provenance, task: str | None = None,
        source_path: Path | None = None, registry: Mapping[str, type[Block]] | None = None,
        render: Callable | None = None, read_past: Callable[..., Past] | None = None,
        now: dt.datetime | None = None, past_from: Path | None = None) -> Path:
    """Analyze the file `view` (each task, or only `task`) into `<reports_root>/<subject>/<identifier>/`,
    and return that folder. `library` is wl-xcon's `library.bib`, or None to skip the citation check;
    `runs` selects run numbers; `source_path` is the file read, recorded as an input; `now` fixes
    `created_at`. `read_past(root, subject, task, include_demo=True)` reads a task's past, from
    `reports_root`, or from `past_from` when given: a side report, as the module's docstring says."""
    xtasks_root, reports_root = Path(xtasks_root), Path(reports_root)
    side = past_from is not None
    if side:
        past_from = Path(past_from)
        problem = _side_problem(past_from, reports_root)
        if problem:
            raise ValueError(problem)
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
        done.append(_analyze(view, slice_, xtasks_root=xtasks_root, past_root=past_from if side else reports_root,
                             side=side, keys=keys, registry=registry, render=render or _render_default,
                             read_past=read_past or _read_past, stamp=stamp))
    problems = [problem for item in done for name_, data in (item.files or {}).items()
                if (problem := bound_problem(f"{item.row.task}/{name_}", data))]
    if problems:
        raise ReportTooLarge("; ".join(problems))

    identity = view.identity
    manifest = ReportManifest(
        identifier=identity.identifier, subject=identity.subject, session_id=identity.session_id,
        session_datetime=identity.session_datetime, rig=identity.rig, montage_id=identity.montage_id,
        activation_id=identity.activation_id, supersedes_activation_id=identity.supersedes_activation_id,
        demo=identity.demo, side=side, source=identity.source, synthetic=list(identity.synthetic),
        inputs=_file_inputs(view, source_path) + [item for one in done for item in one.inputs], wl_xeval=xeval,
        wl_xtasks_commit=provenance.wl_xtasks_commit, created_at=created, tasks=[item.row for item in done],
        excluded=excluded, notes=[*view.notes, *view.task_notes()])
    with locked(reports_root, identity.subject, identity.identifier):
        held = read_manifest(reports_root, identity.subject, identity.identifier)
        if held is not None and held.side != side:
            raise ValueError(
                f"{identity.subject}/{identity.identifier} holds a {'side' if held.side else 'live'} report, and this "
                f"run writes a {'side' if side else 'live'} one: the two are never merged into one manifest")
        merged = merge_manifest(held, manifest, set(chosen))
        problem = bound_problem(MANIFEST, dump(merged))
        if problem:
            raise ReportTooLarge(problem)
        for item in done:
            write_tree(reports_root, identity.subject, identity.identifier, item.files, task=item.row.task)
        write_manifest(reports_root, identity.subject, identity.identifier, merged)
    return reports_root / identity.subject / identity.identifier
