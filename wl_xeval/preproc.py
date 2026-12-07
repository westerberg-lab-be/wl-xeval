"""The single import point: the one module that imports wl-xpreproc (wl-preproc until 2026-12-06).

`PREPROC` is the one place wl-xpreproc's import name is written, so its rename from wl-preproc
(decided 2026-12-06, read here by its new name since 2026-12-07) changed one line here; its old
import name is an alias wl-xpreproc keeps for one release, and is written nowhere in this package. Its readers are imported when a function here needs
them, never when this module is imported: wl-preproc is a checkout, not an installed dependency,
and `open_nwb` must raise its own error, not an `ImportError`. `tests/test_preproc.py` holds every
other module to this, with the parser.

**`open_nwb` is the production entry, and it refuses until it has a reader.** wl-preproc
publishes no NWB reader yet: its `nwb-session` artifact is `stability: planned`, and its `wl.yaml`
says nothing should be built against the file's structure. The spec says to read through
wl-preproc's published readers, never by guessing the layout. So `open_nwb` raises
`ReaderUnpublished`, naming the ask (P1 in `docs/pending-wl-preproc-amendments.md`), until one is
published.

**`read_rig_session` reads a wl-xcon session folder through wl-preproc's own DB-free readers**,
for tests and sample reports: `events.rigruns.read_rig_runs`, `events.rigtrials.read_rig_trials`
and `events.rigsession.read_rig_session` for the record, and the strobed words decoded by
`contracts.events.decode_stream` and assembled by `events.assemble.assemble`, as wl-xcon's
`tools/fuzz_sessions.py` does (its imports at lines 128-134, used at 1078-1090 on its `paradigms`
branch at `f9be72dd`); its training records are timed by `events.rigtiming`, as there.

- **Times are session seconds on the rig's clock**: each word's `at` in `xcon/words.jsonl` (the
  rig's anchored wall clock), less the first word's. `identity.session_datetime` is that first
  word's instant, in UTC. wl-preproc has no reader of `words.jsonl`: its rows are
  `{"at", "n", "process", "word"}`, read here in the file's order.
- **An event's trial is the trial open where it sits in the stream**, from its `TRIAL_START` to its
  `TRIAL_END`, its number from the `TRIAL_NUMBER` payload, as `assemble` numbers trials: by the
  stream, never by time (a fuzzed session stamps many words with one instant). -1 outside every
  trial. A trial's block, and a block's run, are found the same way.
- **The trial's outcome is the rig's word** (`trials.jsonl`), and `rig_outcome` equals it.
- `identity.source` is `"rig_record"`, and every report built from one says so (the plan's Global
  Constraints: only canonical NWB files are analyzed in production).
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import math
from pathlib import Path
from types import ModuleType

from wl_xeval import session
from wl_xeval.session import Identity, SessionView, split_settings
from wl_xeval.table import Table

#: wl-xpreproc's import name, written here and nowhere else.
PREPROC = "wl_xpreproc"

#: Where wl-xcon keeps a session's record, and its strobed words there.
XCON = "xcon"
WORDS = "words.jsonl"

RUN_COLUMNS = ("run_number", "start_s", "stop_s", "task", "task_hash", "task_file", "plan", "config",
               "config_version", "stop_kind", "marked_bad", "works_run_id")
BLOCK_COLUMNS = ("block_id", "run_number", "block_type", "start_s", "stop_s", "n_trials")
#: `eased` is 1 where the trial's line names a setting a person's live change eased (wl-xcon's C3;
#: the rig leaves such a trial out of its bar to move up), else 0, a line that does not say too.
TRIAL_COLUMNS = ("trial_id", "run_number", "block_id", "block_type", "start_s", "stop_s", "outcome", "rig_outcome",
                 "trial_kind", "stepped", "condition", "fluid_ml", "shaping", "eased", *session.ARRAY_COLUMNS)
#: The training records' columns. `run_number` is the session's run the row names (wl-xcon's run
#: index, read as each trial's is), -1 for none; a change's `kind` and `change` (the act it belongs
#: to, None where not recorded) are read from its stored line by wl-preproc's `change_fields`, under
#: the names its NWB file gives them (`nwb/rig_record.py` at `aa743b5`).
CONTROL_COLUMNS = ("time_s", "timed_by", "kind", "run_index", "run_number", "trial_index", "event_code", "detail",
                   "by_kind")
CHANGE_COLUMNS = ("time_s", "sequence", "name", "was", "now", "run_index", "run_number", "event_code", "by_kind",
                  "kind", "change")


class ReaderUnpublished(RuntimeError):
    """wl-preproc publishes no reader for what was asked of it yet."""


def _reader(module: str) -> ModuleType:
    """One of wl-preproc's modules, by its name under the package."""
    return importlib.import_module(PREPROC + "." + module)


def open_nwb(path: Path) -> SessionView:
    """The canonical NWB file at `path`, through wl-preproc's published reader. None is published
    yet, so this refuses (ask P1)."""
    raise ReaderUnpublished("wl-preproc publishes no NWB reader yet; asked as P1 in "
                            "docs/pending-wl-preproc-amendments.md")


def _words(path: Path) -> tuple[list[tuple[float, int]], list[str]]:
    """`(at, word)` for each row of `words.jsonl` in the file's order, and the rows left out."""
    if not path.is_file():
        return [], []
    words, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        at, word = (row.get("at"), row.get("word")) if isinstance(row, dict) else (None, None)
        if (isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at)
                or isinstance(word, bool) or not isinstance(word, int)):
            problems.append(f"{WORDS} line {number}: not a word with its instant, so it is left out")
            continue
        words.append((float(at), word))
    return words, problems


def _walk(decoded: list, contract: ModuleType) -> tuple[list[dict], dict[int, int], dict[int, int]]:
    """The stream's simple events with the trial each sits in (-1 for none), each trial's block,
    and each block's run, by position in the stream."""
    events: list[dict] = []
    trial_block: dict[int, int] = {}
    block_run: dict[int, int] = {}
    opened: int | None = None  # where in `events` the open trial began
    trial, block, run = -1, -1, -1
    for event in decoded:
        if isinstance(event, contract.PayloadEvent):
            if event.escape is contract.Escape.TRIAL_NUMBER:
                trial = (event.words[0] << 16) | event.words[1]
                trial_block.setdefault(trial, block)
                for earlier in events[opened if opened is not None else len(events):]:
                    earlier["trial_id"] = trial
            elif event.escape is contract.Escape.BLOCK_START:
                block = event.words[0]
                block_run.setdefault(block, run)
            elif event.escape is contract.Escape.RUN_START:
                run = event.words[0]
            continue
        if not isinstance(event, contract.SimpleEvent):
            continue
        if event.code == contract.Marker.TRIAL_START:
            opened, trial = len(events), -1
        events.append({"time_s": event.time_s, "code": event.code, "trial_id": trial})
        if event.code == contract.Marker.TRIAL_END:
            opened, trial = None, -1
    return events, trial_block, block_run


def _code(code: int | None) -> int:
    """A record's strobed code, -1 where it strobed none or does not say."""
    return -1 if code is None else code


def _stop(end_s: float | None, last_s: float) -> float:
    """Where a measured span stopped: its end code, or its last event when it sent none."""
    return last_s if end_s is None else end_s


def _rig_array(stimuli, says_drawn: bool) -> dict[str, object]:
    """A trial's array columns from its line's `stimuli` (wl-preproc's `Stimulus` entries): the one
    `show` entry with objects of its own, read by `session.array_columns`."""
    arrays = [stimulus for stimulus in stimuli or () if stimulus.kind == "show" and stimulus.objects]
    if len(arrays) != 1:
        return session.array_columns(None, (), says_drawn)
    (array,) = arrays
    drawn = [array.objects_as_drawn[index].drawn if index < len(array.objects_as_drawn) else None
             for index in range(len(array.objects))]
    return session.array_columns(array.target, [(place.polar, place.eccentricity, shown)
                                                for place, shown in zip(array.objects, drawn, strict=True)],
                                 says_drawn)


def _missing(value: object) -> object:
    """A number from an NWB table, None where the table writes its missing value (NaN, or -1)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def nwb_array_columns(trial_ids, stimuli, objects) -> list[dict[str, object]]:
    """Each trial's array columns, in the order of `trial_ids`, from the canonical NWB's `stimuli`
    and `stimulus_objects` rows as wl-preproc writes them (`nwb/stimuli.py` and the tables'
    columns in `nwb/rig_record.py` at `aa743b5`): the one `show` entry of a trial with objects
    drawn once (`eye` ""), its `target` (-1 for none), each object's `polar_deg` and
    `eccentricity_deg` (NaN for none) and, where the session writes it, `drawn` (1, 0, -1 for not
    known). The NWB half of `read_rig_session`'s columns, which `open_nwb` reads with once
    wl-preproc publishes its reader (ask P1); a test holds the two halves to one answer."""
    rows = [dict(row) for row in objects]
    says_drawn = any("drawn" in row for row in rows)
    placed: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        if row.get("eye", "") == "":
            placed.setdefault((int(row["trial_id"]), int(row["entry"])), []).append(row)
    arrays: dict[int, list[tuple[dict, list[dict]]]] = {}
    for entry in stimuli:
        key = (int(entry["trial_id"]), int(entry["entry"]))
        if entry.get("kind") == "show" and key in placed:
            arrays.setdefault(key[0], []).append((entry, sorted(placed[key], key=lambda row: int(row["object"]))))
    out = []
    for trial_id in trial_ids:
        found = arrays.get(int(trial_id), [])
        if len(found) != 1:
            out.append(session.array_columns(None, (), says_drawn))
            continue
        ((entry, places),) = found
        out.append(session.array_columns(
            int(entry["target"]),  # -1, none, is a place no array holds
            [(_missing(row.get("polar_deg")), _missing(row.get("eccentricity_deg")),
              {1: True, 0: False}.get(row.get("drawn", -1))) for row in places], says_drawn))
    return out


def read_rig_session(session_dir: Path, subject: str, *, identifier: str) -> SessionView:
    """The wl-xcon session at `session_dir` (the folder holding `xcon/`), for animal `subject`,
    as a `SessionView` keyed by `identifier`."""
    session_dir = Path(session_dir)
    contract = _reader("contracts.events")
    rig_runs = _reader("events.rigruns").read_rig_runs(session_dir, subject)
    if rig_runs is None:
        raise FileNotFoundError(f"{session_dir} holds no {XCON}/runs.jsonl, so it is no wl-xcon session record")
    record = _reader("events.rigtrials").read_rig_trials(session_dir, subject)
    rig_trials = () if record is None else record.trials
    described = _reader("events.rigsession").read_rig_session(session_dir, subject)
    words, problems = _words(session_dir / XCON / WORDS)
    zero = words[0][0] if words else 0.0
    decoded = contract.decode_stream([(at - zero, word) for at, word in words])
    assembly = _reader("events.assemble").assemble(decoded)
    events, trial_block, block_run = _walk(decoded, contract)

    runs_measured = {}
    for run in assembly.runs:
        runs_measured.setdefault(run.run_number, (run.start_s, run.end_s, _stop(run.end_s, run.last_s)))
    runs = Table.from_rows(
        [{"run_number": run.number, "start_s": runs_measured.get(run.number, (None,) * 3)[0],
          "stop_s": runs_measured.get(run.number, (None,) * 3)[2], "task": run.task, "task_hash": run.task_hash,
          "task_file": run.task_file, "plan": run.plan, "config": run.config, "config_version": run.config_version,
          "stop_kind": run.stop_kind, "marked_bad": False, "works_run_id": None} for run in rig_runs.runs],
        columns=RUN_COLUMNS)

    timed = {trial.trial_id: trial for trial in reversed(assembly.trials)}
    says_drawn = any("object_drawn" in stimulus.carries for trial in rig_trials for stimulus in trial.stimuli or ())
    rows, conditions, params = [], [], []
    for trial in rig_trials:
        span = timed.get(trial.number)
        block_id = trial_block.get(trial.number, -1)
        rows.append({"trial_id": trial.number,
                     "run_number": -1 if trial.run is None else rig_runs.run_numbers.get(trial.run, trial.run + 1),
                     "block_id": block_id, "block_type": trial.block,
                     "start_s": None if span is None else span.start_s, "stop_s": None if span is None else span.end_s,
                     "outcome": trial.outcome, "rig_outcome": trial.outcome, "trial_kind": trial.trial_kind,
                     "stepped": -1 if trial.stepped is None else int(trial.stepped), "condition": trial.condition,
                     "fluid_ml": trial.fluid_ml, "shaping": trial.shaping, "eased": int(bool(trial.eased)),
                     "trial_number": trial.number,
                     **_rig_array(trial.stimuli, says_drawn)})
        conditions.append(trial.condition)
        params.append(trial.params)
    settings, constants = split_settings(conditions, params)
    for position, row in enumerate(rows):
        row.update({name: values[position] for name, values in settings.items()})
    trials = Table.from_rows(rows, columns=[*TRIAL_COLUMNS, *settings])

    blocks = Table.from_rows(
        [{"block_id": block.block_id, "run_number": block_run.get(block.block_id, -1),
          "block_type": next((row["block_type"] for row in rows if row["block_id"] == block.block_id), None),
          "start_s": block.start_s, "stop_s": _stop(block.end_s, block.last_s),
          "n_trials": sum(row["block_id"] == block.block_id for row in rows)} for block in assembly.blocks],
        columns=BLOCK_COLUMNS)

    rigtiming = _reader("events.rigtiming")
    rigrecords = _reader("events.rigrecords")
    records = rigrecords.read_rig_records(session_dir)
    timing = rigtiming.time_records(records, rigtiming.code_times(decoded), rigtiming.run_instants(
        rig_runs.runs, {number: (start, end) for number, (start, end, _) in runs_measured.items()}))
    # wl-xcon appends each file at its first row (`wl_xcon/record.py`), so a file not written is
    # none made, and wl-preproc's reader reads it as none: an empty table, never None.
    controls = Table.from_rows(
        [{"time_s": time_s, "timed_by": timed_by, "kind": row.kind, "run_index": row.run_index,
          "run_number": rig_runs.run_numbers.get(row.run_index, -1), "trial_index": row.trial_index,
          "event_code": _code(row.event_code), "detail": row.detail, "by_kind": row.by_kind}
         for row, (time_s, timed_by) in zip(records.controls, timing.controls, strict=True)], columns=CONTROL_COLUMNS)
    fields, field_problems = rigrecords.change_fields([row.row for row in records.changes])
    changes = Table.from_rows(
        [{"time_s": time_s, "sequence": row.sequence, "name": row.name, "was": row.was, "now": row.now,
          "run_index": row.run_index, "run_number": rig_runs.run_numbers.get(row.run_index, -1),
          "event_code": _code(row.event_code),
          "by_kind": row.by_kind, "kind": field.kind, "change": field.change}
         for row, time_s, field in zip(records.changes, timing.changes, fields, strict=True)], columns=CHANGE_COLUMNS)

    identity = Identity(
        identifier=identifier, subject=subject, session_id=session_dir.name,
        session_datetime=dt.datetime.fromtimestamp(zero, dt.timezone.utc) if words else None, rig=None,
        montage_id=None, activation_id=None, supersedes_activation_id=None,
        demo=described is not None and described.demo is not None, source="rig_record")
    notes = (*rig_runs.problems, *(() if record is None else record.problems),
             *(() if described is None else described.problems), *problems,
             *(f"decode: {error.reason} at {error.time_s:.6f} s" for error in assembly.errors), *timing.problems,
             *field_problems)
    return SessionView(identity=identity, runs=runs, blocks=blocks, trials=trials, conditions=constants,
                       events=Table.from_rows(events, columns=("time_s", "code", "trial_id")), controls=controls,
                       parameter_changes=changes, notes=tuple(notes))
