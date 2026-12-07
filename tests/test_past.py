"""The animal's past: `Past.empty()` (wl-xonline's ask XE4), `Past.sessions`, `Past.values`, and
`read_past`, which reads the reports tree the runner wrote. Reports are written by `runner.run`
itself, so each test reads what a run really leaves (the path, not the piece)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import shutil
from pathlib import Path

import pytest
from _blocks import REGISTRY, Summary, declare, render, reset

from wl_xeval import runner, sim
from wl_xeval.past import Past, PastSession, read_past
from wl_xeval.report import BlockNumbers, DeclarationRef, ReportManifest, TaskReport, WlXeval
from wl_xeval.sim import SimTrial

DAY = dt.datetime(2027, 1, 10, 9, tzinfo=dt.timezone.utc)
START = dt.datetime(2027, 1, 1, 12, tzinfo=dt.timezone.utc)
NOW = dt.datetime(2027, 2, 1, 12, tzinfo=dt.timezone.utc)
METRIC = "test_summary.percent_correct"


@pytest.fixture(autouse=True)
def _clean_spies():
    reset()


def _session(identifier: str, when: dt.datetime | None, numbers=None) -> PastSession:
    manifest = ReportManifest(identifier=identifier, subject="sim", session_id="s", session_datetime=when,
                              demo=False, source="sim", wl_xeval=WlXeval(version="0.0.1"), created_at=DAY)
    report = TaskReport(task="sim_task", task_hashes=[], runs=[1], blocks=[],
                        declaration=DeclarationRef(path="tasks/sim_task/analysis.toml", version="sha256:x"))
    return PastSession(identifier, when, manifest, report, numbers or {})


def test_an_empty_past_holds_no_sessions():
    assert Past.empty() == Past(())
    assert Past.empty().sessions() == [] and Past.empty().sessions(DAY) == []
    assert Past.empty().values(METRIC, 2, DAY) == [] and Past.empty().notes == ()


def test_sessions_are_oldest_first_and_before_the_given_time():
    later, earlier, undated, same = (_session("later", DAY + dt.timedelta(days=2)), _session("earlier", DAY),
                                     _session("undated", None), _session("same", DAY + dt.timedelta(days=3)))
    past = Past((later, undated, same, earlier))
    assert [item.identifier for item in past.sessions()] == ["earlier", "later", "same"]
    assert [item.identifier for item in past.sessions(DAY + dt.timedelta(days=3))] == ["earlier", "later"]
    assert past.sessions(DAY) == []


def _numbers(version: int, **metrics) -> BlockNumbers:
    return BlockNumbers(block="test_summary", block_version=version, metrics=metrics,
                        units={key: "fraction" for key in metrics})


def test_values_are_the_metric_of_the_same_block_version_oldest_first():
    past = Past((_session("c", DAY + dt.timedelta(days=2), {"test_summary": _numbers(2, percent_correct=0.7)}),
                 _session("a", DAY, {"test_summary": _numbers(2, percent_correct=0.5)}),
                 _session("v3", DAY + dt.timedelta(days=1), {"test_summary": _numbers(3, percent_correct=0.9)}),
                 _session("null", DAY + dt.timedelta(days=3), {"test_summary": _numbers(2, percent_correct=None)}),
                 _session("other", DAY + dt.timedelta(days=4), {"test_summary": _numbers(2, n_trials=4)}),
                 _session("no_block", DAY + dt.timedelta(days=5)),
                 _session("late", DAY + dt.timedelta(days=9), {"test_summary": _numbers(2, percent_correct=0.1)})))
    end = DAY + dt.timedelta(days=9)
    assert past.values(METRIC, 2, end) == [("a", 0.5), ("c", 0.7)]
    assert past.values(METRIC, 3, end) == [("v3", 0.9)]
    assert past.values(METRIC, 2, DAY + dt.timedelta(days=2)) == [("a", 0.5)]
    assert past.values("test_eye.percent_correct", 2, end) == []
    # An undated session has no earlier session (the final review's Minor 3), never every dated one.
    assert past.values(METRIC, 2, None) == []


# ---------------------------------------------------------------------------
# Reading the tree a run wrote
# ---------------------------------------------------------------------------

WATCH = '\n[flags]\nmin_sessions = 2\nwatch = ["test_summary.percent_correct"]\n'


def _view(day: int, correct: int, total: int = 4, *, subject: str = "sim", task: str = "sim_task",
          montage: str | None = None, activation: int | None = None, demo: bool = False,
          identifier: str | None = None):
    trials = [SimTrial("correct" if index < correct else "error") for index in range(total)]
    view = sim.synthetic_session(trials, subject=subject, task=task, demo=demo,
                                 session_datetime=START + dt.timedelta(days=day))
    identity = dataclasses.replace(view.identity, montage_id=montage, activation_id=activation,
                                   identifier=identifier or view.identity.identifier)
    return dataclasses.replace(view, identity=identity)


def _write(tmp_path: Path, view, registry=REGISTRY, now: dt.datetime = NOW) -> Path:
    """Run `view` into the tree under `tmp_path`, reading the past from that tree (no `read_past`
    passed)."""
    return runner.run(view, xtasks_root=tmp_path / "xtasks", reports_root=tmp_path / "reports", library=None,
                      provenance=runner.Provenance(), registry=registry, render=render, now=now)


def _declare(tmp_path: Path, task: str = "sim_task", extra: str = WATCH) -> Path:
    """A declaration of `test_summary` and `test_skip`, which skips, so a past report holds a block
    without numbers."""
    return declare(tmp_path / "xtasks", task, "test_summary", "test_skip", extra=extra)


def _ids(past: Past, include_demo: bool = False) -> list[str]:
    return [session.identifier for session in past.sessions(include_demo=include_demo)]


def _report(folder: Path, task: str = "sim_task") -> TaskReport:
    return TaskReport.model_validate_json((folder / task / "report.json").read_bytes())


def _manifest(folder: Path) -> ReportManifest:
    return ReportManifest.model_validate_json((folder / "manifest.json").read_bytes())


def test_a_superseded_canonical_is_counted_once(tmp_path):
    """Review Focus 1: of reports sharing (session_datetime, montage_id), the highest activation_id
    alone is history, whichever was written first."""
    _declare(tmp_path)
    for view in (_view(0, 3, montage="m1", activation=1, identifier="file-a1"),
                 _view(0, 1, montage="m1", activation=0, identifier="file-a0"),
                 _view(1, 2, montage="m1", activation=None, identifier="file-b"),
                 _view(1, 4, montage="m1", activation=2, identifier="file-b2"),
                 _view(2, 2, montage="m1", activation=None, identifier="file-c"),
                 _view(2, 1, montage="m1", activation=0, identifier="file-c0")):
        _write(tmp_path, view)
    # Equal activations (none here) fall to the later report.
    _write(tmp_path, _view(3, 1, identifier="file-d-early"), now=NOW - dt.timedelta(days=1))
    _write(tmp_path, _view(3, 2, identifier="file-d-late"))
    past = read_past(tmp_path / "reports", "sim", "sim_task")
    assert _ids(past) == ["file-a1", "file-b2", "file-c0", "file-d-late"]
    assert past.values(METRIC, 2, START + dt.timedelta(days=9)) == [
        ("file-a1", 0.75), ("file-b2", 1.0), ("file-c0", 0.25), ("file-d-late", 0.5)]
    session = past.sessions()[0]
    assert (session.manifest.activation_id, session.report.task) == (1, "sim_task")
    assert session.numbers["test_summary"].metrics == {"n_trials": 4, "percent_correct": 0.75}
    assert session.session_datetime == START


def test_two_montages_of_one_session_are_two_entries(tmp_path):
    _declare(tmp_path)
    for view in (_view(0, 1, montage="m1", activation=0, identifier="file-m1"),
                 _view(0, 3, montage="m2", activation=0, identifier="file-m2")):
        _write(tmp_path, view)
    past = read_past(tmp_path / "reports", "sim", "sim_task")
    assert sorted(_ids(past)) == ["file-m1", "file-m2"]
    assert sorted(past.values(METRIC, 2, START + dt.timedelta(days=1))) == [("file-m1", 0.25), ("file-m2", 0.75)]


def test_a_demo_is_reported_and_left_out_of_history(tmp_path):
    """Review Focus 2: a demo says it is one, is compared with nothing, and is in no one's history
    unless asked for."""
    _declare(tmp_path)
    earlier = [_view(day, correct) for day, correct in ((0, 1), (1, 2), (2, 3))]
    for view in earlier:
        _write(tmp_path, view)
    demo = _view(3, 0, demo=True)
    folder = _write(tmp_path, demo)
    manifest, own = _manifest(folder), _report(folder)
    assert manifest.demo is True
    assert (own.flags, own.flag_notes) == ([], ["a demo is compared with nothing"])
    assert [item for item in manifest.inputs if item.role == "past_report"] == []
    assert _ids(read_past(tmp_path / "reports", "sim", "sim_task")) == [view.identity.identifier for view in earlier]
    with_demos = read_past(tmp_path / "reports", "sim", "sim_task", include_demo=True)
    assert _ids(with_demos, include_demo=True) == [*(view.identity.identifier for view in earlier),
                                                   demo.identity.identifier]
    # Read with its demos, a past still leaves them out unless asked: flags and blocks see none.
    assert _ids(with_demos) == [view.identity.identifier for view in earlier]
    assert [identifier for identifier, _ in with_demos.values(METRIC, 2, NOW)] == _ids(with_demos)
    _declare(tmp_path, extra="")
    assert _report(_write(tmp_path, demo)).flag_notes == []  # nothing watched, nothing to say
    _declare(tmp_path)
    later = _write(tmp_path, _view(4, 4))
    compared = [item.path for item in _manifest(later).inputs if item.role == "past_report"]
    assert compared == [f"sim/{view.identity.identifier}/sim_task/{name}" for view in earlier
                        for name in ("report.json", "test_summary/numbers.json")]
    assert _report(later).flag_notes == [f"{METRIC}: z = 1.35 against 3 past sessions, within the threshold 3"]


def test_only_the_same_task_and_subject_are_read(tmp_path):
    _declare(tmp_path)
    _declare(tmp_path, "other_task")
    mine, other_animal, other_task, no_declaration = (
        _view(0, 1), _view(1, 2, subject="othr"), _view(2, 3, task="other_task"), _view(3, 3, task="third_task"))
    for view in (mine, other_animal, other_task, no_declaration):
        _write(tmp_path, view)
    root = tmp_path / "reports"
    assert _ids(read_past(root, "sim", "sim_task")) == [mine.identity.identifier]
    assert _ids(read_past(root, "sim", "other_task")) == [other_task.identity.identifier]
    assert _ids(read_past(root, "othr", "sim_task")) == [other_animal.identity.identifier]
    assert read_past(root, "sim", "third_task") == Past.empty()
    assert read_past(root, "nobody", "sim_task") == Past.empty()
    assert read_past(tmp_path / "no_reports_yet", "sim", "sim_task") == Past.empty()
    with pytest.raises(ValueError, match="cannot name a folder"):
        read_past(root, "../sim", "sim_task")
    with pytest.raises(ValueError, match="cannot name a folder"):
        read_past(root, "sim", "../sim_task")
    # A report filed under another animal's folder is not this animal's.
    shutil.copytree(root / "othr" / other_animal.identity.identifier, root / "sim" / "copied-in")
    assert _ids(read_past(root, "sim", "sim_task")) == [mine.identity.identifier]
    (tmp_path / "file_root").mkdir()
    (tmp_path / "file_root" / "sim").write_text("not a folder")
    assert read_past(tmp_path / "file_root", "sim", "sim_task") == Past.empty()


def test_values_skip_another_block_version(tmp_path):
    _declare(tmp_path)
    version_3 = type("Summary3", (Summary,), {"version": 3, "calls": []})
    _write(tmp_path, _view(0, 1))
    _write(tmp_path, _view(1, 2))
    newer = _write(tmp_path, _view(2, 3), registry=REGISTRY | {"test_summary": version_3})
    assert _report(newer).flag_notes == [f"{METRIC}: 0 past sessions, needs 2"]
    past = read_past(tmp_path / "reports", "sim", "sim_task")
    end = START + dt.timedelta(days=9)
    assert [value for _, value in past.values(METRIC, 2, end)] == [0.25, 0.5]
    assert [value for _, value in past.values(METRIC, 3, end)] == [0.75]
    assert [value for _, value in past.values(METRIC, 2, START + dt.timedelta(days=1))] == [0.25]


def test_past_reports_are_listed_as_inputs(tmp_path):
    """Each past report read for a comparison is an input, role `past_report`, with its sha256;
    only those the window compared, not every report of the animal."""
    _declare(tmp_path)
    earlier = [_view(day, 1 + day % 3) for day in range(4)]
    for view in earlier:
        _write(tmp_path, view)
    folder = _write(tmp_path, _view(5, 4))
    root = tmp_path / "reports"
    listed = [item for item in _manifest(folder).inputs if item.role == "past_report"]
    assert [item.path for item in listed] == [
        f"sim/{view.identity.identifier}/sim_task/{name}" for view in earlier
        for name in ("report.json", "test_summary/numbers.json")]
    for item in listed:
        data = (root / item.path).read_bytes()
        assert (item.task, item.size, item.sha256) == ("sim_task", len(data), hashlib.sha256(data).hexdigest())
        assert item.mtime_utc == dt.datetime.fromtimestamp((root / item.path).stat().st_mtime, dt.timezone.utc)
    (flagged,) = _report(folder).flags
    assert flagged.compared == [view.identity.identifier for view in earlier]
    # A window of 2 lists the last two alone; the session's own earlier report is never its past.
    _declare(tmp_path, extra=WATCH.replace("[flags]\n", "[flags]\nwindow = 2\n"))
    folder = _write(tmp_path, _view(5, 4))
    listed = [item.path for item in _manifest(folder).inputs if item.role == "past_report"]
    assert listed == [f"sim/{view.identity.identifier}/sim_task/{name}" for view in earlier[-2:]
                      for name in ("report.json", "test_summary/numbers.json")]
    # A past session's numbers changed under an unchanged report.json change the inputs.
    numbers_file = root / "sim" / earlier[-1].identity.identifier / "sim_task" / "test_summary" / "numbers.json"
    changed = BlockNumbers.model_validate_json(numbers_file.read_bytes())
    numbers_file.write_text(changed.model_copy(update={"metrics": {"n_trials": 4, "percent_correct": 0.5}})
                            .model_dump_json(by_alias=True))
    before = {item.path: item.sha256 for item in _manifest(folder).inputs}
    after = {item.path: item.sha256 for item in _manifest(_write(tmp_path, _view(5, 4))).inputs}
    moved = sorted(path for path in after if after[path] != before[path])
    assert moved == [f"sim/{earlier[-1].identity.identifier}/sim_task/test_summary/numbers.json"]
    # No value this session, nothing compared: no past report is listed.
    declare(tmp_path / "xtasks", "sim_task", "test_summary:online", extra=WATCH)
    folder = _write(tmp_path, _view(5, 4))
    assert [item for item in _manifest(folder).inputs if item.role == "past_report"] == []
    # Nothing watched, nothing compared: no past report is listed.
    _declare(tmp_path, extra="")
    folder = _write(tmp_path, _view(5, 4))
    assert [item for item in _manifest(folder).inputs if item.role == "past_report"] == []


def test_a_folder_being_written_and_the_lock_are_skipped(tmp_path):
    _declare(tmp_path)
    kept, partial, old = _view(0, 1), _view(1, 2), _view(2, 3)
    for view in (kept, partial, old):
        _write(tmp_path, view)
    subject = tmp_path / "reports" / "sim"
    (subject / partial.identity.identifier).rename(subject / f"{partial.identity.identifier}.partial-123")
    (subject / old.identity.identifier).rename(subject / f"{old.identity.identifier}.old-45")
    assert (subject / f".{kept.identity.identifier}.lock").is_file()
    (subject / "no-manifest-yet").mkdir()
    past = read_past(tmp_path / "reports", "sim", "sim_task")
    assert (_ids(past), past.notes) == ([kept.identity.identifier], ())
    # A task's own folder being swapped in is not read either: only `<task>/` is.
    shutil.copytree(subject / kept.identity.identifier / "sim_task",
                    subject / kept.identity.identifier / "sim_task.partial-9")
    assert _ids(read_past(tmp_path / "reports", "sim", "sim_task")) == [kept.identity.identifier]


def test_an_unreadable_report_is_left_out_with_a_note(tmp_path):
    _declare(tmp_path)
    views = [_view(day, 1 + day % 3) for day in range(5)]
    for view in views:
        _write(tmp_path, view)
    subject = tmp_path / "reports" / "sim"
    ids = [view.identity.identifier for view in views]
    (subject / ids[1] / "manifest.json").write_text("{not json")
    (subject / ids[2] / "sim_task" / "report.json").write_text("{}")
    (subject / ids[3] / "sim_task" / "test_summary" / "numbers.json").unlink()
    (subject / ids[4] / "sim_task" / "test_summary" / "numbers.json").write_text("{}")
    past = read_past(tmp_path / "reports", "sim", "sim_task")
    assert _ids(past) == [ids[0], ids[3], ids[4]]
    assert past.sessions()[1].numbers == {} and past.sessions()[2].numbers == {}
    assert past.sessions()[1].numbers_inputs == {} and past.sessions()[2].numbers_inputs == {}
    assert list(past.sessions()[0].numbers_inputs) == ["test_summary"]
    assert len(past.notes) == 4
    assert past.notes[0].startswith(f"sim/{ids[1]}/manifest.json could not be read, so it is left out: ")
    assert past.notes[1].startswith(f"sim/{ids[2]}/sim_task/report.json could not be read, so it is left out: ")
    for note, identifier, error in ((past.notes[2], ids[3], "FileNotFoundError"),
                                    (past.notes[3], ids[4], "ValidationError")):
        assert note.startswith(f"sim/{identifier}/sim_task/test_summary/numbers.json could not be read, so its "
                               f"numbers are left out: {error}: ")
    assert all(len(note) < 400 and "\n" not in note for note in past.notes)
    # The run says so in the task's row, and still writes its report.
    (row,) = _manifest(_write(tmp_path, _view(5, 4))).tasks
    assert row.status == "analyzed"
    assert row.notes[1:] == list(past.notes)


def test_a_demo_never_stands_for_a_real_report(tmp_path):
    """Read with its demos, a past keeps them apart: a demo sharing a real report's date and
    montage, at a higher activation, replaces nothing."""
    _declare(tmp_path)
    _write(tmp_path, _view(0, 1, montage="m1", activation=0, identifier="real"))
    _write(tmp_path, _view(0, 3, montage="m1", activation=5, identifier="demo", demo=True))
    past = read_past(tmp_path / "reports", "sim", "sim_task", include_demo=True)
    assert _ids(past) == ["real"]
    assert sorted(_ids(past, include_demo=True)) == ["demo", "real"]
    assert past.values(METRIC, 2, NOW) == [("real", 0.25)]


# ---------------------------------------------------------------------------
# Side reports (`wlxe run --past-from`)
# ---------------------------------------------------------------------------

def _side(tmp_path: Path, view, side_root: Path) -> Path:
    """Run `view` as a side report into `side_root`, its past read from the live tree."""
    return runner.run(view, xtasks_root=tmp_path / "xtasks", reports_root=side_root, library=None,
                      provenance=runner.Provenance(), registry=REGISTRY, render=render, now=NOW,
                      past_from=tmp_path / "reports")


def test_a_side_report_is_never_read_as_past(tmp_path):
    """A side report found in a tree, by a copy or a misconfiguration, is left out with a note, so
    a later live run never counts it; a live report beside it is read."""
    _declare(tmp_path)
    live = _view(0, 1)
    _write(tmp_path, live)
    partial = _view(1, 4)
    folder = _side(tmp_path, partial, tmp_path / "side")
    assert _manifest(folder).side is True
    assert _ids(read_past(tmp_path / "side", "sim", "sim_task")) == []
    shutil.copytree(folder, tmp_path / "reports" / "sim" / partial.identity.identifier)
    past = read_past(tmp_path / "reports", "sim", "sim_task", include_demo=True)
    assert _ids(past, include_demo=True) == [live.identity.identifier]
    assert past.notes == (f"sim/{partial.identity.identifier} is a side report, so it is never read as past",)
    # A later live run of the animal compares the live report alone.
    later = _write(tmp_path, _view(5, 4))
    compared = {item.path.split("/")[1] for item in _manifest(later).inputs if item.role == "past_report"}
    assert compared == {live.identity.identifier}
