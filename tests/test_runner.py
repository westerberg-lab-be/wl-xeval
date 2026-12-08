"""The run: tasks found or not, blocks isolated, needs met or not, inputs recorded, each task's
folder replaced alone, and files held to their bounds. Synthetic sessions and the test blocks of
`_blocks.py`; the animal's past is passed in, or read from the tree the runs wrote."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest
from _blocks import PNG, REGISTRY, Crasher, Drawer, EyeNeeder, Skipper, Summary, declare, render, reset

from wl_xeval import figures, report, runner, sim
from wl_xeval.blocks import BlockResult, Figure
from wl_xeval.past import Past, PastSession
from wl_xeval.report import BlockNumbers, ReportManifest, TaskReport
from wl_xeval.sim import EyeTruth, SimTrial
from wl_xeval.table import Table

NOW = dt.datetime(2027, 1, 14, 15, tzinfo=dt.timezone.utc)
PROVENANCE = runner.Provenance("a" * 40, "b" * 40)


@pytest.fixture(autouse=True)
def _clean_spies():
    reset()


def _view(**more):
    return sim.synthetic_session([SimTrial("correct"), SimTrial("error"), SimTrial("correct", run=2)], **more)


def _two_tasks():
    """A session whose run 1 is `sim_task` and run 2 is `other_task`."""
    view = _view()
    rows = view.runs.rows()
    rows[1]["task"] = "other_task"
    return dataclasses.replace(view, runs=Table.from_rows(rows))


class _Past:
    """A `read_past` that hands each task the same past, and remembers what it was asked."""

    def __init__(self):
        self.past, self.asked = Past.empty(), []

    def __call__(self, reports_root, subject, task, *, include_demo=False):
        self.asked.append((reports_root, subject, task, include_demo))
        return self.past


def _run(view, tmp_path, **more):
    options = {"xtasks_root": tmp_path / "xtasks", "reports_root": tmp_path / "reports", "library": None,
               "provenance": PROVENANCE, "registry": REGISTRY, "render": render, "read_past": _Past(), "now": NOW}
    return runner.run(view, **(options | more))


def _manifest(folder: Path) -> ReportManifest:
    return ReportManifest.model_validate_json((folder / "manifest.json").read_bytes())


def _report(folder: Path, task: str = "sim_task") -> TaskReport:
    return TaskReport.model_validate_json((folder / task / "report.json").read_bytes())


def _numbers(folder: Path, block: str, task: str = "sim_task") -> BlockNumbers:
    return BlockNumbers.model_validate_json((folder / task / block / "numbers.json").read_bytes())


def test_a_task_without_a_declaration_is_named_and_runs_nothing(tmp_path):
    past = _Past()
    folder = _run(_view(), tmp_path, read_past=past)
    assert folder == tmp_path / "reports" / "sim" / _view().identity.identifier
    (row,) = _manifest(folder).tasks
    assert (row.task, row.status, row.report) == ("sim_task", "no_declaration", None)
    assert row.reason == "wl-xtasks holds no tasks/sim_task/analysis.toml"
    assert not (folder / "sim_task").exists()
    assert past.asked == [] and all(block.calls == [] for block in REGISTRY.values())


def test_a_task_whose_name_breaks_the_rule_has_no_declaration(tmp_path):
    view = _view(task="Pop-Out")
    (row,) = _manifest(_run(view, tmp_path)).tasks
    assert (row.task, row.status) == ("Pop-Out", "no_declaration")
    assert "breaks the name rule" in row.reason


def test_a_refused_declaration_is_reported_with_its_lines(tmp_path):
    path = declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_nonesuch")
    folder = _run(_view(), tmp_path)
    (row,) = _manifest(folder).tasks
    assert (row.status, row.report) == ("declaration_refused", None)
    assert row.reason == "tasks/sim_task/analysis.toml is refused"
    assert row.lines == [f"blocks[1].name: no block is named 'test_nonesuch' (known: {', '.join(sorted(REGISTRY))})"]
    assert Summary.calls == []
    (declared,) = _manifest(folder).inputs
    assert (declared.role, declared.sha256) == ("declaration", hashlib.sha256(path.read_bytes()).hexdigest())


def test_a_failing_block_fails_alone(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_crash", "test_summary")
    folder = _run(_view(), tmp_path)
    crash, summary = _report(folder).blocks
    assert (crash.status, crash.numbers) == ("failed", "test_crash/numbers.json")
    assert crash.reason == "ZeroDivisionError: division by zero"
    numbers = _numbers(folder, "test_crash")
    assert numbers.metrics == {"ratio": None} and numbers.units == {"ratio": "ratio"}
    (trace,) = numbers.notes
    assert "Traceback (most recent call last)" in trace and "1 / 0" in trace
    assert summary.status == "ran"
    assert _manifest(folder).tasks[0].status == "analyzed"


def test_a_failed_blocks_traceback_names_no_host_folder(tmp_path):
    """A traceback names each file from its package, with no host's folders, and no caret lines
    (Python 3.11 and 3.13 draw them differently), so one failure reads the same on every host and
    a committed sample report carries no one's home folder."""
    _, numbers, _ = runner.run_block(Crasher, _view().for_task("sim_task"), {}, Past.empty())
    (trace,) = numbers.notes
    root = str(Path(runner.__file__).resolve().parents[1])
    assert root not in trace and "/Users/" not in trace and "/home/" not in trace
    files = [line for line in trace.splitlines() if line.startswith('  File "')]
    assert files and all(not line.startswith('  File "/') for line in files)
    assert any(line.startswith('  File "wl_xeval/runner.py", line ') and line.endswith(", in run_block")
               for line in files)
    assert not any(set(line.strip()) <= set("^~") for line in trace.splitlines() if line.strip())
    assert trace.startswith("Traceback (most recent call last):\n")
    assert "    raise" in trace or "1 / 0" in trace
    assert trace.endswith("ZeroDivisionError: division by zero\n")


def test_a_traceback_keeps_its_chain():
    class Chained(Crasher):
        def result(self, task, settings, past):
            try:
                {}["missing"]
            except KeyError as error:
                raise ValueError("while reading") from error

    class Handled(Crasher):
        def result(self, task, settings, past):
            try:
                {}["missing"]
            except KeyError:
                raise ValueError("while handling")  # noqa: B904

    class Suppressed(Crasher):
        def result(self, task, settings, past):
            try:
                {}["missing"]
            except KeyError:
                raise ValueError("on its own") from None

    view = _view().for_task("sim_task")
    (trace,) = runner.run_block(Chained, view, {}, Past.empty())[1].notes
    first, _, second = trace.partition("\nThe above exception was the direct cause of the following exception:\n\n")
    assert first.endswith("KeyError: 'missing'\n") and second.endswith("ValueError: while reading\n")
    assert first.startswith("Traceback (most recent call last):\n")
    assert second.startswith("Traceback (most recent call last):\n")
    (trace,) = runner.run_block(Handled, view, {}, Past.empty())[1].notes
    first, _, second = trace.partition("\nDuring handling of the above exception, another exception occurred:\n\n")
    assert first.endswith("KeyError: 'missing'\n") and second.endswith("ValueError: while handling\n")
    (trace,) = runner.run_block(Suppressed, view, {}, Past.empty())[1].notes
    assert "KeyError" not in trace and trace.endswith("ValueError: on its own\n")
    assert trace.count("Traceback (most recent call last):") == 1


def test_where_names_a_file_from_its_package_or_by_its_name(monkeypatch, tmp_path):
    package = Path(runner.__file__).resolve().parents[1]
    assert runner._where(str(package / "wl_xeval" / "runner.py")) == "wl_xeval/runner.py"
    monkeypatch.setattr(runner.sys, "path", [str(tmp_path), str(tmp_path / "deeper")])
    assert runner._where(str(tmp_path / "deeper" / "pkg" / "mod.py")) == "pkg/mod.py"
    assert runner._where(str(tmp_path / "pkg" / "mod.py")) == "pkg/mod.py"
    assert runner._where("/nowhere/known/mod.py") == "mod.py"
    assert runner._where("<string>") == "<string>"


def test_skip_is_reported_with_its_reason(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_skip")
    folder = _run(_view(), tmp_path)
    (entry,) = _report(folder).blocks
    assert (entry.status, entry.reason, entry.numbers) == ("skipped", "no staircased trials in this session", None)
    assert not (folder / "sim_task" / "test_skip").exists()


def test_unmet_needs_skip_without_running(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_eye")
    view = _view()
    assert view.eye is None
    (entry,) = _report(_run(view, tmp_path)).blocks
    assert (entry.status, entry.reason) == ("skipped", "no eye data in this file")
    assert EyeNeeder.calls == []
    seen = sim.with_synthetic_eye(view, [EyeTruth(1, 0.2, (5.0, 0.0), (), 4.0)])
    (entry,) = _report(_run(seen, tmp_path)).blocks
    assert entry.status == "ran" and len(EyeNeeder.calls) == 1


@pytest.mark.parametrize(("need", "reason"), sorted(runner.NEED_REASONS.items()))
def test_each_need_says_why_it_is_unmet(need, reason):
    class Needy:
        needs = frozenset({need})

    empty = _view().for_task("sim_task", runs=[])
    assert runner.unmet_needs(Needy, empty) == [reason]


def test_needs_are_met_by_what_the_slice_holds():
    class Needy:
        needs = frozenset({"trials", "events", "eye_events", "pupil"})

    view = sim.with_synthetic_eye(_view(), [EyeTruth(1, 0.2, (5.0, 0.0), (), 4.0)])
    assert runner.unmet_needs(Needy, view.for_task("sim_task")) == []
    no_events = dataclasses.replace(view, events=Table.from_rows([], columns=("time_s", "code", "trial_id")))
    assert runner.unmet_needs(Needy, no_events.for_task("sim_task")) == [runner.NEED_REASONS["events"]]
    blank = dataclasses.replace(view, eye=dataclasses.replace(view.eye, detections={}, pupil={}))
    assert runner.unmet_needs(Needy, blank.for_task("sim_task")) == [runner.NEED_REASONS["eye_events"],
                                                                     runner.NEED_REASONS["pupil"]]


def test_the_manifest_records_inputs_and_provenance(tmp_path):
    view = _view()
    path = declare(tmp_path / "xtasks", "sim_task", "test_summary")
    rig = tmp_path / "session"
    (rig / "xcon").mkdir(parents=True)
    (rig / "xcon" / "runs.jsonl").write_bytes(b"x" * 10)
    (rig / "xcon" / "trials.jsonl").write_bytes(b"y" * 5)
    nwb = tmp_path / "file.nwb"
    nwb.write_bytes(b"z" * 123)
    as_nwb = dataclasses.replace(view, identity=dataclasses.replace(view.identity, source="nwb"))
    manifest = _manifest(_run(as_nwb, tmp_path, source_path=nwb))
    source, declared = manifest.inputs
    assert (source.role, source.task, source.path, source.size, source.sha256) == ("nwb", None, str(nwb), 123, None)
    assert source.mtime_utc == dt.datetime.fromtimestamp(nwb.stat().st_mtime, dt.timezone.utc)
    assert (declared.role, declared.task, declared.path) == ("declaration", "sim_task", "tasks/sim_task/analysis.toml")
    assert (declared.size, declared.sha256) == (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    assert (manifest.wl_xeval.commit, manifest.wl_xtasks_commit, manifest.created_at) == ("a" * 40, "b" * 40, NOW)
    assert manifest.wl_xeval.version == "0.0.1"
    (row,) = manifest.tasks
    assert (row.run_at, row.wl_xeval.commit, row.wl_xtasks_commit) == (NOW, "a" * 40, "b" * 40)
    assert row.notes == ["no library was given, so the declaration's citation keys were not checked"]
    assert (manifest.identifier, manifest.subject, manifest.source, manifest.synthetic) == (
        view.identity.identifier, "sim", "nwb", ["session"])
    assert manifest.session_datetime == view.identity.session_datetime
    as_rig = dataclasses.replace(view, identity=dataclasses.replace(view.identity, source="rig_record"))
    (source, _) = _manifest(_run(as_rig, tmp_path, source_path=rig)).inputs
    newest = max(item.stat().st_mtime for item in (rig / "xcon").iterdir())
    assert (source.role, source.size) == ("rig_record", 15)
    assert source.mtime_utc == dt.datetime.fromtimestamp(newest, dt.timezone.utc)
    with pytest.raises(ValueError, match="a 'sim' view is read from no file"):
        _run(view, tmp_path, source_path=nwb)


def test_with_a_library_the_citation_keys_are_checked(tmp_path, library_path):
    extra = '\n[flags]\n'  # flag settings, nothing watched
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=extra)
    (row,) = _manifest(_run(_view(), tmp_path, library=library_path)).tasks
    assert (row.status, row.notes) == ("analyzed", [])


def test_each_task_in_a_file_gets_its_own_report(tmp_path):
    view = _two_tasks()
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    declare(tmp_path / "xtasks", "other_task", "test_summary")
    folder = _run(view, tmp_path)
    assert [(row.task, row.status, row.report) for row in _manifest(folder).tasks] == [
        ("sim_task", "analyzed", "sim_task/report.json"), ("other_task", "analyzed", "other_task/report.json")]
    assert (_report(folder, "sim_task").runs, _report(folder, "other_task").runs) == ([1], [2])
    assert _numbers(folder, "test_summary", "sim_task").metrics["n_trials"] == 2
    assert _numbers(folder, "test_summary", "other_task").metrics["n_trials"] == 1
    assert [call[0].task for call in Summary.calls] == ["sim_task", "other_task"]


def test_one_task_is_rerun_without_touching_another(tmp_path):
    """wl.works' ask 1: `task=` analyzes one task and replaces only its folder. Run A, then B, then
    A again: B's folder is untouched, and the manifest keeps both rows."""
    view = _two_tasks()
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    declare(tmp_path / "xtasks", "other_task", "test_summary")
    folder = _run(view, tmp_path, task="sim_task")
    assert [row.task for row in _manifest(folder).tasks] == ["sim_task"]
    _run(view, tmp_path, task="other_task", now=NOW + dt.timedelta(hours=1))
    b_files = {path: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
               for path in sorted((folder / "other_task").rglob("*")) if path.is_file()}
    assert b_files
    later = NOW + dt.timedelta(hours=2)
    _run(view, tmp_path, task="sim_task", now=later)
    assert {path: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
            for path in sorted((folder / "other_task").rglob("*")) if path.is_file()} == b_files
    manifest = _manifest(folder)
    assert [(row.task, row.status, row.run_at) for row in manifest.tasks] == [
        ("sim_task", "analyzed", later), ("other_task", "analyzed", NOW + dt.timedelta(hours=1))]
    assert [(item.task, item.path) for item in manifest.inputs] == [
        ("sim_task", "tasks/sim_task/analysis.toml"), ("other_task", "tasks/other_task/analysis.toml")]
    assert sorted(path.name for path in folder.iterdir()) == ["manifest.json", "other_task", "sim_task"]
    assert [call[0].task for call in Summary.calls] == ["sim_task", "other_task", "sim_task"]


def test_a_task_rerun_without_its_declaration_loses_its_old_folder(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    folder = _run(_view(), tmp_path)
    assert (folder / "sim_task" / "report.json").is_file()
    (tmp_path / "xtasks" / "tasks" / "sim_task" / "analysis.toml").unlink()
    _run(_view(), tmp_path, task="sim_task")
    assert not (folder / "sim_task").exists()
    assert _manifest(folder).tasks[0].status == "no_declaration"


def test_a_task_the_file_does_not_record_is_refused(tmp_path):
    with pytest.raises(ValueError, match="the file records no task 'nonesuch'; it records sim_task"):
        _run(_view(), tmp_path, task="nonesuch")
    assert not (tmp_path / "reports").exists()


def test_runs_left_out_are_named_and_a_task_with_no_trials_runs_nothing(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    folder = _run(_view(marked_bad_runs=[1]), tmp_path, runs=[1])
    manifest = _manifest(folder)
    assert [(row.run_number, row.task, row.reason) for row in manifest.excluded] == [
        (1, "sim_task", "marked_bad"), (2, "sim_task", "not_selected")]
    (row,) = manifest.tasks
    assert (row.status, row.reason, row.report) == ("no_trials", "no trials in this task's selected runs", None)
    assert Summary.calls == []
    folder = _run(_view(), tmp_path, runs=[2])
    assert _report(folder).runs == [2] and _numbers(folder, "test_summary").metrics["n_trials"] == 1


def test_online_blocks_are_wl_xonlines_and_both_run_here(tmp_path):
    """XE1: the runner runs `offline` and `both` blocks only."""
    declare(tmp_path / "xtasks", "sim_task", "test_summary:online", "test_draw:both")
    online, both = _report(_run(_view(), tmp_path)).blocks
    assert (online.status, online.reason) == ("skipped", 'when = "online": wl-xonline runs it live, during the session')
    assert (online.version, both.status) == (2, "ran")
    assert Summary.calls == [] and len(Drawer.calls) == 1


def test_the_settings_are_resolved_over_the_blocks_defaults(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra="[blocks.settings]\nlast_n = 20\n")
    folder = _run(_view(), tmp_path)
    numbers = _numbers(folder, "test_summary")
    assert numbers.settings == {"last_n": 20, "correct": ["correct"]}
    assert (numbers.block, numbers.block_version, numbers.notes) == ("test_summary", 2, ["a test block"])
    assert numbers.metrics == {"n_trials": 3, "percent_correct": pytest.approx(2 / 3)}
    assert numbers.units == {"n_trials": "trials", "percent_correct": "fraction"}
    assert numbers.tables == {"by_outcome": [{"outcome": "correct", "n": 2}, {"outcome": "error", "n": 1}]}
    (_, settings, _), = Summary.calls
    assert settings.last_n == 20


def test_figures_are_rendered_and_listed(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_draw")
    drawn = []
    folder = _run(_view(), tmp_path, render=lambda figure: drawn.append(figure) or PNG)
    (entry,) = _report(folder).blocks
    assert [(item.name, item.title, item.alt, item.file) for item in entry.figures] == [
        ("outcomes", "Outcomes", "A bar per outcome.", "test_draw/outcomes.png")]
    assert (folder / "sim_task" / "test_draw" / "outcomes.png").read_bytes() == PNG
    assert drawn == ["a figure"]


def test_a_figure_that_cannot_be_drawn_fails_its_block(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_draw", "test_summary")

    def broken(figure):
        raise RuntimeError("no canvas")

    folder = _run(_view(), tmp_path, render=broken)
    draw, summary = _report(folder).blocks
    assert (draw.status, draw.figures, draw.numbers) == ("failed", [], None)
    assert draw.reason == "figure 'outcomes' could not be rendered: RuntimeError: no canvas"
    assert not (folder / "sim_task" / "test_draw").exists()
    assert summary.status == "ran"


def test_a_file_over_its_bound_fails_its_block_naming_the_bound(tmp_path, monkeypatch):
    """wl.works' ask 3, in the run: the file is refused whole and its block says which bound."""
    declare(tmp_path / "xtasks", "sim_task", "test_draw", "test_summary")
    monkeypatch.setitem(report.BOUNDS, ".png", ("FIGURE_MAX_BYTES", 10))
    folder = _run(_view(), tmp_path)
    draw, summary = _report(folder).blocks
    assert draw.status == "failed"
    assert draw.reason == f"test_draw/outcomes.png is {len(PNG)} bytes, over its bound FIGURE_MAX_BYTES (10 bytes)"
    assert not (folder / "sim_task" / "test_draw").exists()
    assert summary.status == "ran" and (folder / "sim_task" / "test_summary" / "numbers.json").is_file()


def test_a_report_over_its_bound_writes_nothing(tmp_path, monkeypatch):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    monkeypatch.setitem(report.BOUNDS, "report.json", ("REPORT_MAX_BYTES", 10))
    with pytest.raises(report.ReportTooLarge, match="sim_task/report.json is .* REPORT_MAX_BYTES"):
        _run(_view(), tmp_path)
    assert not (tmp_path / "reports").exists()


EXPECT = ('\n[[expectations]]\nid = "bar"\nmetric = "test_summary.percent_correct"\nat_least = 0.6\n'
          'basis = "pi 2026-12-06: a test bar"\n'
          '\n[[expectations]]\nid = "enough"\nmetric = "test_summary.percent_correct"\nat_least = 0.5\nmin_n = 50\n'
          'basis = "[@a; @b]"\nnote = "a note"\n'
          '\n[[expectations]]\nid = "eye"\nmetric = "test_eye.n_saccades"\nat_least = 1\n'
          'basis = "engineering: a test"\n')


def test_expectations_are_judged_and_written_in_the_report(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_eye", extra=EXPECT)
    bar, enough, eye = _report(_run(_view(), tmp_path)).expectations
    assert (bar.id, bar.result, bar.value, bar.n, bar.basis.kind, bar.basis.text) == (
        "bar", "met", pytest.approx(2 / 3), 3, "pi_rule", "a test bar")
    assert (enough.result, enough.reason, enough.basis.keys, enough.note) == (
        "not_evaluable", "3 trials, needs 50", ["a", "b"], "a note")
    assert (eye.result, eye.reason) == ("not_evaluable", "test_eye skipped: no eye data in this file")


def test_an_expectation_on_a_block_whose_files_failed_is_not_evaluable(tmp_path, monkeypatch):
    """A block failed by its files' bound after it ran is judged as failed, not from numbers the
    report does not keep."""
    declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_eye", extra=EXPECT)
    monkeypatch.setitem(report.BOUNDS, "numbers.json", ("NUMBERS_MAX_BYTES", 10))
    bar, _, _ = _report(_run(_view(), tmp_path)).expectations
    assert (bar.result, bar.value) == ("not_evaluable", None)
    assert bar.reason.startswith("test_summary failed: test_summary/numbers.json is ")


WATCHED = '\n[flags]\nmin_sessions = 2\nwatch = ["test_summary.percent_correct"]\n'


def _past_of(*values):
    """A past of earlier sessions holding `values` of `test_summary.percent_correct`, version 2."""
    sessions = []
    for day, value in enumerate(values):
        when = NOW - dt.timedelta(days=30 - day)
        manifest = ReportManifest(identifier=f"past{day}", subject="sim", session_id="s", session_datetime=when,
                                  demo=False, source="sim", wl_xeval=report.WlXeval(version="0.0.1"), created_at=when)
        numbers = BlockNumbers(block="test_summary", block_version=2, metrics={"percent_correct": value},
                               units={"percent_correct": "fraction"})
        task_report = TaskReport(task="sim_task", task_hashes=[], runs=[1], blocks=[],
                                 declaration=report.DeclarationRef(path="tasks/sim_task/analysis.toml", version="v"))
        sessions.append(PastSession(f"past{day}", when, manifest, task_report, {"test_summary": numbers}))
    return Past(tuple(sessions))


def test_watched_metrics_are_flagged_against_the_past_handed_to_the_blocks(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=WATCHED)
    past = _Past()
    past.past = _past_of(0.1, 0.12, 0.08, 0.1)
    folder = _run(_view(), tmp_path, read_past=past)
    (flagged,) = _report(folder).flags
    assert (flagged.metric, flagged.direction, flagged.n_past, flagged.compared) == (
        "test_summary.percent_correct", "above", 4, ["past0", "past1", "past2", "past3"])
    assert flagged.value == pytest.approx(2 / 3) and flagged.median == pytest.approx(0.1)
    assert _report(folder).flag_notes == []
    ((_, _, given),) = Summary.calls
    assert given.past is past.past.past and given.notes is past.past.notes
    # Sessions without a report on disk are compared, and none is listed as an input.
    assert [item.role for item in _manifest(folder).inputs] == ["declaration"]
    past.past = _past_of(0.1)
    assert _report(_run(_view(), tmp_path, read_past=past)).flag_notes == [
        "test_summary.percent_correct: 1 past session, needs 2"]


def test_a_watched_metric_of_a_block_that_did_not_run_is_a_note(tmp_path, monkeypatch):
    nothing = "test_summary.percent_correct: no value this session, so nothing is compared"
    past = _Past()
    past.past = _past_of(0.1, 0.12, 0.08, 0.1)
    declare(tmp_path / "xtasks", "sim_task", "test_summary:online", extra=WATCHED)
    assert _report(_run(_view(), tmp_path, read_past=past)).flag_notes == [nothing]
    declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_eye",
            extra='\n[flags]\nmin_sessions = 2\nwatch = ["test_eye.n_saccades"]\n')
    assert _report(_run(_view(), tmp_path, read_past=past)).flag_notes == [
        "test_eye.n_saccades: no value this session, so nothing is compared"]
    # A block whose files were refused ran, but its numbers are not the report's: nothing is compared.
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=WATCHED)
    monkeypatch.setitem(report.BOUNDS, "numbers.json", ("NUMBERS_MAX_BYTES", 10))
    assert _report(_run(_view(), tmp_path, read_past=past)).flag_notes == [nothing]


def test_a_session_with_no_date_is_compared_with_nothing(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=WATCHED)
    view = _view()
    undated = dataclasses.replace(view, identity=dataclasses.replace(view.identity, session_datetime=None))
    past = _Past()
    past.past = _past_of(0.1, 0.12, 0.08, 0.1)
    reported = _report(_run(undated, tmp_path, read_past=past))
    assert (reported.flags, reported.flag_notes) == (
        [], ["this session has no date, so no earlier session is compared with it"])


class _Neural(Summary):
    name = "test_neural"
    needs = frozenset({"trials", "units"})
    calls: list = []


def test_a_watched_neural_metric_refuses_its_task_alone(tmp_path):
    """The PI's rule (2026-12-06): a neural metric is compared within one brain area, which the past
    carries from phase 2. Watching one refuses that task's declaration; the file's other task runs."""
    declare(tmp_path / "xtasks", "sim_task", "test_neural",
            extra='\n[flags]\nwatch = ["test_neural.percent_correct"]\n')
    declare(tmp_path / "xtasks", "other_task", "test_summary")
    folder = _run(_two_tasks(), tmp_path, registry=REGISTRY | {"test_neural": _Neural})
    refused, analyzed = _manifest(folder).tasks
    assert (refused.task, refused.status) == ("sim_task", "declaration_refused")
    assert refused.lines == ["flags.watch[0]: 'test_neural.percent_correct' is a neural metric, compared only "
                             "within one brain area, which the past reports do not carry until phase 2"]
    assert (analyzed.task, analyzed.status) == ("other_task", "analyzed")
    assert _report(folder, "other_task").blocks[0].status == "ran"
    assert not (folder / "sim_task").exists() and _Neural.calls == []
    declare(tmp_path / "xtasks", "sim_task", "test_neural",
            extra='\n[[expectations]]\nid = "n"\nmetric = "test_neural.n_trials"\nat_least = 1\n'
                  'basis = "engineering: a test"\n')
    (expectation,) = _report(_run(_view(), tmp_path, registry=REGISTRY | {"test_neural": _Neural})).expectations
    assert expectation.reason.startswith("test_neural skipped: no units in this file")


def test_without_a_past_reader_the_reports_tree_is_read(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    earlier = sim.synthetic_session([SimTrial("correct")], session_datetime=NOW - dt.timedelta(days=1))
    _run(earlier, tmp_path, read_past=None)
    _run(_view(), tmp_path, read_past=None)
    (_, (_, _, given)) = Summary.calls
    assert [session.identifier for session in given.sessions()] == [earlier.identity.identifier]


def test_the_past_s_notes_reach_the_row_counted_past_five(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    past = _Past()
    past.past = Past((), tuple(f"note {index}" for index in range(8)))
    (row,) = _manifest(_run(_view(), tmp_path, read_past=past)).tasks
    assert row.notes == ["no library was given, so the declaration's citation keys were not checked",
                         *(f"note {index}" for index in range(5)), "and 3 more past reports could not be read"]
    past.past = Past((), tuple(f"note {index}" for index in range(5)))
    (row,) = _manifest(_run(_view(), tmp_path, read_past=past)).tasks
    assert row.notes[1:] == [f"note {index}" for index in range(5)]


def test_a_manifest_over_its_bound_writes_nothing(tmp_path, monkeypatch):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    monkeypatch.setitem(report.BOUNDS, "manifest.json", ("MANIFEST_MAX_BYTES", 10))
    with pytest.raises(report.ReportTooLarge, match="manifest.json is .* MANIFEST_MAX_BYTES"):
        _run(_view(), tmp_path)
    assert not (tmp_path / "reports" / "sim" / _view().identity.identifier).exists()


class _Painter(Drawer):
    """`test_draw`, drawing a real figure in the lab's style."""

    def result(self, task, settings, past):
        fig = figures.new_figure(3.5, 2.6)
        fig.add_subplot().plot([0, 1], [0, 1])
        return BlockResult(metrics={"value": None}, figures=(Figure("outcomes", "Outcomes", "A line.", fig),))


def test_without_a_renderer_figures_are_rendered_to_png(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_draw")
    folder = _run(_view(), tmp_path, render=None, registry=REGISTRY | {"test_draw": _Painter})
    (entry,) = _report(folder).blocks
    assert entry.status == "ran"
    png = (folder / "sim_task" / "test_draw" / "outcomes.png").read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and png != PNG


def test_run_block_isolates_one_block(tmp_path):
    """wl-xonline's ask XE5: one block, isolated as the runner isolates it, never raising."""
    task = _view().for_task("sim_task")
    entry, numbers, figures = runner.run_block(Crasher, task, {}, Past.empty())
    assert (entry.name, entry.version, entry.status, figures) == ("test_crash", 1, "failed", ())
    assert numbers.notes and "ZeroDivisionError" in numbers.notes[0]
    entry, numbers, figures = runner.run_block(Skipper, task, {}, Past.empty())
    assert (entry.status, numbers, figures) == ("skipped", None, ())
    entry, numbers, figures = runner.run_block(Drawer, task, {}, Past.empty())
    assert (entry.status, entry.numbers, [figure.name for figure in figures]) == (
        "ran", "test_draw/numbers.json", ["outcomes"])
    assert numbers.metrics == {"value": None}


def test_a_result_that_cannot_be_written_fails_its_block():
    class Odd(Drawer):
        def result(self, task, settings, past):
            from wl_xeval.blocks import BlockResult

            return BlockResult(metrics={"value": 1.0}, tables={"odd": Table({"thing": [object()]})})

    entry, numbers, _ = runner.run_block(Odd, _view().for_task("sim_task"), {}, Past.empty())
    assert (entry.status, numbers) == ("failed", None)
    assert entry.reason.startswith("its result cannot be written: ")


def test_a_long_reason_and_traceback_are_cut_saying_so():
    class Loud(Crasher):
        def result(self, task, settings, past):
            raise ValueError("x" * 5000)

    class Louder(Crasher):
        def result(self, task, settings, past):
            raise ValueError("y" * 30000)

    entry, _, _ = runner.run_block(Loud, _view().for_task("sim_task"), {}, Past.empty())
    assert entry.reason == "ValueError: " + "x" * (runner.REASON_CHARS - 12) + " [3012 characters cut]"
    _, numbers, _ = runner.run_block(Louder, _view().for_task("sim_task"), {}, Past.empty())
    (trace,) = numbers.notes
    assert trace.startswith("[") and " characters cut] " in trace and trace.endswith("y" * 100 + "\n")
    assert len(trace) < runner.TRACEBACK_CHARS + 40


def test_the_reader_notes_and_path_named_tasks_reach_the_manifest(tmp_path):
    view = dataclasses.replace(_view(), notes=("words.jsonl line 3: not a word",))
    rows = view.runs.rows()
    for row in rows:
        row["task"] = "/placeholder-root/tasks/sim_task.py"
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    manifest = _manifest(_run(view, tmp_path))
    assert manifest.notes == ["words.jsonl line 3: not a word", *view.task_notes()]
    assert len(view.task_notes()) == 2 and "read as 'sim_task'" in view.task_notes()[0]
    assert [row.task for row in manifest.tasks] == ["sim_task"]


def test_a_reports_task_hashes_are_its_own_runs(tmp_path):
    view = _two_tasks()
    rows = view.runs.rows()
    rows[0]["task_hash"], rows[1]["task_hash"] = "sha256:b", "sha256:a"
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    declare(tmp_path / "xtasks", "other_task", "test_summary")
    folder = _run(view, tmp_path)
    assert _report(folder, "sim_task").task_hashes == ["sha256:b"]
    assert _report(folder, "other_task").task_hashes == ["sha256:a"]
    rows[1]["task"] = "sim_task"
    folder = _run(dataclasses.replace(view, runs=Table.from_rows(rows)), tmp_path)
    assert _report(folder).task_hashes == ["sha256:a", "sha256:b"]
    assert _report(folder).declaration.version.startswith("sha256:")


def test_every_file_written_is_strict_json_and_reads_back(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_crash", "test_draw")
    folder = _run(_view(), tmp_path)
    for path in folder.rglob("*.json"):
        json.loads(path.read_bytes(), parse_constant=lambda constant, path=path: pytest.fail(f"{path}: {constant}"))
    _manifest(folder), _report(folder)
    assert {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()} == {
        "manifest.json", "sim_task/report.json", "sim_task/test_summary/numbers.json",
        "sim_task/test_crash/numbers.json", "sim_task/test_draw/numbers.json", "sim_task/test_draw/outcomes.png"}
    assert not list((tmp_path / "reports" / "sim").glob("*.partial-*"))


class _Reader(Summary):
    """A block that runs last: it reads this session's other blocks' numbers."""

    name = "test_reader"
    runs_last = True
    calls: list = []

    def result(self, task, settings, past):
        return BlockResult(metrics={"n_trials": float(len(past.this_session.numbers)), "percent_correct": None})


def test_a_block_that_runs_last_reads_the_others_numbers(tmp_path):
    """`history`'s path: a block that `runs_last`, declared first, runs after the others and is
    handed their numbers as written; the others are handed none; every block, the declaration's
    version; the report keeps the declared order; the past is read with its demos."""
    registry = {**REGISTRY, "test_reader": _Reader}
    _Reader.calls = []
    declare(tmp_path / "xtasks", "sim_task", "test_reader", "test_summary", "test_skip", "test_draw")
    past = _Past()
    folder = _run(_view(), tmp_path, read_past=past, registry=registry)
    report_ = _report(folder)
    assert [entry.name for entry in report_.blocks] == ["test_reader", "test_summary", "test_skip", "test_draw"]
    ((_, _, given),) = _Reader.calls
    assert list(given.this_session.numbers) == ["test_summary", "test_draw"]
    assert given.this_session.numbers["test_summary"] == _numbers(folder, "test_summary")
    assert given.this_session.declaration_version == report_.declaration.version
    ((_, _, other),) = Summary.calls
    assert dict(other.this_session.numbers) == {} and other.this_session.declaration_version == \
        report_.declaration.version
    assert _numbers(folder, "test_reader").metrics["n_trials"] == 2
    assert [asked[3] for asked in past.asked] == [True]


def test_a_block_that_runs_after_another_is_handed_no_numbers_unless_it_runs_last(tmp_path):
    """Only a block that `runs_last` is handed this session's numbers: one declared after another
    block, which ran before it, is handed none."""
    Summary.calls = []
    declare(tmp_path / "xtasks", "sim_task", "test_draw", "test_summary")
    _run(_view(), tmp_path)
    ((_, _, given),) = Summary.calls
    assert dict(given.this_session.numbers) == {}


def test_a_block_that_runs_last_is_handed_a_failed_blocks_numbers_as_written(tmp_path):
    """A block that failed in its `run` writes every metric null, and those are what is handed;
    one skipped writes none, and is handed none."""
    registry = {**REGISTRY, "test_reader": _Reader}
    _Reader.calls = []
    declare(tmp_path / "xtasks", "sim_task", "test_reader", "test_crash", "test_skip")
    _run(_view(), tmp_path, registry=registry)
    ((_, _, given),) = _Reader.calls
    assert list(given.this_session.numbers) == ["test_crash"]
    assert given.this_session.numbers["test_crash"].metrics == {"ratio": None}


# ---------------------------------------------------------------------------
# A side report: the past read from the live tree, the report written apart (`past_from`)
# ---------------------------------------------------------------------------

def _tree_state(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file and folder under `root`, a file with its bytes and mtime, so any write shows."""
    return {path.relative_to(root).as_posix(): ((path.read_bytes(), path.stat().st_mtime_ns) if path.is_file()
                                                 else (b"", 0)) for path in sorted(root.rglob("*"))}


def _live_tree(tmp_path: Path, *values: int):
    """Live reports under `tmp_path / "reports"`, one a day before NOW for each count of correct trials
    (of 10), each reading its past from the tree itself. Their views, oldest first."""
    views = []
    for day, correct in enumerate(values):
        trials = [SimTrial("correct" if index < correct else "error") for index in range(10)]
        view = sim.synthetic_session(trials, session_datetime=NOW - dt.timedelta(days=len(values) - day))
        _run(view, tmp_path, read_past=None)
        views.append(view)
    return views


def test_a_side_report_reads_the_live_tree_and_writes_nothing_there(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=WATCHED)
    live = _live_tree(tmp_path, 1, 2, 1, 2)
    before = _tree_state(tmp_path / "reports")
    Summary.calls.clear()
    folder = _run(_view(), tmp_path, read_past=None, reports_root=tmp_path / "side", past_from=tmp_path / "reports")
    assert folder == tmp_path / "side" / "sim" / _view().identity.identifier
    assert _tree_state(tmp_path / "reports") == before  # not a file, folder or lock more, nor one touched
    assert not (tmp_path / "reports" / "sim" / f".{_view().identity.identifier}.lock").exists()
    ((_, _, given),) = Summary.calls
    assert [session.identifier for session in given.sessions()] == [view.identity.identifier for view in live]
    assert given.this_session.side is True
    assert _manifest(folder).side is True
    # A live run's manifest is not a side one.
    assert _manifest(_run(_view(), tmp_path, read_past=None)).side is False


def test_a_side_report_raises_no_flags_even_where_a_value_would_flag(tmp_path):
    """The PI, 2026-12-07: a side report shows numbers and history only; flags come from
    full-session reports. Its report says so in plain words, and compares no past report."""
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=WATCHED)
    live = _live_tree(tmp_path, 1, 2, 1, 2)
    side = _run(_view(), tmp_path, read_past=None, reports_root=tmp_path / "side", past_from=tmp_path / "reports")
    written = _report(side)
    assert written.flags == []
    assert written.flag_notes == ["flags are not raised on a report covering only some runs"] == [runner.SIDE_NOTE]
    assert [item.role for item in _manifest(side).inputs] == ["declaration"]
    assert _numbers(side, "test_summary").metrics["percent_correct"] == pytest.approx(2 / 3)
    # The same session against the same past, as a live report, would flag: the value is far out.
    (flagged,) = _report(_run(_view(), tmp_path, read_past=None)).flags
    assert (flagged.metric, flagged.direction, flagged.compared) == (
        "test_summary.percent_correct", "above", [view.identity.identifier for view in live])
    # Nothing watched, it still says so.
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    side = _run(_view(), tmp_path, read_past=None, reports_root=tmp_path / "side", past_from=tmp_path / "reports")
    assert (_report(side).flags, _report(side).flag_notes) == ([], [runner.SIDE_NOTE])


def test_a_side_report_hands_its_reader_the_live_tree(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    (tmp_path / "live").mkdir()
    past = _Past()
    _run(_view(), tmp_path, read_past=past, reports_root=tmp_path / "side", past_from=tmp_path / "live")
    assert past.asked == [(tmp_path / "live", "sim", "sim_task", True)]
    _run(_view(), tmp_path, read_past=past)
    assert past.asked[-1] == (tmp_path / "reports", "sim", "sim_task", True)


def test_a_block_that_runs_last_is_told_its_report_is_a_side_one(tmp_path):
    _Reader.calls.clear()
    declare(tmp_path / "xtasks", "sim_task", "test_summary", "test_reader")
    (tmp_path / "live").mkdir()
    _run(_view(), tmp_path, registry=REGISTRY | {"test_reader": _Reader}, reports_root=tmp_path / "side",
         past_from=tmp_path / "live")
    ((_, _, given),) = _Reader.calls
    assert given.this_session.side is True
    _run(_view(), tmp_path, registry=REGISTRY | {"test_reader": _Reader})
    assert _Reader.calls[-1][2].this_session.side is False


@pytest.mark.parametrize("where", ["missing", "same", "side_inside_live", "live_inside_side"])
def test_a_side_report_is_never_written_into_the_tree_it_reads(tmp_path, where):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    live, side = {"missing": (tmp_path / "nowhere", tmp_path / "side"),
                  "same": (tmp_path / "reports", tmp_path / "reports"),
                  "side_inside_live": (tmp_path / "reports", tmp_path / "reports" / "side"),
                  "live_inside_side": (tmp_path / "side" / "live", tmp_path / "side")}[where]
    if where != "missing":
        live.mkdir(parents=True)
    with pytest.raises(ValueError, match="not a folder that exists" if where == "missing" else "one holds the other"):
        _run(_view(), tmp_path, reports_root=side, past_from=live)
    assert not (side / "sim").exists() and not (live / "sim").exists() and not (tmp_path / "nowhere").exists()


def test_a_side_and_a_live_report_are_never_merged(tmp_path):
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    (tmp_path / "live").mkdir()
    view = _two_tasks()
    folder = _run(view, tmp_path, task="sim_task")
    before = _tree_state(folder)
    with pytest.raises(ValueError, match="holds a live report, and this run writes a side one"):
        _run(view, tmp_path, task="other_task", past_from=tmp_path / "live")
    assert _tree_state(folder) == before
    side = tmp_path / "side"
    folder = _run(view, tmp_path, task="sim_task", reports_root=side, past_from=tmp_path / "live")
    before = _tree_state(folder)
    with pytest.raises(ValueError, match="holds a side report, and this run writes a live one"):
        _run(view, tmp_path, task="other_task", reports_root=side)
    assert _tree_state(folder) == before
    # Two side runs of one file's tasks merge as any two runs do.
    folder = _run(view, tmp_path, task="other_task", reports_root=side, past_from=tmp_path / "live")
    assert [(row.task, row.status) for row in _manifest(folder).tasks] == [
        ("sim_task", "analyzed"), ("other_task", "no_declaration")]
    assert _manifest(folder).side is True


def test_this_runs_rows_carry_the_manifests_created_at_as_the_same_text(tmp_path):
    """wl-xpreproc counts as its run's only the manifest rows whose `run_at` equals the manifest's
    `created_at` (its f1f5a62, told to us 2026-12-08): both are stamped from one datetime and must
    serialise to the same text, microseconds and offset included, while an older row keeps its own."""
    view = _two_tasks()
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    declare(tmp_path / "xtasks", "other_task", "test_summary")
    first = dt.datetime(2026, 12, 8, 9, 30, 1, 123456, tzinfo=dt.timezone(dt.timedelta(hours=1)))
    folder = _run(view, tmp_path, task="other_task", now=first)
    later = first + dt.timedelta(hours=1, microseconds=7)
    _run(view, tmp_path, task="sim_task", now=later)
    raw = json.loads((folder / "manifest.json").read_text())
    ours = [row["task"] for row in raw["tasks"] if row["run_at"] == raw["created_at"]]
    assert ours == ["sim_task"]
    assert [row["run_at"] for row in raw["tasks"] if row["task"] == "other_task"] != [raw["created_at"]]
