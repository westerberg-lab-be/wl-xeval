"""The session model: a file's tasks by their declared names, and one task's slice of it."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import numpy as np
import pytest

from wl_xeval import preproc, sim
from wl_xeval.sim import SimTrial
from wl_xeval.session import SETTING_PREFIX, Exclusion, Identity, SessionView, key_column, split_settings, task_name
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"


def _identity() -> Identity:
    return Identity(identifier="t", subject="A", session_id="2027-01-14_01",
                    session_datetime=dt.datetime(2027, 1, 14, tzinfo=dt.timezone.utc), rig=None, montage_id=None,
                    activation_id=None, supersedes_activation_id=None, demo=False, source="nwb")


def _view(runs: list[dict], trials: list[dict], conditions=None, events=None) -> SessionView:
    return SessionView(identity=_identity(), runs=Table.from_rows(runs), blocks=Table(),
                       trials=Table.from_rows(trials, columns=None if trials else ["trial_id", "run_number"]),
                       conditions=conditions or {},
                       events=Table.from_rows(events or [], columns=["time_s", "code", "trial_id"]))


def test_tasks_are_declared_names_in_run_order():
    view = _view([{"run_number": n, "task": task, "task_file": f"/x/{task}.py", "marked_bad": False}
                  for n, task in ((1, "b_task"), (2, "a_task"), (3, "b_task"))], [])
    assert view.tasks() == ["b_task", "a_task"]
    assert view.task_notes() == ()
    assert view.for_task("b_task").run_numbers == (1, 3)


def test_a_task_name_is_kept_and_a_path_becomes_its_stem():
    assert task_name("popout_search", "/elsewhere/other.py") == ("popout_search", False)
    assert task_name("/tmp/tasks/search.py", None) == ("search", True)
    assert task_name("Not A Name", "/x/declared_file.py") == ("declared_file", True)
    assert task_name(None, None) == (None, False)


def test_an_old_record_s_path_becomes_its_stem_and_is_noted(preproc_root, tmp_path):
    (tmp_path / "xcon").mkdir()
    shutil.copy(FIXTURES / "mixed-old-new-runs.jsonl", tmp_path / "xcon" / "runs.jsonl")
    view = preproc.read_rig_session(tmp_path, "REFERENCE", identifier="mixed")
    assert view.tasks() == ["search"]
    assert view.for_task("search").run_numbers == (1, 2, 3)
    [note] = view.task_notes()
    assert note.startswith("run 1: ")
    assert "/tmp/claude-501/s/890777002418/scratchpad/mixed/tasks/search.py" in note
    assert "'search'" in note


def test_marked_bad_runs_are_left_out_and_named():
    view = sim.synthetic_session([sim.SimTrial("correct", run=run) for run in (1, 1, 2, 2, 3)],
                                 marked_bad_runs=(2,))
    whole = view.for_task("sim_task")
    assert whole.run_numbers == (1, 3)
    assert whole.excluded == (Exclusion(2, "marked_bad"),)
    assert list(whole.trials["run_number"]) == [1, 1, 3]
    assert set(whole.events["trial_id"]) <= {1, 2, 5}

    chosen = view.for_task("sim_task", runs=[1])
    assert chosen.run_numbers == (1,)
    assert chosen.excluded == (Exclusion(2, "marked_bad"), Exclusion(3, "not_selected"))
    assert list(chosen.trials["trial_id"]) == [1, 2]

    with_bad = view.for_task("sim_task", include_marked_bad=True)
    assert with_bad.run_numbers == (1, 2, 3)
    assert with_bad.excluded == ()
    assert with_bad.task == "sim_task" and with_bad.session is view

    assert view.for_task("other").run_numbers == ()


def test_setting_falls_back_to_the_condition_then_nan():
    trials = [{"trial_id": n, "run_number": 1, "condition": condition, "setting_size": size}
              for n, condition, size in ((1, "a", 4.0), (2, "b", None), (3, "a", None), (4, "c", 8.0))]
    conditions = {"a": {"color": "red"}, "b": {"size": 6, "color": None}, "c": {"size": 7}}
    view = _view([{"run_number": 1, "task": "t_one", "task_file": None, "marked_bad": False}], trials, conditions)
    part = view.for_task("t_one")
    np.testing.assert_array_equal(part.setting("size"), [4.0, 6.0, np.nan, 8.0])
    assert part.setting("size").dtype == np.float64
    assert list(part.setting("color")) == ["red", "", "red", ""]
    assert np.isnan(part.setting("absent")).all() and len(part.setting("absent")) == 4


def test_event_time_is_nan_without_the_code():
    view = sim.synthetic_session([sim.SimTrial("correct", go_s=0.5, rig_rt_s=0.2), sim.SimTrial("abort", go_s=None),
                                  sim.SimTrial("correct", go_s=0.3, rig_rt_s=0.25)])
    part = view.for_task("sim_task")
    starts = part.trials["start_s"]
    go = part.event_time(sim.GO_CODE)
    assert go[0] == pytest.approx(starts[0] + 0.5) and np.isnan(go[1]) and go[2] == pytest.approx(starts[2] + 0.3)
    onset = part.event_time(sim.ONSET_CODE)
    assert onset[0] == pytest.approx(starts[0] + 0.7) and np.isnan(onset[1])
    assert np.isnan(part.event_time(9999)).all()


def test_settings_split_into_varying_columns_and_condition_constants():
    columns, conditions = split_settings(
        ["a", "a", "b"],
        [{"size": 4, "look": {"k": 1}, "hold": 0.5}, {"size": 5, "look": {"k": 1}, "hold": 0.5},
         {"size": 5, "look": {"k": 2}, "hold": 0.5, "extra": 1}])
    assert columns == {"setting_size": [4, 5, 5], "setting_look": ['{"k": 1}', '{"k": 1}', '{"k": 2}'],
                       "setting_extra": [None, None, 1]}
    assert conditions == {"a": {"look": {"k": 1}, "hold": 0.5}, "b": {"size": 5, "look": {"k": 2}, "hold": 0.5,
                                                                      "extra": 1}}


def _keyed():
    """Three trials: `odd_color` varies (a column), `ring` never does (the conditions'), `look` is
    an object held by one condition alone, and the array drew 6 while the setting `set_size` says
    4 or 8."""
    trials = [SimTrial("correct", condition="a", set_size=6,
                       settings={"odd_color": "red", "ring": 8, "set_size": 4, "look": {"k": 1}}),
              SimTrial("correct", condition="a", set_size=6,
                       settings={"odd_color": "green", "ring": 8, "set_size": 8, "look": {"k": 1}}),
              SimTrial("correct", condition="b", set_size=6, settings={"odd_color": "red", "ring": 8, "set_size": 8})]
    view = sim.synthetic_session(trials)
    return view.trials, view.conditions


def test_a_key_is_the_trials_column_else_the_setting_s_column_else_its_conditions_constant():
    """The coordinator's ruling (2026-12-06): a grouping key may be a task setting's own name."""
    trials, conditions = _keyed()
    assert SETTING_PREFIX == "setting_"
    name, values = key_column(trials, "condition", conditions)
    assert (name, list(values)) == ("condition", ["a", "a", "b"])
    # A setting that varied: its column, by its own name or the column's.
    for key in ("odd_color", "setting_odd_color"):
        name, values = key_column(trials, key, conditions)
        assert (name, list(values)) == ("setting_odd_color", ["red", "green", "red"])
    # The trials' own column wins: `set_size` is the array's drawn count, the setting is asked for by its column.
    name, values = key_column(trials, "set_size", conditions)
    assert (name, list(values)) == ("set_size", [6, 6, 6])
    name, values = key_column(trials, "setting_set_size", conditions)
    assert (name, list(values)) == ("setting_set_size", [4, 8, 8])
    # A setting that never varied lives in the conditions; it is read from each trial's condition.
    for key in ("ring", "setting_ring"):
        name, values = key_column(trials, key, conditions)
        assert (name, list(values), values.dtype.kind) == ("setting_ring", [8, 8, 8], "i")
        assert not values.flags.writeable
    # An object that varied is its column's JSON text.
    name, values = key_column(trials, "look", conditions)
    assert (name, list(values)) == ("setting_look", ['{"k": 1}', '{"k": 1}', None])
    # A constant object is its JSON text too, as `split_settings` writes one; a condition without
    # the setting (as a reader other than `split_settings` may give) holds None.
    held = Table({"condition": ["a", "b", "a"]})
    name, values = key_column(held, "look", {"a": {"look": {"k": [1, 2]}}, "b": {}})
    assert (name, list(values)) == ("setting_look", ['{"k": [1, 2]}', None, '{"k": [1, 2]}'])
    assert key_column(trials, "nonesuch", conditions) is None
    assert key_column(trials, "setting_nonesuch", conditions) is None
    # Without a condition column, only columns are found.
    bare = Table({"trial_id": [1, 2]})
    assert key_column(bare, "ring", {"a": {"ring": 8}}) is None
