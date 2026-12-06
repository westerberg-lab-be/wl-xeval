"""The `session_stats` block: how many trials the task's runs held and how long they ran, the fluid
its trials commanded, the trials and rewards over time, and what the people at the rig did (their
acts on a setting, their pauses).

The sessions are synthetic (`sim.SimTrial`, with the runs, controls and changes a test writes in)
and wl-xcon's fixture sessions, read through wl-preproc's readers. Each figure the block draws is
held to `figures.polish_problems` and shows no underscore.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.patches import StepPatch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from pydantic import ValidationError

from wl_xeval import blocks, preproc, runner, sim
from wl_xeval.figures import MAGENTA, NAVY, polish_problems
from wl_xeval.past import Past
from wl_xeval.report import dump
from wl_xeval.session_stats import PAUSE, SETTING_KINDS, SessionStats, acts
from wl_xeval.sim import SimTrial
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())

CHANGE_COLUMNS = ("time_s", "run_number", "kind", "change", "name")
CONTROL_COLUMNS = ("time_s", "run_number", "kind", "by_kind", "detail")


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


def _run(task, **settings):
    return SessionStats().run(task, SessionStats.Settings(**settings), Past.empty())


def _with_runs(view, spans):
    """`view` with each run's start and stop set from `spans` (run number -> (start, stop))."""
    rows = [{**row, "start_s": spans[row["run_number"]][0], "stop_s": spans[row["run_number"]][1]}
            for row in view.runs.rows()]
    return dataclasses.replace(view, runs=Table.from_rows(rows, columns=view.runs.columns))


def _moved(view, *, run, by_s):
    """`view` with run `run` and its trials `by_s` seconds later."""
    rows = [{**row, **({"start_s": row["start_s"] + by_s, "stop_s": row["stop_s"] + by_s}
                       if row["run_number"] == run else {})} for row in view.runs.rows()]
    later = view.trials["run_number"] == run
    trials = Table({**{name: view.trials[name] for name in view.trials.columns},
                    **{name: np.where(later, view.trials[name] + by_s, view.trials[name])
                       for name in ("start_s", "stop_s")}})
    return dataclasses.replace(view, runs=Table.from_rows(rows, columns=view.runs.columns), trials=trials)


def _with_records(view, changes=(), controls=()):
    return dataclasses.replace(view, parameter_changes=Table.from_rows(changes, columns=CHANGE_COLUMNS),
                               controls=Table.from_rows(controls, columns=CONTROL_COLUMNS))


def _rigrecords():
    return importlib.import_module(preproc.PREPROC + ".events.rigrecords")


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["session_stats"] is SessionStats
    assert blocks.block_problems(SessionStats) == []
    assert (SessionStats.name, SessionStats.version, SessionStats.needs) == ("session_stats", 2,
                                                                             frozenset({"trials"}))
    assert SessionStats.Settings().model_dump() == {"bin_s": 300.0}
    assert {key: (metric.unit, metric.flaggable, metric.count) for key, metric in SessionStats.metrics.items()} == {
        "total_trials": ("trials", True, None),
        "n_runs": ("runs", False, None),
        "run_time_s": ("s", True, None),
        "span_s": ("s", True, None),
        "n_rewarded": ("trials", True, None),
        "fluid_commanded_ml": ("mL", True, None),
        "fluid_trials_ml": ("mL", True, None),
        "fluid_manual_ml": ("mL", True, None),
        "trials_per_min": ("trials/min", True, "total_trials"),
        "n_parameter_changes": ("acts", True, None),
        "n_pauses": ("pauses", True, None)}
    for refused in ({"bin_s": 0.5}, {"bin_s": 0}, {"bin_s": -300}, {"extra": 1}):
        with pytest.raises(ValidationError):
            SessionStats.Settings(**refused)
    assert SessionStats.Settings(bin_s=1).bin_s == 1.0


def test_fluid_is_the_sum_commanded_and_is_named_so():
    trials = [SimTrial("correct", fluid_ml=0.05), SimTrial("wrong_target", fluid_ml=0.0),
              SimTrial("correct", fluid_ml=0.05)]
    result = _run(_slice(_with_records(sim.synthetic_session(trials))))
    assert result.metrics["fluid_commanded_ml"] == pytest.approx(0.1) == result.metrics["fluid_trials_ml"]
    assert result.metrics["fluid_manual_ml"] == 0.0
    assert result.metrics["n_rewarded"] == 2
    assert result.metrics["total_trials"] == 3
    description = SessionStats.metrics["fluid_commanded_ml"].description
    assert "commanded" in description and "not" in description and "delivered" in description


def test_the_fluid_sum_is_the_nearest_number_to_the_true_sum():
    view = _with_records(sim.synthetic_session([SimTrial("correct", fluid_ml=0.1)] * 52), controls=[
        {"time_s": 1.0, "run_number": 1, "kind": "reward", "by_kind": "box", "detail": json.dumps({"ml": 0.1})}] * 30)
    result = _run(_slice(view))
    # Not 5.199999999999998 and 3.000000000000001, as float sums in order give.
    assert (result.metrics["fluid_trials_ml"], result.metrics["fluid_manual_ml"]) == (5.2, 3.0)
    # The total is the stored values' exact sum, rounded once, not the sum of the two rounded halves.
    assert result.metrics["fluid_commanded_ml"] == math.fsum([0.1] * 82) != 5.2 + 3.0


def _reward(ml, run=1, kind="reward"):
    return {"time_s": 1.0, "run_number": run, "kind": kind, "by_kind": "box",
            "detail": ml if isinstance(ml, str) and not ml[:1].isdigit() else json.dumps({"ml": ml})}


def test_manual_rewards_join_the_fluid_commanded():
    view = sim.synthetic_session([SimTrial("correct", fluid_ml=0.1, run=1), SimTrial("correct", fluid_ml=0.4, run=2)])
    rewards = [_reward(0.2), _reward(0.3), _reward(1), _reward(5, kind="pause"), _reward(1, run=2)]
    result = _run(_with_records(view, controls=rewards).for_task("sim_task", runs=[1]))
    assert result.metrics["fluid_trials_ml"] == pytest.approx(0.1)
    assert result.metrics["fluid_manual_ml"] == pytest.approx(1.5)  # run 2's reward and the pause's ml left out
    assert result.metrics["fluid_commanded_ml"] == pytest.approx(1.6)
    assert result.notes == ()


def test_a_manual_reward_stating_no_amount_leaves_the_totals_missing():
    view = sim.synthetic_session([SimTrial("correct", fluid_ml=0.1)])
    for unstated, n in (("{}", 1), ("0.4", 1), (True, 1), ("not json", 1), ("[0.5]", 1)):
        result = _run(_slice(_with_records(view, controls=[_reward(0.2), _reward(unstated)])))
        assert result.metrics["fluid_manual_ml"] is None and result.metrics["fluid_commanded_ml"] is None, unstated
        assert result.metrics["fluid_trials_ml"] == pytest.approx(0.1)
        assert ("1 manual reward of 2 states no amount, so the manual fluid and the fluid commanded are not given"
                in result.notes), unstated
    two = _run(_slice(_with_records(view, controls=[_reward("{}"), _reward("{}"), _reward(0.2)])))
    assert "2 manual rewards of 3 state no amount" in "\n".join(two.notes)


def test_without_a_control_record_the_commanded_total_is_missing():
    result = _run(_slice(sim.synthetic_session([SimTrial("correct", fluid_ml=0.1)])))
    assert result.metrics["fluid_commanded_ml"] is None and result.metrics["fluid_manual_ml"] is None
    assert result.metrics["fluid_trials_ml"] == pytest.approx(0.1)
    assert "this file carries no control record, so the pauses and the manual rewards are not counted" in result.notes


def test_the_total_agrees_with_wl_xcons_own(preproc_root, tmp_path):
    """The rig's own figure, as `wl_xcon/resume.py` totals it (`commanded`: each trial line's
    `fluid_ml`, then each `reward` control's `ml`), against the block's, read through
    `preproc.read_rig_session` from a session whose console gave three manual rewards."""
    copy = tmp_path / "session"
    shutil.copytree(REFERENCE_MAC, copy)
    controls = copy / "xcon" / "controls.jsonl"
    rows = [json.loads(line) for line in controls.read_text().splitlines()]
    rewards = [{"kind": "reward", "by": {"kind": "box", "name": "experimenter"}, "at": rows[0]["at"],
                "at_local": rows[0].get("at_local"), "trial_index": 1, "event_code": None, "run": 0, "ml": ml}
               for ml in (0.15, 0.2, 0.05)]
    controls.write_text("".join(json.dumps(row) + "\n" for row in [*rewards, *rows]))
    lines = [json.loads(line) for line in (copy / "xcon" / "trials.jsonl").read_text().splitlines()]
    hand = [row for row in map(json.loads, controls.read_text().splitlines()) if row["kind"] == "reward"]
    commanded = sum(float(line["fluid_ml"]) for line in lines)
    commanded += sum(float(row["ml"]) for row in hand)
    result = _run(_slice(_read(copy)))
    assert result.metrics["fluid_commanded_ml"] == pytest.approx(commanded) == pytest.approx(0.45)
    assert result.metrics["fluid_manual_ml"] == pytest.approx(0.4)
    assert result.metrics["fluid_trials_ml"] == pytest.approx(0.05)


def test_counts_on_every_fuzzed_session(preproc_root):
    rigrecords = _rigrecords()
    assert len(FUZZ) == 3
    seen = set()
    for folder in FUZZ:
        session = folder / "task" / "2027-01-14_01"
        result = _run(_slice(_read(session, "A")))
        lines = [json.loads(line) for line in (session / "xcon" / "trials.jsonl").read_text().splitlines()]
        assert result.metrics["total_trials"] == len(lines), folder.name
        assert result.metrics["fluid_commanded_ml"] == pytest.approx(sum(line["fluid_ml"] for line in lines))
        assert result.metrics["fluid_trials_ml"] == result.metrics["fluid_commanded_ml"]
        assert result.metrics["fluid_manual_ml"] == 0.0
        assert result.metrics["n_rewarded"] == sum(line["fluid_ml"] > 0 for line in lines), folder.name
        changes = (session / "xcon" / "parameter_changes.jsonl").read_text().splitlines()
        fields, _ = rigrecords.change_fields(changes)
        assert result.metrics["n_parameter_changes"] == rigrecords.acts(fields), folder.name
        # Fewer acts than rows: a revert's rows are one act, and a training switch is none.
        assert rigrecords.acts(fields) < len(changes) or folder.name == "c3fuzzmqar0dl2"
        assert result.metrics["n_pauses"] == 0 and result.metrics["n_runs"] == 1
        seen.add(result.metrics["n_parameter_changes"])
    assert seen == {12, 26, 3}  # each session's act ids less its training switch


def test_setting_kinds_are_wl_preprocs(preproc_root):
    assert SETTING_KINDS == _rigrecords().SETTING_KINDS
    assert PAUSE == "pause"


def test_run_time_and_span():
    trials = [SimTrial("correct", run=1), SimTrial("correct", run=1), SimTrial("correct", run=2)]
    view = _with_runs(sim.synthetic_session(trials), {1: (0.0, 100.0), 2: (200.0, 260.0)})
    result = _run(_slice(view))
    assert result.metrics["run_time_s"] == 160
    assert result.metrics["span_s"] == 260
    assert result.metrics["n_runs"] == 2
    assert result.metrics["trials_per_min"] == pytest.approx(3 / (160 / 60))
    assert [(row["run_number"], row["trials"], row["run_time_s"]) for row in result.tables["per_run"].rows()] == [
        (1, 2, 100.0), (2, 1, 60.0)]


def test_the_span_is_the_first_start_to_the_last_end_in_any_order():
    trials = [SimTrial("correct", run=run) for run in (1, 2, 3)]
    view = _with_runs(sim.synthetic_session(trials), {1: (50.0, 70.0), 2: (10.0, 30.0), 3: (90.0, 95.0)})
    result = _run(_slice(view))
    assert (result.metrics["run_time_s"], result.metrics["span_s"]) == (45.0, 85.0)


def test_per_run_holds_each_run_as_recorded():
    trials = [SimTrial("correct", run=1)] * 2 + [SimTrial("correct", run=2)] * 3
    view = sim.synthetic_session(trials)
    rows = [{**row, "task_hash": f"sha256:{row['run_number']}", "plan": "plan_a", "config": f"config_{row['run_number']}",
             "stop_kind": ("operator", "scheduled")[row["run_number"] - 1]} for row in view.runs.rows()]
    view = dataclasses.replace(view, runs=Table.from_rows(rows, columns=view.runs.columns))
    per_run = _run(_slice(view)).tables["per_run"]
    assert list(per_run.columns) == ["run_number", "task_hash", "plan", "config", "stop_kind", "trials",
                                     "run_time_s"]
    spans = {row["run_number"]: row["stop_s"] - row["start_s"] for row in view.runs.rows()}
    assert per_run.rows() == [
        {"run_number": 1, "task_hash": "sha256:1", "plan": "plan_a", "config": "config_1", "stop_kind": "operator",
         "trials": 2, "run_time_s": spans[1]},
        {"run_number": 2, "task_hash": "sha256:2", "plan": "plan_a", "config": "config_2",
         "stop_kind": "scheduled", "trials": 3, "run_time_s": spans[2]}]


def test_a_run_marked_bad_is_left_out_of_every_count():
    trials = ([SimTrial("correct", run=1, fluid_ml=0.1)] * 2 + [SimTrial("correct", run=2, fluid_ml=0.2)] * 3)
    view = _with_runs(sim.synthetic_session(trials, marked_bad_runs=[2]), {1: (0.0, 60.0), 2: (100.0, 400.0)})
    view = _with_records(view, changes=[{"time_s": 1.0, "run_number": 2, "kind": "set", "change": 1, "name": "x"}],
                         controls=[{"time_s": 101.0, "run_number": 2, "kind": "pause", "by_kind": "box"}])
    result = _run(_slice(view))
    assert result.metrics == {"total_trials": 2, "n_runs": 1, "run_time_s": 60.0, "span_s": 60.0,
                              "n_rewarded": 2, "fluid_commanded_ml": pytest.approx(0.2),
                              "fluid_trials_ml": pytest.approx(0.2), "fluid_manual_ml": 0.0, "trials_per_min": 2.0,
                              "n_parameter_changes": 0, "n_pauses": 0}
    assert [row["run_number"] for row in result.tables["per_run"].rows()] == [1]


def test_trials_and_rewards_over_time_fall_in_their_bins():
    # Each synthetic trial lasts 2 s with 0.5 s between, so trial k starts at 2.5 (k - 1) s: 0, 2.5, 5, 7.5, 10.
    fluids = [0.1, 0.0, 0.1, 0.0, 0.1]
    view = sim.synthetic_session([SimTrial("correct", fluid_ml=fluid) for fluid in fluids])
    assert list(view.trials["start_s"]) == [0.0, 2.5, 5.0, 7.5, 10.0]
    result = _run(_slice(view), bin_s=5.0)
    over_time = result.tables["over_time"]
    assert list(over_time.columns) == ["bin_start_s", "trials", "rewards"]
    assert over_time.rows() == [{"bin_start_s": 0.0, "trials": 2, "rewards": 1},
                                {"bin_start_s": 5.0, "trials": 2, "rewards": 1},
                                {"bin_start_s": 10.0, "trials": 1, "rewards": 1}]
    assert over_time["trials"].dtype == np.int64 and over_time["rewards"].dtype == np.int64


def test_bins_count_from_the_first_run_s_start_and_cover_the_gap_between_runs():
    trials = [SimTrial("correct", run=1, fluid_ml=0.1), SimTrial("correct", run=2)]
    view = sim.synthetic_session(trials)
    second = view.trials["start_s"][1]
    view = _with_runs(view, {1: (-4.0, 3.0), 2: (second - 1.0, second + 30.0)})
    over_time = _run(_slice(view), bin_s=4.0).tables["over_time"]
    starts = list(over_time["bin_start_s"])
    assert starts == [4.0 * k for k in range(math.ceil((second + 34.0) / 4.0))]
    trial_bins = [int((start + 4.0) // 4.0) for start in view.trials["start_s"]]
    assert [k for k, n in enumerate(over_time["trials"]) if n] == trial_bins
    assert list(over_time["rewards"]).count(1) == 1 and over_time["rewards"][trial_bins[0]] == 1


def test_a_gap_between_runs_is_in_the_span_and_its_bins_are_empty():
    view = _moved(sim.synthetic_session([SimTrial("correct", run=1)] * 4 + [SimTrial("correct", run=2)] * 4),
                  run=2, by_s=600.0)
    result = _run(_slice(view), bin_s=60.0)
    runs = view.runs.rows()
    assert result.metrics["span_s"] == pytest.approx(runs[1]["stop_s"] - runs[0]["start_s"])
    assert result.metrics["run_time_s"] == pytest.approx(sum(run["stop_s"] - run["start_s"] for run in runs))
    counts = list(result.tables["over_time"]["trials"])
    assert counts[0] == 4 and sum(counts) == 8 and counts[1:10] == [0] * 9
    assert len(counts) == math.ceil(result.metrics["span_s"] / 60.0)


def test_a_trial_on_the_last_bin_s_far_edge_is_counted_in_it():
    view = _with_runs(sim.synthetic_session([SimTrial("correct"), SimTrial("correct")]), {1: (0.0, 2.5)})
    over_time = _run(_slice(view), bin_s=1.25).tables["over_time"]
    assert list(over_time["trials"]) == [1, 1]


def test_pauses_and_changes_count_in_the_task_s_runs():
    trials = [SimTrial("correct", run=1), SimTrial("correct", run=2)]
    view = sim.synthetic_session(trials, marked_bad_runs=[2])
    changes = [
        {"time_s": 1.0, "run_number": 1, "kind": "set", "change": 1, "name": "fix_hold"},
        *[{"time_s": 2.0, "run_number": 1, "kind": "revert", "change": 2, "name": name} for name in "abc"],
        {"time_s": 3.0, "run_number": 1, "kind": "training", "change": 3, "name": "clear"},
        {"time_s": 4.0, "run_number": 1, "kind": "set", "change": None, "name": "fix_hold"},
        *[{"time_s": 5.0, "run_number": 1, "kind": "set", "change": -1, "name": "fix_hold"}] * 2,
        {"time_s": 6.0, "run_number": 1, "kind": "form", "change": 4, "name": "luminance"},
        {"time_s": 6.5, "run_number": 1, "kind": "hand_back", "change": 5, "name": "fix_hold"},
        {"time_s": 6.6, "run_number": 1, "kind": "range", "change": 6, "name": "fix_hold"},
        {"time_s": 7.0, "run_number": 1, "kind": "withdrawn", "change": 7, "name": "fix_hold"},
        {"time_s": 7.5, "run_number": 1, "kind": "suggested", "change": 8, "name": "block"},
        {"time_s": 8.0, "run_number": 2, "kind": "set", "change": 9, "name": "fix_hold"},
        {"time_s": 9.0, "run_number": -1, "kind": "set", "change": 10, "name": "fix_hold"},
    ]
    controls = [
        {"time_s": 1.5, "run_number": 1, "kind": "pause", "by_kind": "box"},
        {"time_s": 1.6, "run_number": 1, "kind": "resume", "by_kind": "box"},
        {"time_s": 2.5, "run_number": 1, "kind": "pause", "by_kind": "member"},
        {"time_s": 2.6, "run_number": 1, "kind": "pause", "by_kind": None},
        *[{"time_s": 3.5, "run_number": 1, "kind": "pause", "by_kind": "system"}] * 2,
        {"time_s": 8.5, "run_number": 2, "kind": "pause", "by_kind": "box"},
        {"time_s": 9.5, "run_number": -1, "kind": "pause", "by_kind": "box"},
    ]
    result = _run(_slice(_with_records(view, changes, controls)))
    # set 1, revert 2 (three rows, one act), set with no id three times (None or the NWB's -1), form 4,
    # hand_back 5, range 6.
    assert result.metrics["n_parameter_changes"] == 8
    assert result.metrics["n_pauses"] == 3
    notes = "\n".join(result.notes)
    assert "1 parameter change names no run" in notes
    assert "1 control names no run" in notes
    assert "2 pauses the rig itself sent are not counted" in notes
    one = _run(_slice(_with_records(view, controls=[{"time_s": 1.0, "run_number": 1, "kind": "pause",
                                                     "by_kind": "system"}])))
    assert (one.metrics["n_pauses"], one.metrics["n_parameter_changes"]) == (0, 0)
    assert "1 pause the rig itself sent is not counted" in one.notes


def test_acts_counts_one_an_id_and_each_row_without_one():
    assert acts(["set", "set", "revert", "revert", "training", "set"], [1, 1, 2, 2, 3, None]) == 3
    assert acts(["set", "set"], [None, None]) == 2
    assert acts(["set", "set", "set", "set"], [-1, -1, float("nan"), 4]) == 4
    assert acts([], []) == 0
    assert acts(["clear", "drum", "shaping", "declined"], [1, 2, 3, 4]) == 0


def test_without_a_record_its_counts_are_missing_and_said():
    result = _run(_slice(sim.synthetic_session([SimTrial("correct")])))
    assert result.metrics["n_parameter_changes"] is None and result.metrics["n_pauses"] is None
    assert "no parameter-change record" in "\n".join(result.notes)
    assert "no control record" in "\n".join(result.notes)


def test_an_untimed_run_leaves_the_times_missing_and_says_which():
    trials = [SimTrial("correct", run=1), SimTrial("correct", run=2)]
    view = _with_runs(sim.synthetic_session(trials), {1: (0.0, 10.0), 2: (20.0, None)})
    result = _run(_slice(view))
    assert result.metrics["run_time_s"] is None and result.metrics["span_s"] is None
    assert result.metrics["trials_per_min"] is None
    assert result.metrics["total_trials"] == 2
    assert "1 run (run 2) has no start or stop, so the run time, the span and the rate are not given" in result.notes
    two = _run(_slice(_with_runs(sim.synthetic_session(trials), {1: (None, 10.0), 2: (20.0, None)})))
    assert "2 runs (run 1, run 2) have no start or stop" in "\n".join(two.notes)
    assert [row["run_time_s"] for row in result.tables["per_run"].rows()] == [10.0, None]
    assert sum(result.tables["over_time"]["trials"]) == 2


def test_no_run_time_gives_no_rate():
    view = _with_runs(sim.synthetic_session([SimTrial("correct")]), {1: (5.0, 5.0)})
    result = _run(_slice(view))
    assert result.metrics["run_time_s"] == 0.0 and result.metrics["trials_per_min"] is None


def test_with_no_timed_trial_over_time_is_empty_even_when_the_runs_are_timed():
    view = sim.synthetic_session([SimTrial("correct")] * 2)
    view = dataclasses.replace(view, trials=Table({**{name: view.trials[name] for name in view.trials.columns},
                                                   "start_s": [None, None]}))
    result = _run(_slice(view))
    assert result.metrics["run_time_s"] is not None
    assert len(result.tables["over_time"]) == 0
    assert "no timed trials" in shown_text(result.figures[0].figure)


def test_a_trial_without_fluid_or_a_time_is_said():
    view = sim.synthetic_session([SimTrial("correct", fluid_ml=0.1)] * 3)
    trials = dataclasses.replace(view, trials=Table({**{name: view.trials[name] for name in view.trials.columns},
                                                     "fluid_ml": [0.1, None, 0.1],
                                                     "start_s": [0.0, 2.5, None]}))
    result = _run(_slice(trials))
    assert result.metrics["fluid_trials_ml"] == pytest.approx(0.2)
    assert result.metrics["n_rewarded"] == 2 and result.metrics["total_trials"] == 3
    notes = "\n".join(result.notes)
    assert "1 trial has no fluid recorded" in notes
    assert "1 trial has no start time" in notes
    assert sum(result.tables["over_time"]["trials"]) == 2


def test_the_reference_sessions_read(preproc_root):
    popout = _run(_slice(_read(POPOUT)))
    assert popout.metrics["total_trials"] == 3
    assert popout.metrics["fluid_commanded_ml"] == pytest.approx(0.1)
    # The pop-out made no change, so wl-xcon wrote no change log: none counted, not unknown.
    assert (popout.metrics["n_parameter_changes"], popout.metrics["n_pauses"]) == (0, 0)
    mac = _run(_slice(_read(REFERENCE_MAC)))
    assert (mac.metrics["total_trials"], mac.metrics["n_rewarded"]) == (5, 1)
    assert mac.metrics["fluid_commanded_ml"] == pytest.approx(0.05)
    view = _read(REFERENCE_MAC)
    (run,) = view.runs.rows()
    assert mac.metrics["run_time_s"] == pytest.approx(run["stop_s"] - run["start_s"]) == mac.metrics["span_s"]
    assert mac.notes == ()


def test_reports_through_the_runner(tmp_path):
    """The path, not the piece: a session run through `runner.run` with the real registry."""
    folder = tmp_path / "xtasks" / "tasks" / "sim_task"
    folder.mkdir(parents=True)
    (folder / "analysis.toml").write_text(
        'format = 1\ntask = "sim_task"\ntitle = "A test"\ndesigned_by = ["a builder"]\n\n[[blocks]]\n'
        'name = "session_stats"\n[blocks.settings]\nbin_s = 60.0\n', encoding="utf-8")
    view = sim.synthetic_session([SimTrial("correct", fluid_ml=0.05), SimTrial("wrong_target")])
    written = runner.run(view, xtasks_root=tmp_path / "xtasks", reports_root=tmp_path / "reports", library=None,
                         provenance=runner.Provenance("a" * 40, "b" * 40))
    numbers = json.loads((written / "sim_task" / "session_stats" / "numbers.json").read_text())
    assert numbers["metrics"]["total_trials"] == 2
    assert numbers["metrics"]["fluid_trials_ml"] == 0.05
    assert numbers["metrics"]["fluid_commanded_ml"] is None  # a synthetic session carries no control record
    assert numbers["units"]["fluid_commanded_ml"] == numbers["units"]["fluid_manual_ml"] == "mL"
    assert numbers["block_version"] == 2
    assert numbers["settings"] == {"bin_s": 60.0}
    assert sorted(numbers["tables"]) == ["over_time", "per_run"]
    assert sorted(path.name for path in (written / "sim_task" / "session_stats").iterdir()) == [
        "numbers.json", "over_time.png"]


def test_every_number_written_is_plain_json():
    view = _with_runs(sim.synthetic_session([SimTrial("correct", fluid_ml=0.05, run=run) for run in (1, 2)]),
                      {1: (0.0, 10.0), 2: (20.0, None)})
    _, numbers, _ = runner.run_block(SessionStats, _slice(view), {}, Past.empty())
    text = dump(numbers).decode()
    assert "NaN" not in text and "Infinity" not in text
    tables = json.loads(text)["tables"]
    assert {type(row["trials"]) for row in tables["per_run"]} == {int}
    assert {type(row["run_number"]) for row in tables["per_run"]} == {int}
    assert [row["plan"] for row in tables["per_run"]] == [None, None]
    assert {type(row["trials"]) for row in tables["over_time"]} == {int}
    assert {type(row["rewards"]) for row in tables["over_time"]} == {int}


def test_importing_the_block_loads_no_matplotlib():
    code = "import sys; import wl_xeval.session_stats; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


# --- figures


def shown_text(fig) -> list[str]:
    return [text.get_text() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def _long(n_trials: int, every_s: float) -> list[SimTrial]:
    """`n_trials` trials, about one each `every_s` seconds once laid end to end (a 2 s trial and its
    gap of 0.5 s, then a run gap at each of four runs)."""
    return [SimTrial("correct" if k % 3 else "wrong_target", fluid_ml=0.05 if k % 3 else 0.0,
                     run=1 + k * 4 // n_trials, go_s=max(0.5, every_s - 2.0)) for k in range(n_trials)]


def _fixture_slices():
    yield "mac", _slice(_read(REFERENCE_MAC)), {}
    yield "wh", _slice(_read(REFERENCE_WH)), {}
    yield "popout", _slice(_read(POPOUT)), {}
    for folder in FUZZ:
        yield folder.name, _slice(_read(folder / "task" / "2027-01-14_01", "A")), {}
    yield "one-trial", _slice(sim.synthetic_session([SimTrial("correct", fluid_ml=0.05)])), {}
    yield "none-rewarded", _slice(sim.synthetic_session([SimTrial("wrong_target")] * 12)), {"bin_s": 10.0}
    two_runs = _moved(sim.synthetic_session([SimTrial("correct", run=1, fluid_ml=0.1)] * 30
                                            + [SimTrial("correct", run=2)] * 30), run=2, by_s=1400.0)
    yield "two-runs-gap", _slice(two_runs), {"bin_s": 60.0}
    yield "long", _slice(sim.synthetic_session(_long(3000, 9.0))), {}
    yield "long-fine", _slice(sim.synthetic_session(_long(3000, 9.0))), {"bin_s": 30.0}
    yield "crowded", _slice(sim.synthetic_session(_long(2000, 2.5))), {"bin_s": 3600.0}
    untimed = sim.synthetic_session([SimTrial("correct")] * 2)
    untimed = dataclasses.replace(untimed, trials=Table({**{name: untimed.trials[name] for name in
                                                            untimed.trials.columns}, "start_s": [None, None]}))
    yield "untimed", _slice(_with_runs(untimed, {1: (None, None)})), {}


def test_every_figure_is_polished(preproc_root):
    seen = 0
    for name, task, settings in _fixture_slices():
        result = _run(task, **settings)
        assert [figure.name for figure in result.figures] == ["over_time"], name
        for figure in result.figures:
            assert figure.title and figure.alt, name
            assert polish_problems(figure.figure) == [], name
            assert [text for text in shown_text(figure.figure) if "_" in text] == [], name
            assert "_" not in figure.title and "_" not in figure.alt, name
            seen += 1
    assert seen == 3 + len(FUZZ) + 7


def _steps(ax):
    return [patch for patch in ax.patches if isinstance(patch, StepPatch)]


def test_over_time_is_trials_in_navy_with_the_rewarded_in_magenta():
    fluids = [0.1, 0.0, 0.1, 0.0, 0.1]
    result = _run(_slice(sim.synthetic_session([SimTrial("correct", fluid_ml=fluid) for fluid in fluids])),
                  bin_s=5.0)
    (figure,) = result.figures
    (ax,) = figure.figure.get_axes()
    trials, rewards = _steps(ax)
    assert mcolors.same_color(trials.get_facecolor(), NAVY) and mcolors.same_color(rewards.get_facecolor(), MAGENTA)
    assert trials.get_fill() and rewards.get_fill()
    assert list(trials.get_data().values) == [2, 2, 1] and list(rewards.get_data().values) == [1, 1, 1]
    width = 5.0 / 60
    assert list(trials.get_data().edges) == pytest.approx([0.0, width, 2 * width, 3 * width])
    assert list(rewards.get_data().edges) == pytest.approx(list(trials.get_data().edges))
    assert rewards.get_zorder() >= trials.get_zorder()
    assert ax.get_xlim() == pytest.approx((0.0, 3 * width))
    assert ax.get_ylim() == pytest.approx((0.0, 2 * 1.05))
    assert type(ax.yaxis.get_major_locator()) is MaxNLocator
    assert ax.get_ylabel() == "Trials per 5 s"
    assert ax.get_xlabel() == "Minutes from the first run's start"
    assert ax.get_title() == "Trials and rewards over time"
    assert figure.figure.legends == []
    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["Trials", "Rewarded"]
    # The title first, then the legend under it, then the plot.
    renderer = figure.figure.canvas.get_renderer()
    figure.figure.draw(renderer)
    title, box, plot = (ax.title.get_window_extent(renderer), legend.get_window_extent(renderer),
                        ax.get_window_extent(renderer))
    assert title.y0 >= box.y1 and box.y0 >= plot.y1
    assert "5 trials" in figure.alt and "3 rewarded" in figure.alt and "3 bins" in figure.alt
    assert tuple(figure.figure.get_size_inches()) == (6.0, 2.6)


def test_counts_tick_in_whole_numbers_and_the_bin_reads_in_minutes():
    one = _run(_slice(sim.synthetic_session([SimTrial("correct")])))
    (ax,) = one.figures[0].figure.get_axes()
    low, high = ax.get_ylim()
    assert [tick for tick in ax.get_yticks() if low <= tick <= high] == [0.0, 1.0]
    assert ax.get_ylabel() == "Trials per 5 min"
    hour = _run(_slice(sim.synthetic_session([SimTrial("correct")])), bin_s=3600.0)
    assert hour.figures[0].figure.get_axes()[0].get_ylabel() == "Trials per 60 min"
    odd = _run(_slice(sim.synthetic_session([SimTrial("correct")])), bin_s=90.0)
    assert odd.figures[0].figure.get_axes()[0].get_ylabel() == "Trials per 90 s"


def test_with_no_timed_trial_the_figure_says_so():
    view = sim.synthetic_session([SimTrial("correct")])
    view = dataclasses.replace(view, trials=Table({**{name: view.trials[name] for name in view.trials.columns},
                                                   "start_s": [None]}))
    result = _run(_slice(_with_runs(view, {1: (None, None)})))
    assert len(result.tables["over_time"]) == 0
    assert list(result.tables["over_time"].columns) == ["bin_start_s", "trials", "rewards"]
    (figure,) = result.figures
    assert "no timed trials" in shown_text(figure.figure)
    assert "No trial" in figure.alt
