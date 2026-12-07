"""The `staircase` block: how far a session went through a task's training stages, the path each
stage's staircase took over its stepped trials, where it settled, and the full task.

The sessions are synthetic (`sim.SimTrial`, each trial's staircase value a setting it carries) and
wl-xcon's fixture sessions, whose reference pop-out ran Alone alone, with no staircase. Each figure
the block draws is held to `figures.polish_problems` and shows no underscore.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from pydantic import ValidationError

from wl_xeval import blocks, preproc, runner, sim
from wl_xeval.figures import MAGENTA, NAVY, polish_problems
from wl_xeval.past import Past, PastSession
from wl_xeval.report import BlockNumbers, DeclarationRef, ReportManifest, TaskReport, WlXeval, dump
from wl_xeval.sim import SimTrial
from wl_xeval.behavior_summary import ANSWERED, CORRECT
from wl_xeval.staircase import Hardest, Staircase, at_hardest, reversal_points, reversals, settled
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())

#: The pop-out's stages, and a staircase in each of its last two: Fade-in's, as its declaration has
#: it, and one on Crowd's set size, as its first proposal had it (the plan's Task 13; the PI took it
#: away on 2026-12-06), kept here as a stepped stage of whole numbers.
STAGES = ("Alone", "Fade-in", "Crowd")
VARIABLES = {"Fade-in": "distractor_fraction", "Crowd": "set_size"}
#: A path with six reversals, each level a peak or a valley at least once: 6 and 5, 7 and 6, 8 and 7.
TURNING = [4, 5, 6, 5, 6, 7, 6, 7, 8, 7, 8]
#: Each staircased stage's hardest step: Fade-in's distractors at full, as the pop-out declares it,
#: and Crowd's 12 discs, as its first proposal's staircase ended.
HARDEST = {"Fade-in": {"value": 1.0, "harder": "higher"}, "Crowd": {"value": 12, "harder": "higher"}}
WHEN = dt.datetime(2027, 1, 14, 12, tzinfo=dt.timezone.utc)


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


def _run(task, past=None, **settings):
    settings = {"stages": STAGES, "variables": VARIABLES, **settings}
    settings.setdefault("hardest", {stage: step for stage, step in HARDEST.items() if stage in settings["variables"]})
    return Staircase().run(task, Staircase.Settings(**settings), past or Past.empty())


def _three_down_one_up(outcomes, start=4, floor=4, ceiling=12):
    """The values a 3-down/1-up staircase on the set size takes over `outcomes`: each trial runs at
    the value before it, three right in a row one item harder, one wrong one item easier."""
    values, value, run = [], start, 0
    for outcome in outcomes:
        values.append(value)
        if outcome == "correct":
            run += 1
            if run == 3:
                value, run = min(ceiling, value + 1), 0
        else:
            value, run = max(floor, value - 1), 0
    return values


def _crowd(values, outcomes, stepped=1, block_type="Crowd", setting="set_size"):
    return [SimTrial(outcome, block_type=block_type, stepped=stepped, settings={setting: value})
            for value, outcome in zip(values, outcomes, strict=True)]


def _turns(values):
    """The test's own reversal values: the value before each move the other way from the last."""
    turns, last = [], 0
    for before, after in zip(values, values[1:]):
        step = (after > before) - (after < before)
        if step == 0:
            continue
        if last and step != last:
            turns.append(before)
        last = step
    return turns


def _directions_changed(values):
    """The test's own count: each time the value moves the other way from its last move."""
    count, last = 0, 0
    for before, after in zip(values, values[1:]):
        step = (after > before) - (after < before)
        if step == 0:
            continue
        if last and step != last:
            count += 1
        last = step
    return count


OUTCOMES = (["correct"] * 6 + ["wrong_target"] + ["correct"] * 3 + ["no_response", "wrong_target"]
            + ["correct"] * 9 + ["wrong_target", "correct", "correct", "correct", "wrong_target"])


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["staircase"] is Staircase
    assert blocks.block_problems(Staircase) == []
    assert (Staircase.name, Staircase.version, Staircase.needs) == ("staircase", 3, frozenset({"trials"}))
    settings = Staircase.Settings(stages=("Alone",))
    assert settings.model_dump() == {"stages": ("Alone",), "variables": {}, "skip_reversals": 2, "min_reversals": 6,
                                     "correct": ("correct", "correct_reject"), "answered": ANSWERED, "hardest": {},
                                     "units": {}, "bar_n": 50, "full_value": "full"}
    assert settings.correct == CORRECT
    # Each default carries its reason, and Levitt's page for it.
    fields = Staircase.Settings.model_fields
    assert "engineering default" in fields["skip_reversals"].description
    assert "p. 470" in fields["skip_reversals"].description
    assert "at least six or eight reversals" in fields["min_reversals"].description
    assert "p. 469, Sec. II.A" in fields["min_reversals"].description
    assert {key: (metric.unit, metric.flaggable, metric.count) for key, metric in Staircase.metrics.items()} == {
        "stage_reached": ("stage", False, None),
        "stage_hardest_value": ("setting's unit", True, "n_stepped_last"),
        "settled_value": ("setting's unit", True, "n_stepped_last"),
        "n_stepped_last": ("trials", False, None),
        "reversals": ("reversals", True, "n_stepped_last"),
        "percent_correct_stepped": ("fraction", True, "n_stepped"),
        "n_stepped": ("trials", False, None),
        "full_task": ("0 or 1", False, None),
        "stage_change_from_last": ("stages", False, None),
        "percent_correct_stage_bar": ("fraction", True, "n_stage_bar"),
        "n_stage_bar": ("answers", False, None)}
    for refused in ({}, {"stages": ()}, {"stages": ("Alone",), "skip_reversals": -1},
                    {"stages": ("Alone",), "min_reversals": 0}, {"stages": ("Alone",), "settle_n": 20},
                    {"stages": ("Alone",), "extra": 1}, {"stages": ("Alone",), "bar_n": 0},
                    {"stages": ("Alone",), "hardest": {"Fade-in": {"value": 1.0}}},
                    {"stages": ("Alone",), "hardest": {"Fade-in": {"value": 1.0, "harder": "up"}}}):
        with pytest.raises(ValidationError):
            Staircase.Settings(**refused)


def test_path_follows_the_stepped_trials():
    values = _three_down_one_up(OUTCOMES)
    assert values[:8] == [4, 4, 4, 5, 5, 5, 6, 5]
    result = _run(_slice(sim.synthetic_session(_crowd(values, OUTCOMES))))
    path = result.tables["path"].rows()
    assert [row["value"] for row in path] == values
    assert [row["trial_id"] for row in path] == list(range(1, len(values) + 1))
    assert {(row["block_type"], row["stepped"]) for row in path} == {("Crowd", 1)}
    assert [row["correct"] for row in path] == [outcome == "correct" for outcome in OUTCOMES]
    assert list(result.tables["path"].columns) == ["trial_id", "block_type", "value", "stepped", "correct"]
    assert result.metrics["reversals"] == _directions_changed(values) == 6
    assert result.metrics["stage_hardest_value"] == values[-1] == 7
    assert (result.metrics["n_stepped"], result.metrics["n_stepped_last"]) == (len(values), len(values))
    assert result.metrics["percent_correct_stepped"] == pytest.approx(OUTCOMES.count("correct") / len(OUTCOMES))


def test_reversals_are_changes_of_direction_with_steps_of_no_change_passed_over():
    assert reversals([4, 4, 4, 5, 5, 5, 6, 5]) == 1
    assert reversals([4, 5, 4, 5, 4]) == 3
    assert reversals([4, 5, 5, 5, 6, 7]) == 0
    assert reversals([7, 6, 6, 7, 7, 6]) == 2
    assert reversals([]) == reversals([4]) == reversals([4, 4, 4]) == 0


def test_reversal_points_are_the_peaks_and_valleys_at_the_last_trial_of_each():
    assert reversal_points(TURNING) == [(2, 6), (3, 5), (5, 7), (6, 6), (8, 8), (9, 7)]
    assert [value for _, value in reversal_points(TURNING)] == _turns(TURNING)
    # A level held for several trials turns at its last trial.
    assert reversal_points([4, 5, 5, 5, 4]) == [(3, 5)]
    assert reversal_points([7, 6, 6, 7, 7, 6]) == [(2, 6), (4, 7)]
    assert reversal_points([]) == reversal_points([4]) == reversal_points([4, 5, 6]) == []


def test_settled_is_levitts_mean_of_reversal_midpoints():
    """[@levitt1971transformed]: the peaks and valleys averaged in pairs, the first left out (the
    defaults: two left out, six needed); never the median of the last trials (6 here)."""
    assert settled(TURNING, 2, 6) == (7.0, None)  # (7 + 6) / 2 and (8 + 7) / 2
    assert settled(TURNING, 0, 6) == (6.5, None)  # (6 + 5), (7 + 6), (8 + 7), halved, averaged
    assert settled(TURNING, 1, 1) == (6.5, None)  # 5 7 6 8, the unpaired last 7 left out
    assert settled(TURNING, 4, 1) == (7.5, None)  # 8 and 7
    task = _slice(sim.synthetic_session(_crowd(TURNING, ["correct"] * len(TURNING))))
    result = _run(task)
    assert (result.metrics["settled_value"], result.metrics["reversals"]) == (7.0, 6)
    assert result.notes == ()
    assert _run(task, skip_reversals=0).metrics["settled_value"] == 6.5
    assert result.metrics["settled_value"] != float(np.median(TURNING))


def test_with_too_few_reversals_the_value_is_not_given_and_a_note_says_so():
    five = TURNING[:-1]  # five reversals: 6, 5, 7, 6, 8
    value, why = settled(five, 2, 6)
    assert math.isnan(value) and why == "not enough reversals: 5, and the estimate needs at least 6"
    assert settled(five, 2, 5) == (6.5, None)  # 7 and 6; the unpaired 8 left out
    # Enough reversals, but none left paired after the skipped ones.
    value, why = settled(five, 4, 5)
    assert math.isnan(value) and why == "not enough reversals: 5, and the estimate needs at least 6"
    value, why = settled([4, 5, 6, 7], 0, 1)
    assert math.isnan(value) and why == "not enough reversals: 0, and the estimate needs at least 2"
    task = _slice(sim.synthetic_session(_crowd(five, ["correct"] * len(five))))
    result = _run(task)
    assert math.isnan(result.metrics["settled_value"])
    assert result.metrics["reversals"] == 5 and result.metrics["n_stepped_last"] == len(five)
    assert result.notes == ("settled_value: stage 'Crowd': not enough reversals: 5, and the estimate needs at "
                            "least 6",)
    (crowd,) = [row for row in result.tables["per_stage"].rows() if row["block_type"] == "Crowd"]
    assert crowd["settled_value"] is None  # a table row reads NaN as missing
    assert _run(task, min_reversals=5).metrics["settled_value"] == 6.5


def test_unstepped_trials_are_left_out_of_the_path_and_the_rate():
    trials = (_crowd([4, 4, 4, 5], ["correct", "correct", "correct", "wrong_target"])
              + _crowd([9, 9], ["correct", "wrong_target"], stepped=0)  # special trials: moved nothing
              + _crowd([5, 6], ["correct", "correct"])
              + _crowd([7], ["abort"], stepped=-1))  # a line that does not say
    result = _run(_slice(sim.synthetic_session(trials)))
    path = result.tables["path"].rows()
    assert [row["trial_id"] for row in path] == [1, 2, 3, 4, 7, 8]
    assert [row["value"] for row in path] == [4, 4, 4, 5, 5, 6]
    assert result.metrics["n_stepped"] == 6
    assert result.metrics["percent_correct_stepped"] == pytest.approx(5 / 6)
    assert result.metrics["n_stepped_last"] == 6
    assert result.metrics["reversals"] == 0  # 4, 4, 4, 5, 5, 6, not the 9s or the 7
    assert math.isnan(result.metrics["settled_value"])
    assert result.metrics["stage_hardest_value"] == 6.0
    # No stepped trial at all: nothing to rate.
    none = _run(_slice(sim.synthetic_session(_crowd([4, 5], ["correct", "abort"], stepped=0))))
    assert (none.metrics["n_stepped"], none.metrics["percent_correct_stepped"]) == (0, None)
    assert none.tables["path"].rows() == []


def _past(*stages, version=Staircase.version, block="staircase"):
    """Earlier sessions, a day apart before `WHEN`, each reaching `stages[k]`."""
    sessions = []
    for day, stage in enumerate(stages):
        when = WHEN - dt.timedelta(days=len(stages) - day)
        manifest = ReportManifest(identifier=f"past{day}", subject="sim", session_id="s", session_datetime=when,
                                  demo=False, source="sim", wl_xeval=WlXeval(version="0.0.1"), created_at=when)
        report = TaskReport(task="sim_task", task_hashes=[], runs=[1], blocks=[],
                            declaration=DeclarationRef(path="tasks/sim_task/analysis.toml", version="v"))
        numbers = BlockNumbers(block=block, block_version=version, metrics={"stage_reached": stage},
                               units={"stage_reached": "stage"})
        sessions.append(PastSession(f"past{day}", when, manifest, report, {block: numbers}))
    return Past(tuple(sessions))


def _stages(*block_types):
    return [SimTrial("correct", block_type=block_type) for block_type in block_types]


def test_stage_reached_and_change_from_last():
    task = _slice(sim.synthetic_session(_stages("Alone", "Alone", "Fade-in", "Crowd")))
    assert _run(task).metrics["stage_reached"] == 2
    assert _run(task).metrics["stage_change_from_last"] is None
    assert _run(task, _past(1)).metrics["stage_change_from_last"] == 1
    # The last past session counts, not the furthest; another block's or version's numbers do not.
    assert _run(task, _past(2, 2, 0)).metrics["stage_change_from_last"] == 2
    assert _run(task, _past(0, version=1)).metrics["stage_change_from_last"] is None
    assert _run(task, _past(0, block="other")).metrics["stage_change_from_last"] is None
    # A session that fell back to Fade-in still reached Crowd.
    fell = _slice(sim.synthetic_session(_stages("Alone", "Crowd", "Fade-in")))
    assert _run(fell, _past(2)).metrics["stage_reached"] == 2
    assert _run(fell, _past(2)).metrics["stage_change_from_last"] == 0
    back = _slice(sim.synthetic_session(_stages("Alone")))
    assert _run(back, _past(2)).metrics["stage_change_from_last"] == -2


def test_a_session_in_no_stage_reaches_none_and_says_why():
    result = _run(_slice(sim.synthetic_session(_stages("Warm-up", "Warm-up", "Other"))), _past(1))
    assert (result.metrics["stage_reached"], result.metrics["stage_change_from_last"]) == (None, None)
    assert result.notes == ("block type 'Other' is not one of the stages, so it counts toward none",
                            "block type 'Warm-up' is not one of the stages, so it counts toward none")


def test_an_undated_session_changes_from_no_earlier_one():
    """The final review's Minor 3: an undated session is before nothing, so it compares its stage
    with no other session's, rather than with the newest."""
    view = sim.synthetic_session(_stages("Alone", "Fade-in"))
    view = dataclasses.replace(view, identity=dataclasses.replace(view.identity, session_datetime=None))
    (task,) = view.tasks()
    result = _run(view.for_task(task), _past(0, 2))
    assert (result.metrics["stage_reached"], result.metrics["stage_change_from_last"]) == (1, None)
    assert result.figures[1].alt.startswith("The stage reached in each of 0 earlier sessions")


def test_a_staircased_settings_unit_is_shown_beside_it():
    """The final review's Minor 6: the path's axis names the setting's unit where it is declared."""
    trials = _fade([0.4, 0.6], ["correct", "correct"], stepped=1)
    result = _run(_slice(sim.synthetic_session(trials)), units={"distractor_fraction": "fraction"})
    (ax,) = result.figures[0].figure.get_axes()
    assert ax.get_ylabel() == "Distractor fraction (fraction)"
    assert _run(_slice(sim.synthetic_session(trials))).figures[0].figure.get_axes()[0].get_ylabel() == (
        "Distractor fraction")
    assert polish_problems(result.figures[0].figure) == []


def test_the_change_is_measured_from_sessions_before_this_one():
    later = _past(0, 0)
    moved = Past(tuple(PastSession(item.identifier, item.session_datetime + dt.timedelta(days=5), item.manifest,
                                   item.report, item.numbers) for item in later.past))
    task = _slice(sim.synthetic_session(_stages("Crowd")))
    assert _run(task, moved).metrics["stage_change_from_last"] is None


def test_full_task_is_marked():
    def full(shapings, **settings):
        trials = [SimTrial("correct", block_type="Crowd", shaping=shaping) for shaping in shapings]
        return _run(_slice(sim.synthetic_session(trials)), **settings).metrics["full_task"]

    assert full(["on", "on", "full", "on"]) == 1
    assert full(["on", "frozen", None]) == 0
    assert full([None]) == 0
    assert full(["full"], full_value="whole") == 0
    assert full(["on", "whole"], full_value="whole") == 1


def test_per_stage_follows_the_stages():
    trials = (_stages("Alone", "Alone")
              + _crowd([0.1, 0.2, 0.1, 0.2, 0.2], ["correct"] * 3 + ["wrong_target", "correct"], block_type="Fade-in",
                       setting="distractor_fraction")
              + _crowd([4, 5, 4, 5, 4], ["correct"] * 3 + ["correct", "correct"]))
    result = _run(_slice(sim.synthetic_session(trials)), skip_reversals=0, min_reversals=1)
    assert result.tables["per_stage"].rows() == [
        {"block_type": "Alone", "n": 2, "n_stepped": 0, "first_value": None, "last_value": None,
         "settled_value": None, "reversals": None},
        {"block_type": "Fade-in", "n": 5, "n_stepped": 5, "first_value": 0.1, "last_value": 0.2,
         "settled_value": pytest.approx(0.15), "reversals": 2},
        {"block_type": "Crowd", "n": 5, "n_stepped": 5, "first_value": 4.0, "last_value": 4.0,
         "settled_value": 4.5, "reversals": 3}]
    assert [type(row["reversals"]) for row in result.tables["per_stage"].rows()] == [type(None), int, int]
    # The metrics are the last staircased stage's: Crowd.
    assert (result.metrics["settled_value"], result.metrics["stage_hardest_value"]) == (4.5, 4.0)
    assert (result.metrics["n_stepped_last"], result.metrics["n_stepped"]) == (5, 10)
    # A stage never reached keeps its row, empty.
    alone = _run(_slice(sim.synthetic_session(_stages("Alone")))).tables["per_stage"].rows()
    assert [(row["block_type"], row["n"], row["reversals"]) for row in alone] == [
        ("Alone", 1, None), ("Fade-in", 0, None), ("Crowd", 0, None)]


def test_the_last_staircased_stage_is_the_furthest_with_a_value():
    # Crowd reached, then a fall back to Fade-in: the metrics stay Crowd's, the furthest stage.
    trials = (_crowd([4, 5, 6], ["correct"] * 3)
              + _crowd([0.3, 0.2], ["wrong_target", "correct"], block_type="Fade-in", setting="distractor_fraction"))
    result = _run(_slice(sim.synthetic_session(trials)), skip_reversals=0, min_reversals=1)
    assert result.metrics["stage_hardest_value"] == 6.0
    assert math.isnan(result.metrics["settled_value"])  # Crowd's 4, 5, 6 never turned
    assert result.notes == ("settled_value: stage 'Crowd': not enough reversals: 0, and the estimate needs at "
                            "least 2",)
    assert (result.metrics["n_stepped_last"], result.metrics["n_stepped"]) == (3, 5)
    # Crowd reached with no stepped trial yet: Fade-in's staircase is the last one that ran.
    trials = (_crowd([0.3, 0.4], ["correct"] * 2, block_type="Fade-in", setting="distractor_fraction")
              + _crowd([4], ["correct"], stepped=0))
    result = _run(_slice(sim.synthetic_session(trials)))
    assert (result.metrics["stage_reached"], result.metrics["stage_hardest_value"]) == (2, 0.4)
    assert result.metrics["n_stepped_last"] == 2


def test_a_variable_is_a_setting_by_its_own_name_or_its_column():
    values = [4, 4, 4, 5, 5]
    task = _slice(sim.synthetic_session(_crowd(values, ["correct"] * 5)))
    by_name = _run(task)
    by_column = _run(task, variables={"Crowd": "setting_set_size"})
    assert by_name.tables["path"].rows() == by_column.tables["path"].rows()
    assert [row["value"] for row in by_name.tables["path"].rows()] == values
    # A setting that never varied lives in the condition: still each trial's value.
    flat = _slice(sim.synthetic_session(_crowd([7, 7], ["correct"] * 2)))
    assert [row["value"] for row in _run(flat).tables["path"].rows()] == [7, 7]
    assert _run(flat).metrics["reversals"] == 0


def test_the_array_s_drawn_count_is_not_the_staircase_s_value():
    """The pop-out's Crowd steps the setting `set_size`, which the array's drawn count (the trials'
    `set_size` column) may differ from; the staircase reads the setting."""
    trials = [SimTrial("correct", block_type="Crowd", stepped=1, set_size=3, settings={"set_size": value})
              for value in (4, 5)]
    assert [row["value"] for row in _run(_slice(sim.synthetic_session(trials))).tables["path"].rows()] == [4, 5]


def test_what_cannot_be_read_is_noted_not_raised():
    trials = _crowd([4, 5], ["correct"] * 2) + _crowd(["dim", "bright"], ["correct"] * 2, block_type="Fade-in",
                                                      setting="distractor_fraction")
    result = _run(_slice(sim.synthetic_session(trials)), variables={**VARIABLES, "Elsewhere": "x", "Alone": "nothing"})
    assert result.notes == (
        "variables: 'Elsewhere' is not one of the stages, so its staircase is not read",
        "variables: stage 'Fade-in' has setting 'distractor_fraction' that is not a number, so its path holds no "
        "values",
        "settled_value: stage 'Crowd': not enough reversals: 0, and the estimate needs at least 6",
    )
    assert [row["value"] for row in result.tables["path"].rows()] == [4, 5, None, None]
    # Alone has no stepped trial, so its missing setting is not noted; a stepped stage's is.
    missing = _run(_slice(sim.synthetic_session(_crowd([4], ["correct"]))), variables={"Crowd": "nonesuch"})
    assert missing.notes == ("variables: stage 'Crowd' has no setting 'nonesuch', so its path holds no values",)
    assert (missing.metrics["settled_value"], missing.metrics["n_stepped_last"], missing.metrics["n_stepped"]) == (
        None, 0, 1)
    # A stepped trial in a stage without a staircase is counted, with no value.
    loose = _run(_slice(sim.synthetic_session(_crowd([4], ["correct"], block_type="Alone"))))
    assert [row["value"] for row in loose.tables["path"].rows()] == [None]
    assert (loose.metrics["n_stepped"], loose.metrics["reversals"]) == (1, None)


def test_the_reference_popout_reads(preproc_root):
    result = _run(_slice(_read(POPOUT)))
    assert result.metrics["stage_reached"] == 0
    assert result.metrics["settled_value"] is None
    assert result.metrics["n_stepped"] == 0
    assert result.metrics == {"stage_reached": 0, "stage_hardest_value": None, "settled_value": None,
                              "n_stepped_last": 0, "reversals": None, "percent_correct_stepped": None,
                              "n_stepped": 0, "full_task": 0, "stage_change_from_last": None,
                              "percent_correct_stage_bar": 2 / 3, "n_stage_bar": 3}
    assert [(row["block_type"], row["n"]) for row in result.tables["per_stage"].rows()] == [
        ("Alone", 3), ("Fade-in", 0), ("Crowd", 0)]
    assert result.notes == ()


def test_reports_through_the_runner_and_reads_the_last_report(tmp_path):
    """The path, not the piece: two sessions run through `runner.run` with the real registry, the
    second's change read from the first's report on disk."""
    folder = tmp_path / "xtasks" / "tasks" / "sim_task"
    folder.mkdir(parents=True)
    (folder / "analysis.toml").write_text(
        'format = 1\ntask = "sim_task"\ntitle = "A test"\ndesigned_by = ["a builder"]\n\n[[blocks]]\n'
        'name = "staircase"\n[blocks.settings]\nstages = ["Alone", "Fade-in", "Crowd"]\n'
        'variables = {Crowd = "set_size"}\n', encoding="utf-8")
    options = {"xtasks_root": tmp_path / "xtasks", "reports_root": tmp_path / "reports", "library": None,
               "provenance": runner.Provenance("a" * 40, "b" * 40)}
    first = sim.synthetic_session(_stages("Alone", "Fade-in"), session_datetime=WHEN - dt.timedelta(days=1))
    second = sim.synthetic_session(_stages("Alone") + _crowd([4, 5], ["correct", "correct"]), session_datetime=WHEN)
    runner.run(first, **options)
    written = runner.run(second, **options)
    text = (written / "sim_task" / "staircase" / "numbers.json").read_text()
    numbers = json.loads(text)
    assert numbers["metrics"]["stage_reached"] == 2
    assert numbers["metrics"]["stage_change_from_last"] == 1
    assert numbers["metrics"]["settled_value"] is None  # 4 and 5: no reversal, written null
    assert "settled_value: stage 'Crowd': not enough reversals: 0, and the estimate needs at least 6" in text
    assert sorted(path.name for path in (written / "sim_task" / "staircase").iterdir()) == [
        "numbers.json", "path.png", "stages_over_sessions.png"]
    assert '"value":4.0' in text


def test_importing_the_block_loads_no_matplotlib():
    code = "import sys; import wl_xeval.staircase; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


# --- figures


def shown_text(fig) -> list[str]:
    return [text.get_text() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def _fixture_slices():
    yield "mac", _slice(_read(REFERENCE_MAC)), {}
    yield "wh", _slice(_read(REFERENCE_WH)), {}
    yield "popout", _slice(_read(POPOUT)), {}
    for folder in FUZZ:
        yield folder.name, _slice(_read(folder / "task" / "2027-01-14_01", "A")), {
            "stages": ("b0", "b1", "b2"), "variables": {"b1": "fix_hold", "b2": "target_luminance"}}
    values = _three_down_one_up(OUTCOMES)
    yield "crowd", _slice(sim.synthetic_session(_crowd(values, OUTCOMES))), {}
    long_run = _three_down_one_up((OUTCOMES * 12)[:300])
    yield "long", _slice(sim.synthetic_session(_crowd(long_run, (OUTCOMES * 12)[:300]))), {}
    fade = [round(0.1 * value - 0.3, 1) for value in values]
    yield "two-stages", _slice(sim.synthetic_session(
        _stages("Alone", "Alone") + _crowd(fade, OUTCOMES, block_type="Fade-in", setting="distractor_fraction")
        + _crowd(values, OUTCOMES))), {}
    yield "one-trial", _slice(sim.synthetic_session(_crowd([4], ["correct"]))), {}
    yield "all-wrong", _slice(sim.synthetic_session(_crowd([4, 4, 4], ["wrong_target"] * 3))), {}
    names = tuple(f"Stage number {k} with a long name" for k in range(1, 9))
    yield "eight-stages", _slice(sim.synthetic_session(
        _stages(*names[:6]) + _crowd(values, OUTCOMES, block_type=names[6], setting="crowd_floor_level"))), {
            "stages": names, "variables": {names[6]: "crowd_floor_level", names[7]: "x"}}


PASTS = {"no past": Past.empty(), "one past": _past(1),
         "sixty past": _past(*([0] * 20 + [1] * 25 + [2] * 15))}


def test_every_figure_is_polished(preproc_root):
    seen = 0
    for name, task, settings in _fixture_slices():
        for past_name, past in PASTS.items():
            result = _run(task, past, **settings)
            assert [figure.name for figure in result.figures] == ["path", "stages_over_sessions"], name
            for figure in result.figures:
                where = (name, past_name, figure.name)
                assert figure.title and figure.alt, where
                assert polish_problems(figure.figure) == [], where
                assert [text for text in shown_text(figure.figure) if "_" in text] == [], where
                assert "_" not in figure.title and "_" not in figure.alt, where
                seen += 1
    assert seen == 2 * len(PASTS) * (3 + len(FUZZ) + 6)


def test_the_path_is_one_panel_a_staircased_stage_correct_in_magenta():
    trials = (_crowd([0.1, 0.2], ["correct", "wrong_target"], block_type="Fade-in", setting="distractor_fraction")
              + _crowd([4, 4, 5], ["correct", "correct", "wrong_target"]))
    figure = _run(_slice(sim.synthetic_session(trials))).figures[0]
    axes = figure.figure.get_axes()
    assert [ax.get_title() for ax in axes] == ["Fade-in", "Crowd"]
    assert [ax.get_ylabel() for ax in axes] == ["Distractor fraction", "Set size"]
    assert axes[-1].get_xlabel() == "Trial"
    crowd = axes[1]
    marks = {mcolors.to_hex(collection.get_facecolor()[0]).upper() if len(collection.get_facecolor()) else "none":
             collection.get_offsets().tolist() for collection in crowd.collections}
    assert marks[MAGENTA] == [[3.0, 4.0], [4.0, 4.0]]
    assert [[float(x), float(y)] for x, y in marks["none"]] == [[5.0, 5.0]]
    (step,) = [line for line in crowd.lines if line.get_drawstyle() == "steps-post"]
    assert list(step.get_ydata()) == [4.0, 4.0, 5.0]
    texts = [text.get_text() for text in figure.figure.legends[0].get_texts()]
    assert texts == ["Correct", "Not correct", "Not settled: not enough reversals"]
    assert [line for line in crowd.lines if line.get_drawstyle() != "steps-post"] == []
    assert "no settled value: not enough reversals: 0" in figure.alt
    # The legend sits under the panels and their trial axis, never above a panel's title.
    renderer = figure.figure.canvas.get_renderer()
    figure.figure.draw(renderer)
    legend = figure.figure.legends[0].get_window_extent(renderer)
    assert all(legend.y1 <= ax.get_tightbbox(renderer).y0 for ax in figure.figure.get_axes())
    assert figure.title == "Staircase path, by stage"
    # Settled: the line runs at Levitt's estimate from the first reversal it averages to the last.
    turning = (_crowd([0.1, 0.2], ["correct", "wrong_target"], block_type="Fade-in", setting="distractor_fraction")
               + _crowd(TURNING, ["correct"] * len(TURNING)))
    figure = _run(_slice(sim.synthetic_session(turning))).figures[0]
    crowd = figure.figure.get_axes()[1]
    (line,) = [line for line in crowd.lines if line.get_drawstyle() != "steps-post"]
    # Crowd's trials are 3 to 13; its kept reversals are its 6th, 7th, 9th and 10th values.
    assert (list(line.get_xdata()), list(line.get_ydata())) == ([8.0, 12.0], [7.0, 7.0])
    texts = [text.get_text() for text in figure.figure.legends[0].get_texts()]
    assert texts == ["Correct", "Not correct", "Settled: mean of reversal midpoints"]
    assert "settled value, 7, the mean of the midpoints of 2 pairs of reversals (the first 2 left out)" in figure.alt
    # An unpaired last reversal is left out of the line as it is of the value: five reversals, 7 and 6 kept.
    five = (_crowd([0.1, 0.2], ["correct", "wrong_target"], block_type="Fade-in", setting="distractor_fraction")
            + _crowd(TURNING[:-1], ["correct"] * (len(TURNING) - 1)))
    crowd = _run(_slice(sim.synthetic_session(five)), min_reversals=5).figures[0].figure.get_axes()[1]
    (line,) = [line for line in crowd.lines if line.get_drawstyle() != "steps-post"]
    assert (list(line.get_xdata()), list(line.get_ydata())) == ([8.0, 9.0], [6.5, 6.5])


def test_with_no_staircase_the_path_says_so():
    figure = _run(_slice(sim.synthetic_session(_stages("Alone")))).figures[0]
    (ax,) = figure.figure.get_axes()
    assert sorted(shown_text(figure.figure)) == ["Staircase path, by stage", "no stepped trials"]
    assert ax.get_title() == "Staircase path, by stage"
    assert "No stepped trials" in figure.alt


def test_stages_over_sessions_marks_this_one():
    task = _slice(sim.synthetic_session(_stages("Alone", "Crowd")))
    figure = _run(task, _past(0, 1, 1)).figures[1]
    (ax,) = figure.figure.get_axes()
    assert [label.get_text() for label in ax.get_yticklabels()] == list(STAGES)
    colors = [mcolors.to_hex(collection.get_facecolor()[0]).upper() for collection in ax.collections]
    assert colors == [NAVY, MAGENTA]
    assert [collection.get_offsets().tolist() for collection in ax.collections] == [
        [[1.0, 0.0], [2.0, 1.0], [3.0, 1.0]], [[4.0, 2.0]]]
    assert ax.get_xlabel() == "Session, oldest first"
    assert figure.title == "Stage reached, over sessions"
    # No stage reached: this session has no point; the past still shows.
    none = _run(_slice(sim.synthetic_session(_stages("Elsewhere"))), _past(0, 1)).figures[1]
    (ax,) = none.figure.get_axes()
    assert [collection.get_offsets().tolist() for collection in ax.collections] == [[[1.0, 0.0], [2.0, 1.0]]]
    assert [list(line.get_xdata()) for line in ax.lines] == [[1.0, 2.0]]
    empty = _run(_slice(sim.synthetic_session(_stages("Elsewhere")))).figures[1]
    assert shown_text(empty.figure) == ["no stage reached"]


def test_every_number_written_is_plain_json():
    values = _three_down_one_up(OUTCOMES)
    task = _slice(sim.synthetic_session(_crowd(values, OUTCOMES)))
    _, numbers, _ = runner.run_block(Staircase, task, {"stages": list(STAGES), "variables": VARIABLES}, Past.empty())
    text = dump(numbers).decode()
    assert "NaN" not in text and "Infinity" not in text
    rows = json.loads(text)["tables"]["path"]
    assert {type(row["correct"]) for row in rows} == {bool}
    assert {type(row["stepped"]) for row in rows} == {int}
    turns = _turns(values)[2:6]  # six reversals: the first two left out, two pairs kept
    assert len(_turns(values)) == 6
    assert np.isclose(json.loads(text)["metrics"]["settled_value"], sum(turns) / 4)


def test_whole_values_and_sessions_tick_in_whole_numbers():
    def ticks(axis):
        low, high = sorted(axis.get_view_interval())
        return [tick for tick in axis.get_majorticklocs() if low <= tick <= high]

    one = _run(_slice(sim.synthetic_session(_crowd([4], ["correct"]))))
    (path,) = one.figures[0].figure.get_axes()
    (sessions,) = one.figures[1].figure.get_axes()
    assert ticks(path.yaxis) == [4.0] and ticks(path.xaxis) == [0.0, 1.0, 2.0]
    assert path.get_ylim() == (3.5, 4.5)  # one value: half a step either side, never a flat axis
    assert type(path.yaxis.get_major_locator()) is MaxNLocator  # whole numbers only
    assert ticks(sessions.xaxis) == [1.0]
    fade = _run(_slice(sim.synthetic_session(_crowd([0.1, 0.2], ["correct"] * 2, block_type="Fade-in",
                                                    setting="distractor_fraction"))))
    (fade_ax,) = fade.figures[0].figure.get_axes()
    assert any(tick != round(tick) for tick in ticks(fade_ax.yaxis))
    assert type(fade_ax.yaxis.get_major_locator()) is not MaxNLocator


def test_the_path_is_in_trial_order_whatever_the_rows_order():
    values = [4, 4, 4, 5, 6, 5]
    task = _slice(sim.synthetic_session(_crowd(values, ["correct"] * 4 + ["wrong_target", "correct"])))
    flipped = Table({name: task.trials[name][::-1] for name in task.trials.columns})
    result = _run(dataclasses.replace(task, trials=flipped))
    assert [row["trial_id"] for row in result.tables["path"].rows()] == [1, 2, 3, 4, 5, 6]
    assert [row["value"] for row in result.tables["path"].rows()] == values
    assert (result.metrics["stage_hardest_value"], result.metrics["reversals"]) == (5.0, 1)


def test_a_missing_value_is_left_out_of_the_reversals_and_the_rate_counts_the_declared_correct():
    trials = (_crowd([4, 5], ["correct", "early_response"])
              + [SimTrial("wrong_target", block_type="Crowd", stepped=1)]  # its line carries no set size
              + _crowd([4, 5], ["correct", "correct"]) + _crowd([9], ["early_response"], stepped=0))
    result = _run(_slice(sim.synthetic_session(trials)), skip_reversals=0, min_reversals=1)
    assert result.metrics["settled_value"] == 4.5  # 4, 5, 4, 5: reversals at 5 and 4
    assert result.metrics["reversals"] == 2
    assert [row["value"] for row in result.tables["path"].rows()] == [4, 5, None, 4, 5]
    assert result.metrics["percent_correct_stepped"] == 0.6
    # The settled line runs from the first reversal (trial 2) to the last (trial 4), past trial 3.
    (ax,) = result.figures[0].figure.get_axes()
    (line,) = [line for line in ax.lines if line.get_drawstyle() != "steps-post"]
    assert list(line.get_xdata()) == [2.0, 4.0]
    widened = _run(_slice(sim.synthetic_session(trials)), correct=("correct", "early_response"))
    assert widened.metrics["percent_correct_stepped"] == 0.8
    assert [row["correct"] for row in widened.tables["path"].rows()] == [True, True, False, True, True]


def test_a_true_or_false_setting_is_no_number_and_an_unstepped_stage_is_not_noted():
    trials = _crowd([True, False], ["correct"] * 2) + _stages("Alone")
    result = _run(_slice(sim.synthetic_session(trials)), variables={"Crowd": "set_size", "Alone": "nonesuch"})
    # Alone's variable is not noted, for it has no stepped trial; its missing hardest step is, for the
    # stage bar (Alone is the current stage, declared staircased).
    assert result.notes == ("variables: stage 'Crowd' has setting 'set_size' that is not a number, so its path "
                            "holds no values",
                            "stage bar: stage 'Alone' steps 'nonesuch', but `hardest` names no hardest step for it, "
                            "so no stage bar is judged")
    assert [row["value"] for row in result.tables["path"].rows()] == [None, None]


def test_the_figures_grow_with_their_names_and_stages():
    short = _run(_slice(sim.synthetic_session(_crowd([4, 5], ["correct"] * 2))))
    names = tuple(f"Stage number {k} with a long name" for k in range(1, 9))
    long = _run(_slice(sim.synthetic_session(_crowd([4, 5], ["correct"] * 2, block_type=names[0],
                                                    setting="a_setting_with_a_rather_long_name_indeed"))),
                stages=names, variables={names[0]: "a_setting_with_a_rather_long_name_indeed"})
    (short_width, _), (long_width, _) = (short.figures[0].figure.get_size_inches(),
                                                    long.figures[0].figure.get_size_inches())
    assert long_width > short_width
    sessions = [result.figures[1].figure.get_size_inches() for result in (short, long)]
    assert sessions[1][0] > sessions[0][0] and sessions[1][1] > sessions[0][1]
    (ax,) = short.figures[1].figure.get_axes()
    assert ax.get_ylim() == (-0.5, 2.5)


# ---- The stage bar (the PI, 2026-12-07: the rig's bar to move up) ----------------------------------


def _fade(fractions, outcomes, **more):
    return [SimTrial(outcome, block_type="Fade-in", settings={"distractor_fraction": fraction}, **more)
            for fraction, outcome in zip(fractions, outcomes, strict=True)]


def _bar(task, **settings):
    metrics = _run(task, **settings).metrics
    return metrics["percent_correct_stage_bar"], metrics["n_stage_bar"]


def test_the_stage_bar_counts_only_answers_at_the_current_stages_hardest_step():
    """The PI, 2026-12-07: the stage bar counts only the answers given at the current stage's hardest
    step, as the rig's bar to move up does. Fade-in's hardest step is its distractors at full."""
    trials = (_stages("Alone", "Alone")
              + _fade([0.5, 0.8, 1.0, 1.0, 0.9, 1.0, 1.0],
                      ["correct", "correct", "correct", "wrong_target", "correct", "correct", "no_response"]))
    bar, n = _bar(_slice(sim.synthetic_session(trials)))
    # At 1.0: correct, wrong_target, correct, no_response. Alone's and the easier levels' are left out.
    assert (bar, n) == (0.5, 4)
    # Every answer of a stage without a staircase is at its hardest step.
    assert _bar(_slice(sim.synthetic_session(_stages("Alone") * 3 + [SimTrial("abort", block_type="Alone")]))) == (
        0.75, 4)


def test_the_stage_bar_scores_answers_as_the_rig_and_the_pi():
    """Right is `correct` and `correct_reject`; no response and a catch break are wrong (the PI,
    2026-12-07); a trial that is no answer (a fixation break) is not counted."""
    outcomes = ["correct", "correct_reject", "no_response", "catch_break", "abort", "fixation_break", "no_fixation"]
    bar, n = _bar(_slice(sim.synthetic_session([SimTrial(outcome, block_type="Alone") for outcome in outcomes])))
    assert (bar, n) == (0.4, 5)


def test_the_stage_bar_is_the_trailing_visit_to_the_last_stage():
    """The rig starts its windows afresh at a stage's entry: after a fall back to Fade-in and a return
    to Crowd, only Crowd's last visit counts."""
    trials = (_crowd([12, 12], ["wrong_target", "wrong_target"]) + _fade([1.0], ["correct"])
              + _crowd([12, 12, 12], ["correct", "correct", "wrong_target"]))
    assert _bar(_slice(sim.synthetic_session(trials))) == (pytest.approx(2 / 3), 3)
    # Ending in Fade-in, the bar is Fade-in's.
    assert _bar(_slice(sim.synthetic_session(trials + _fade([1.0], ["abort"])))) == (0.0, 1)


def test_frozen_and_full_task_trials_feed_no_bar_and_end_no_visit():
    """A trial drawn with the training switch frozen or on the full task feeds no bar, and the stage
    it was drawn from goes on after it, as the rig's replay of a record passes over it."""
    trials = (_fade([1.0, 1.0], ["correct", "correct"], shaping="on")
              + [SimTrial("wrong_target", block_type="Crowd", shaping="full")]
              + _fade([1.0], ["wrong_target"], shaping="frozen") + _fade([1.0], ["abort"], shaping="on"))
    assert _bar(_slice(sim.synthetic_session(trials))) == (pytest.approx(2 / 3), 3)


def test_the_stage_bar_is_the_last_bar_n_answers():
    trials = _fade([1.0] * 60, ["wrong_target"] * 10 + ["correct"] * 50)
    assert _bar(_slice(sim.synthetic_session(trials))) == (1.0, 50)
    assert _bar(_slice(sim.synthetic_session(trials)), bar_n=55) == (pytest.approx(50 / 55), 55)


def test_an_eased_trial_is_left_out_of_the_stage_bar():
    """A trial a person's live change eased does not count toward moving up (wl-xcon's C3; the PI's
    Q8), where the trials say so."""
    task = _slice(sim.synthetic_session(_fade([1.0] * 4, ["correct", "wrong_target", "wrong_target", "correct"])))
    assert _bar(task) == (0.5, 4)
    eased = Table({**{name: task.trials[name] for name in task.trials.columns}, "eased": np.array([0, 1, 1, 0])})
    assert _bar(dataclasses.replace(task, trials=eased)) == (1.0, 2)


def test_at_hardest_is_the_value_or_beyond_it_the_harder_way():
    """wl-xcon's `task.at_hardest`: equal to within 1e-9, or beyond the last level the harder way;
    a value that is no finite number never is."""
    values = np.array([1.0, 1.0 + 1e-10, 0.9999, 1.2, np.nan, np.inf])
    assert list(at_hardest(values, Hardest(value=1.0, harder="higher"))) == [True, True, False, True, False, False]
    assert list(at_hardest(values, Hardest(value=1.0, harder="lower"))) == [True, True, True, False, False, False]
    fading = _fade([0.4, 0.2, 0.2], ["correct", "correct", "wrong_target"])
    assert _bar(_slice(sim.synthetic_session(fading)), hardest={"Fade-in": {"value": 0.2, "harder": "lower"}}) == (
        0.5, 2)


def test_a_stage_bar_that_cannot_be_judged_says_why():
    trials = _fade([1.0, 1.0], ["correct", "correct"])
    result = _run(_slice(sim.synthetic_session(trials)), hardest={})
    assert (result.metrics["percent_correct_stage_bar"], result.metrics["n_stage_bar"]) == (None, 0)
    assert "stage bar: stage 'Fade-in' steps 'distractor_fraction', but `hardest` names no hardest step for it, " \
           "so no stage bar is judged" in result.notes
    result = _run(_slice(sim.synthetic_session(trials)), hardest={**HARDEST, "Alone": {"value": 1, "harder": "lower"}})
    assert "hardest: 'Alone' has no staircase in `variables`, so its hardest step is not read" in result.notes
    frozen = _run(_slice(sim.synthetic_session(_fade([1.0], ["correct"], shaping="frozen"))))
    assert frozen.metrics["n_stage_bar"] == 0
    assert "stage bar: no trial was drawn with the training switch on, so no answer fed a bar" in frozen.notes
    empty = _run(_slice(sim.synthetic_session(_stages("Other"))))
    assert (empty.metrics["percent_correct_stage_bar"], empty.metrics["n_stage_bar"]) == (None, 0)


def test_a_correct_rejection_is_a_staircases_success():
    """The rig's staircase reads a correct rejection as a success (`task.RIGHT`; TSK-33), so the
    stepped trials' rate does too."""
    trials = _crowd([4, 4, 4, 4], ["correct", "correct_reject", "wrong_target", "false_alarm"])
    result = _run(_slice(sim.synthetic_session(trials)))
    assert result.metrics["percent_correct_stepped"] == 0.5
    assert [row["correct"] for row in result.tables["path"].rows()] == [True, True, False, False]
