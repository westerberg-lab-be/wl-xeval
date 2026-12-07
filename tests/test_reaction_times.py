"""The `reaction_times` block: each answered trial's reaction time from wl-preproc's offline
saccade detection, beside the rig's, and where the two disagree.

The sessions are synthetic, with synthetic eye events whose truth is exact (`sim.EyeTruth`, every
start time the truth's), and wl-xcon's fixture sessions with synthetic eye events laid on them.
Each figure the block draws is held to `figures.polish_problems` and shows no underscore.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.text import Text
from pydantic import ValidationError

from wl_xeval import blocks, preproc, runner, sim
from wl_xeval.behavior_summary import LABEL_BUDGET
from wl_xeval.figures import MAGENTA, NAVY, polish_problems
from wl_xeval.past import Past
from wl_xeval.reaction_times import PERCENTILE_METHOD, ReactionTimes
from wl_xeval.report import dump
from wl_xeval.sim import DETECTION_COLUMNS, GO_CODE, ONSET_CODE, EyeTruth, SimTrial
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())

#: The settings a task declares: the go and the rig's onset, wl-xcon's allocation.
CODES = {"go_code": GO_CODE, "rig_onset_code": ONSET_CODE}


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _run(task, **settings):
    return ReactionTimes().run(task, ReactionTimes.Settings(**{**CODES, **settings}), Past.empty())


def _saccade(trial_id, start_s, size=10.0):
    return EyeTruth(trial_id, start_s, (size, 0.0), (), 1.0)


def _session(trials, truths, **eye):
    """A synthetic session of `trials` with the eye's `truths` (each time from the trial's go)."""
    return _slice(sim.with_synthetic_eye(sim.synthetic_session(trials), truths, **eye))


def _rts(rts, rig=None, **trial):
    """One correct trial a reaction time, its saccade at that time after the go; the rig's own, if given."""
    rig = rig or [None] * len(rts)
    trials = [SimTrial("correct", rig_rt_s=rig_rt, **trial) for rig_rt in rig]
    return _session(trials, [_saccade(k, rt) for k, rt in enumerate(rts, start=1) if rt is not None])


def _with_rows(task, rows, validity=None):
    """`task` with `rows` added to its detections under engbert_kliegl on conjunction; each row a
    dict of `start_s` (session seconds), `label` and `amplitude_deg`."""
    eye = task.session.eye
    key = ("engbert_kliegl", "conjunction")
    old = eye.detections[key].rows()
    new = [{column: row.get(column) for column in DETECTION_COLUMNS} for row in rows]
    table = Table.from_rows(sorted(old + new, key=lambda row: row["start_s"]), columns=DETECTION_COLUMNS)
    eye = dataclasses.replace(eye, detections={**eye.detections, key: table},
                              validity={**eye.validity, **(validity or {})})
    session = dataclasses.replace(task.session, eye=eye)
    return dataclasses.replace(task, session=session)


def _go(task, trial_id):
    return float(task.event_time(GO_CODE)[list(task.trials["trial_id"]).index(trial_id)])


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["reaction_times"] is ReactionTimes
    assert blocks.block_problems(ReactionTimes) == []
    assert (ReactionTimes.name, ReactionTimes.version, ReactionTimes.needs) == (
        "reaction_times", 1, frozenset({"trials", "events", "eye_events"}))
    defaults = ReactionTimes.Settings(go_code=4139)
    assert defaults.model_dump() == {
        "go_code": 4139, "rig_onset_code": None, "detector": "engbert_kliegl", "trace": "conjunction",
        "labels": ("saccade",), "min_amplitude_deg": 1.0, "max_rt_s": 1.0, "outcomes": ("correct",), "by": (),
        "disagree_s": 0.020, "floor_s": 0.080, "slope_by": None, "slope_where": {}}
    fields = ReactionTimes.Settings.model_fields
    assert [name for name, field in fields.items() if "builder's default" not in (field.description or "")] == [
        "go_code"]
    assert "[@engbert2003microsaccades]" in fields["detector"].description
    assert {key: (metric.unit, metric.flaggable, metric.count) for key, metric in ReactionTimes.metrics.items()} == {
        "median_rt_s": ("s", True, "n_rt"), "n_rt": ("trials", False, None),
        "share_missing": ("fraction", True, "n_considered"), "n_considered": ("trials", False, None),
        "share_below_floor": ("fraction", True, "n_rt"), "share_disagree": ("fraction", True, "n_compared"),
        "n_compared": ("trials", False, None), "slope_s_per_item": ("s per item", False, "n_rt")}


def test_the_go_code_is_required_and_the_settings_are_bounded():
    with pytest.raises(ValidationError):
        ReactionTimes.Settings()
    for bad in ({"max_rt_s": 0.0}, {"disagree_s": -0.001}, {"floor_s": -0.001}, {"min_amplitude_deg": -0.1},
                {"go_code": -1}, {"rig_onset_code": -1}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            ReactionTimes.Settings(**{"go_code": 4139, **bad})


def test_offline_rt_is_the_first_saccade_after_the_go():
    result = _run(_rts([0.18, 0.22, 0.25]))
    rows = result.tables["per_trial"].rows()
    assert [row["offline_rt_s"] for row in rows] == pytest.approx([0.18, 0.22, 0.25])
    assert result.metrics["median_rt_s"] == pytest.approx(0.22)
    assert (result.metrics["n_rt"], result.metrics["n_considered"], result.metrics["share_missing"]) == (3, 3, 0.0)
    assert [row["trial_id"] for row in rows] == [1, 2, 3]
    task = _rts([0.18, 0.22, 0.25])
    assert [row["go_s"] for row in rows] == pytest.approx([_go(task, k) for k in (1, 2, 3)])
    assert [row["missing"] for row in rows] == [None, None, None]


def test_small_saccades_and_other_labels_are_passed_over():
    task = _session([SimTrial("correct")], [EyeTruth(1, 0.20, (10.0, 0.0), (0.05,), 1.0)])
    assert _run(task).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(0.20)
    go = _go(task, 1)
    task = _with_rows(task, [{"start_s": go + 0.08, "label": "saccade", "amplitude_deg": 0.5},
                             {"start_s": go + 0.10, "label": "pso", "amplitude_deg": 5.0},
                             {"start_s": go + 0.12, "label": "saccade", "amplitude_deg": None}])
    assert _run(task).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(0.20)
    assert _run(task, min_amplitude_deg=0.5).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(0.08)
    assert _run(task, labels=("pso",)).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(0.10)
    assert _run(task, min_amplitude_deg=1.0, labels=("saccade", "pso")).tables["per_trial"].rows()[0][
        "offline_rt_s"] == pytest.approx(0.10)


def test_a_saccade_before_the_go_is_no_answer():
    task = _rts([0.30])
    task = _with_rows(task, [{"start_s": _go(task, 1) - 0.05, "label": "saccade", "amplitude_deg": 8.0}])
    assert _run(task).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(0.30)
    exact = _rts([0.30])
    exact = _with_rows(exact, [{"start_s": _go(exact, 1), "label": "saccade", "amplitude_deg": 8.0}])
    assert _run(exact).tables["per_trial"].rows()[0]["offline_rt_s"] == 0.0


def test_the_window_ends_at_max_rt_s_and_at_the_trial_s_end():
    task = _rts([1.2])
    assert _run(task).tables["per_trial"].rows()[0]["missing"] == "no_saccade"
    assert _run(task, max_rt_s=1.5).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(1.2)
    at_the_edge = _rts([1.0])
    assert _run(at_the_edge).tables["per_trial"].rows()[0]["offline_rt_s"] == pytest.approx(1.0)
    # The first trial ends 1.5 s after its go (sim.TAIL_S); its window may not reach the next one's saccade.
    task = _session([SimTrial("correct"), SimTrial("correct")], [_saccade(2, 0.2)])
    rows = _run(task, max_rt_s=10.0).tables["per_trial"].rows()
    assert [(row["offline_rt_s"], row["missing"]) for row in rows] == [(None, "no_saccade"),
                                                                       (pytest.approx(0.2), None)]


def test_missing_go_or_saccade_is_counted_not_dropped():
    trials = [SimTrial("correct"), SimTrial("correct", go_s=None), SimTrial("correct"), SimTrial("correct")]
    task = _session(trials, [_saccade(1, 0.2), EyeTruth(2, 0.2, (10.0, 0.0), (), 1.0), EyeTruth(3, None, (0, 0), (), 1.0),
                             _saccade(4, 0.3)])
    result = _run(task)
    assert (result.metrics["n_considered"], result.metrics["n_rt"]) == (4, 2)
    assert result.metrics["share_missing"] == 0.5
    rows = result.tables["per_trial"].rows()
    assert [row["trial_id"] for row in rows] == [1, 2, 3, 4]
    assert [row["offline_rt_s"] for row in rows] == [pytest.approx(0.2), None, None, pytest.approx(0.3)]
    assert [row["missing"] for row in rows] == [None, "no_go", "no_saccade", None]
    assert rows[1]["go_s"] is None
    assert result.metrics["median_rt_s"] == pytest.approx(0.25)


def test_the_eye_lost_at_the_go_is_counted_as_missing():
    task = _rts([0.2] * 4, rig=[0.2] * 4)
    stretch = [(_go(task, 1) - 0.1, _go(task, 1) + 0.1, "blink"), (_go(task, 2) - 0.1, _go(task, 2), "lost"),
               (_go(task, 3), _go(task, 3) + 0.01, "invalid"), (_go(task, 4) + 0.05, _go(task, 4) + 0.1, "blink")]
    marked = Table.from_rows([dict(zip(("start_s", "stop_s", "label"), row, strict=True)) for row in stretch])
    for eye in ("left", "right"):
        result = _run(_with_rows(task, [], {eye: marked}))
        rows = result.tables["per_trial"].rows()
        assert [row["missing"] for row in rows] == ["eye_lost"] * 3 + [None], eye
        assert [row["offline_rt_s"] for row in rows] == [None, None, None, pytest.approx(0.2)]
        assert result.metrics["share_missing"] == 0.75
        assert [row["disagreement"] for row in rows] == [None, None, None, "none"]
        assert result.metrics["n_compared"] == 1
    other = Table.from_rows([{"start_s": _go(task, 1) - 0.1, "stop_s": _go(task, 1) + 0.1, "label": "glitch"}])
    assert _run(_with_rows(task, [], {"left": other})).tables["per_trial"].rows()[0]["missing"] is None


def test_the_eye_each_trace_reads():
    base = _session([SimTrial("correct")], [_saccade(1, 0.2)], trace="left")
    go = _go(base, 1)
    lost = Table.from_rows([{"start_s": go - 0.1, "stop_s": go + 0.1, "label": "blink"}])
    eye = base.session.eye
    for marked, trace, expected in (("right", "left", None), ("left", "left", "eye_lost"),
                                    ("right", "right", "eye_lost"), ("left", "right", None)):
        detections = {("engbert_kliegl", trace): eye.detections[("engbert_kliegl", "left")]}
        view = dataclasses.replace(base.session, eye=dataclasses.replace(
            eye, detections=detections, validity={**eye.validity, marked: lost}))
        task = dataclasses.replace(base, session=view)
        assert _run(task, trace=trace).tables["per_trial"].rows()[0]["missing"] == expected, (marked, trace)


def test_disagreement_kinds():
    trials = [SimTrial("correct", rig_rt_s=0.20), SimTrial("correct"), SimTrial("correct", rig_rt_s=0.20),
              SimTrial("correct", rig_rt_s=0.20)]
    task = _session(trials, [_saccade(1, 0.25), _saccade(2, 0.22), _saccade(4, 0.21)])
    result = _run(task)
    rows = result.tables["per_trial"].rows()
    assert [row["disagreement"] for row in rows] == ["timing", "offline_only", "rig_only", "none"]
    assert result.metrics["share_disagree"] == 0.75
    assert result.metrics["n_compared"] == 4
    assert [row["rig_rt_s"] for row in rows] == [pytest.approx(0.2), None, pytest.approx(0.2), pytest.approx(0.2)]
    # Kept to nine decimals, as the times are: 0.25 - 0.20 is 0.05, not 0.04999...
    assert [row["difference_s"] for row in rows] == [0.05, None, None, 0.01]
    assert _run(task, disagree_s=0.06).metrics["share_disagree"] == 0.5
    # "More than" disagree_s: 20 ms apart, exactly, agrees.
    # 0.17 - 0.15 is 0.020000000000000018 in floating point; the difference is kept to nine decimals.
    edge = _rts([0.22, 0.17, 0.2201], rig=[0.20, 0.15, 0.20])
    assert [row["disagreement"] for row in _run(edge).tables["per_trial"].rows()] == ["none", "none", "timing"]


def test_neither_is_an_agreement_and_an_uncompared_trial_has_no_kind():
    trials = [SimTrial("correct"), SimTrial("correct", go_s=None, rig_rt_s=0.2), SimTrial("correct", rig_rt_s=0.2)]
    task = _session(trials, [_saccade(3, 0.2)])
    result = _run(task)
    assert [row["disagreement"] for row in result.tables["per_trial"].rows()] == ["neither", None, "none"]
    assert (result.metrics["n_compared"], result.metrics["share_disagree"]) == (2, 0.0)


def test_without_the_rig_s_code_nothing_is_compared_and_a_note_says_so():
    task = _rts([0.2, 0.3], rig=[0.2, 0.2])
    result = _run(task, rig_onset_code=None)
    assert [row["rig_rt_s"] for row in result.tables["per_trial"].rows()] == [None, None]
    assert [row["disagreement"] for row in result.tables["per_trial"].rows()] == [None, None]
    assert (result.metrics["n_compared"], result.metrics["share_disagree"]) == (0, None)
    assert result.notes == ("rig_onset_code is not declared, so no trial is compared with the rig's scoring",)
    assert _run(task).notes == ()


def test_the_rig_s_onset_is_its_first_at_or_after_the_go():
    task = _rts([0.25], rig=[0.25])
    go = _go(task, 1)
    # Listed out of time order, as nothing promises events come sorted.
    early = Table.from_rows([{"time_s": go + 0.4, "code": ONSET_CODE, "trial_id": 1},
                             {"time_s": go - 0.1, "code": ONSET_CODE, "trial_id": 1}, *task.events.rows()])
    task = dataclasses.replace(task, events=early)
    assert _run(task).tables["per_trial"].rows()[0]["rig_rt_s"] == pytest.approx(0.25)
    at_the_go = _rts([0.0], rig=[0.0])
    assert _run(at_the_go).tables["per_trial"].rows()[0]["rig_rt_s"] == 0.0


def test_the_rows_are_in_trial_order_whatever_the_table_s():
    task = _rts([0.2, 0.3, 0.4])
    reverse = task.trials.where([True] * 3)
    backwards = Table({name: reverse[name][::-1] for name in reverse.columns})
    rows = _run(dataclasses.replace(task, trials=backwards)).tables["per_trial"].rows()
    assert [(row["trial_id"], row["offline_rt_s"]) for row in rows] == [
        (1, pytest.approx(0.2)), (2, pytest.approx(0.3)), (3, pytest.approx(0.4))]


def test_only_the_declared_outcomes_are_considered():
    trials = [SimTrial("correct"), SimTrial("wrong_target"), SimTrial("abort")]
    task = _session(trials, [_saccade(1, 0.2), _saccade(2, 0.3), _saccade(3, 0.4)])
    assert [row["trial_id"] for row in _run(task).tables["per_trial"].rows()] == [1]
    result = _run(task, outcomes=("correct", "wrong_target"))
    assert [row["trial_id"] for row in result.tables["per_trial"].rows()] == [1, 2]
    assert result.metrics["median_rt_s"] == pytest.approx(0.25)


def test_the_floor():
    result = _run(_rts([0.05, 0.079, 0.2, 0.3]))
    assert result.metrics["share_below_floor"] == 0.5
    assert _run(_rts([0.05, 0.079, 0.2, 0.3]), floor_s=0.06).metrics["share_below_floor"] == 0.25
    assert _run(_rts([0.08])).metrics["share_below_floor"] == 0.0


def test_percentiles_by_group():
    rts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.2, 0.25, 0.6]
    trials = [SimTrial("correct", block_type="A")] * 5 + [SimTrial("correct", block_type="B")] * 3 + [
        SimTrial("correct", block_type="B")]
    task = _session(trials, [_saccade(k, rt) for k, rt in enumerate(rts, start=1)])
    result = _run(task, by=("block_type",))
    a, b = result.tables["by_group"].rows()
    assert PERCENTILE_METHOD == "linear"
    assert (a["block_type"], a["n_considered"], a["n"]) == ("A", 5, 5)
    assert a["p50"] == pytest.approx(0.3) and a["p10"] == pytest.approx(0.14)
    assert [a[f"p{p}"] for p in (10, 25, 50, 75, 90)] == pytest.approx(
        list(np.percentile([0.1, 0.2, 0.3, 0.4, 0.5], [10, 25, 50, 75, 90], method="linear")))
    assert a["mean"] == pytest.approx(0.3)
    assert (b["block_type"], b["n_considered"], b["n"], b["p50"], b["mean"]) == (
        "B", 4, 3, pytest.approx(0.25), pytest.approx(0.35))
    assert list(result.tables["by_group"].columns) == ["block_type", "group_label", "n_considered", "n", "p10", "p25",
                                                       "p50", "p75", "p90", "mean"]
    assert [row["block_type"] for row in result.tables["per_trial"].rows()] == ["A"] * 5 + ["B"] * 4


def test_a_group_without_reaction_times_is_kept_and_a_missing_by_column_is_named():
    trials = [SimTrial("correct", block_type="A"), SimTrial("correct", block_type="B")]
    result = _run(_session(trials, [_saccade(1, 0.2)]), by=("block_type", "nonesuch"))
    rows = result.tables["by_group"].rows()
    assert [(row["block_type"], row["n_considered"], row["n"], row["p50"], row["mean"]) for row in rows] == [
        ("A", 1, 1, pytest.approx(0.2), pytest.approx(0.2)), ("B", 1, 0, None, None)]
    assert result.notes == ("by: the trials have no column or setting 'nonesuch', so it is left out of the groups",)
    whole = _run(_session(trials, [_saccade(1, 0.2)])).tables["by_group"].rows()
    assert len(whole) == 1 and (whole[0]["n_considered"], whole[0]["n"]) == (2, 1)


def test_a_whole_numbered_key_is_written_whole():
    trials = [SimTrial("correct", set_size=4, target_place=0), SimTrial("correct"),
              SimTrial("correct", set_size=8, target_place=1)]
    result = _run(_session(trials, [_saccade(k, 0.2) for k in (1, 2, 3)]), by=("set_size",))
    assert [row["set_size"] for row in result.tables["per_trial"].rows()] == [4, None, 8]
    assert [row["set_size"] for row in result.tables["by_group"].rows()] == [4, 8, None]
    assert [type(row["set_size"]) for table in ("per_trial", "by_group")
            for row in result.tables[table].rows() if row["set_size"] is not None] == [int] * 4
    text = dump(runner.run_block(ReactionTimes, _session(trials, [_saccade(1, 0.2)]),
                                 {**CODES, "by": ["set_size"]}, Past.empty())[1]).decode()
    assert '"set_size":4,' in text and '"set_size":4.0' not in text


def _search(medians_by_size, crowd="Crowd", extra=()):
    """Three trials a set size in `crowd`, their median the one given and their mean not; `extra`
    trials elsewhere."""
    trials, truths = [], []
    for size, median in medians_by_size.items():
        for offset in (-0.01, 0.0, 0.0125 * size):
            trials.append(SimTrial("correct", block_type=crowd, set_size=size, target_place=0))
            truths.append(median + offset)
    for size, rt in extra:
        trials.append(SimTrial("correct", block_type="Alone", set_size=size, target_place=0))
        truths.append(rt)
    return _session(trials, [_saccade(k, rt) for k, rt in enumerate(truths, start=1)])


def test_slope_by_set_size():
    where = {"slope_by": "set_size", "slope_where": {"block_type": "Crowd"}}
    flat = _run(_search({4: 0.20, 8: 0.20, 12: 0.20}), **where)
    assert flat.metrics["slope_s_per_item"] == pytest.approx(0.0, abs=1e-12)
    rising = _run(_search({4: 0.20, 8: 0.24, 12: 0.28}), **where)
    assert rising.metrics["slope_s_per_item"] == pytest.approx(0.01)
    # Only rows matching slope_where are used: the Alone trials would tilt it.
    task = _search({4: 0.20, 8: 0.20, 12: 0.20}, extra=[(4, 0.1), (12, 0.6)])
    assert _run(task, **where).metrics["slope_s_per_item"] == pytest.approx(0.0, abs=1e-12)
    assert _run(task, slope_by="set_size").metrics["slope_s_per_item"] > 0.001
    # The value is matched as text, so a set size of 4 reads "4".
    assert _run(task, slope_by="set_size", slope_where={"set_size": "4"}).metrics["slope_s_per_item"] is None
    assert _run(_search({4: 0.20, 8: 0.24, 12: 0.28})).metrics["slope_s_per_item"] is None


def test_the_slope_needs_two_levels_and_says_why_not():
    one = _run(_search({4: 0.20}), slope_by="set_size")
    assert one.metrics["slope_s_per_item"] is None
    assert one.notes == ("slope: one level of 'set_size' holds a reaction time, and a slope takes two or more",)
    none = _run(_search({4: 0.20}), slope_by="set_size", slope_where={"block_type": "Elsewhere"})
    assert none.notes == ("slope: no level of 'set_size' holds a reaction time, and a slope takes two or more",)
    # A level whose trials have no reaction time is no level.
    trials = [SimTrial("correct", set_size=4, target_place=0), SimTrial("correct", set_size=8, target_place=0)]
    assert _run(_session(trials, [_saccade(1, 0.2)]), slope_by="set_size").metrics["slope_s_per_item"] is None
    for name in ("nonesuch", "block_type"):
        where = {"slope_where": {"nonesuch": "x"}} if name == "block_type" else {}
        result = _run(_search({4: 0.2, 8: 0.3}), slope_by=name, **where)
        assert result.metrics["slope_s_per_item"] is None
        assert result.notes == ("slope: the trials have no column or setting 'nonesuch', so there is no slope",)
    text_levels = _run(_search({4: 0.2, 8: 0.3}), slope_by="block_type")
    assert text_levels.metrics["slope_s_per_item"] is None


def test_no_eye_events_skip_with_reason():
    task = _slice(sim.synthetic_session([SimTrial("correct", rig_rt_s=0.2)]))
    entry, numbers, figures = runner.run_block(ReactionTimes, task, CODES, Past.empty())
    assert (entry.status, entry.reason, numbers, figures) == ("skipped", "no eye data in this file", None, ())


def test_another_detector_is_used_when_declared():
    task = _slice(sim.with_synthetic_eye(sim.synthetic_session([SimTrial("correct")]), [_saccade(1, 0.2)],
                                         detector="otero_millan"))
    with pytest.raises(blocks.Skip) as skipped:
        _run(task)
    assert str(skipped.value) == ("no detections from engbert_kliegl on conjunction; this file has: "
                                  "otero_millan/conjunction")
    assert _run(task, detector="otero_millan").metrics["median_rt_s"] == pytest.approx(0.2)
    entry, _, _ = runner.run_block(ReactionTimes, task, CODES, Past.empty())
    assert (entry.status, entry.reason) == ("skipped", str(skipped.value))
    both = sim.with_synthetic_eye(sim.with_synthetic_eye(sim.synthetic_session([SimTrial("correct")]),
                                                         [_saccade(1, 0.3)], detector="otero_millan"),
                                  [_saccade(1, 0.2)], detector="nslr", trace="left")
    with pytest.raises(blocks.Skip, match="this file has: nslr/left, otero_millan/conjunction$"):
        _run(_slice(both))
    assert _run(_slice(both), detector="nslr", trace="left").metrics["median_rt_s"] == pytest.approx(0.2)


def test_an_empty_slice_gives_missing_numbers_and_says_so():
    task = _rts([0.2])
    nothing = dataclasses.replace(task, trials=task.trials.where([False]))
    result = _run(nothing)
    assert result.metrics == {"median_rt_s": None, "n_rt": 0, "share_missing": None, "n_considered": 0,
                              "share_below_floor": None, "share_disagree": None, "n_compared": 0,
                              "slope_s_per_item": None}
    assert result.tables["per_trial"].rows() == [] and result.tables["by_group"].rows() == []
    assert [polish_problems(figure.figure) for figure in result.figures] == [[], [], []]


def test_it_runs_through_the_runner_and_writes_strict_json():
    task = _session([SimTrial("correct", rig_rt_s=0.2), SimTrial("correct", go_s=None)], [_saccade(1, 0.21)])
    entry, numbers, figures = runner.run_block(ReactionTimes, task, CODES, Past.empty())
    assert entry.status == "ran", entry.reason
    assert [figure.name for figure in figures] == ["distributions", "by_group", "offline_vs_rig"]
    text = dump(numbers).decode()
    assert "NaN" not in text and "Infinity" not in text
    loaded = json.loads(text)
    assert loaded["tables"]["per_trial"][1]["offline_rt_s"] is None
    assert loaded["units"]["median_rt_s"] == "s" and loaded["units"]["slope_s_per_item"] == "s per item"


# --- The figures -------------------------------------------------------------------------------------------------

def _eye_on(view, seed=0):
    """`view` with a synthetic saccade in each trial, near the rig's onset where it has one: some
    within 20 ms, some further, one found only offline and one only by the rig."""
    rng = np.random.default_rng(seed)
    task = _slice(view)
    go = task.event_time(GO_CODE)
    onset = task.event_time(ONSET_CODE) - go
    # The fixtures' trials are short; a saccade is kept inside its trial, where its window ends.
    span = np.asarray(task.trials["stop_s"], dtype=float) - go
    truths = []
    for row, trial_id in enumerate(task.trials["trial_id"]):
        if row % 7 == 3:
            continue
        rig = float(onset[row]) if np.isfinite(onset[row]) else 0.2
        start = rig + float(rng.choice([0.005, -0.01, 0.04, 0.12]))
        end = float(span[row]) if np.isfinite(span[row]) else 1.0
        truths.append(_saccade(int(trial_id), min(max(0.0, start), 0.95 * end)))
    return sim.with_synthetic_eye(view, truths)


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


def _fixture_slices():
    yield "reference-mac", _slice(_eye_on(_read(REFERENCE_MAC)))
    yield "reference-wh-dws0", _slice(_eye_on(_read(REFERENCE_WH)))
    yield "popout-standard", _slice(_eye_on(_read(POPOUT)))
    for folder in FUZZ:
        yield folder.name, _slice(_eye_on(_read(folder / "task" / "2027-01-14_01", "A")))
    yield "one trial", _rts([0.2], rig=[0.2])
    yield "no reaction times", _rts([None, None], rig=[0.2, None])
    rng = np.random.default_rng(3)
    many = [SimTrial(("correct", "abort")[k % 9 == 0], block_type=f"Block number {k % 9}", rig_rt_s=0.2,
                     set_size=(4, 8, 12)[k % 3], target_place=0) for k in range(300)]
    truths = [_saccade(k, float(rng.uniform(0.06, 0.5))) for k in range(1, 301)]
    yield "nine groups", _session(many, truths)
    long_names = [SimTrial("correct", block_type=f"a rather long block type name {k}", rig_rt_s=0.2 + 0.01 * k)
                  for k in range(12)]
    yield "long names", _session(long_names, [_saccade(k, 0.18 + 0.012 * k) for k in range(1, 13)])


def shown_text(fig) -> list[str]:
    return [text.get_text() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def test_every_figure_is_polished(preproc_root):
    settings = [{}, {"by": ("block_type",)}, {"by": ("block_type", "set_size")}, {"rig_onset_code": None},
                {"outcomes": ("correct", "abort"), "by": ("condition",)}]
    seen = 0
    for name, task in _fixture_slices():
        for these in settings:
            result = _run(task, **these)
            assert [figure.name for figure in result.figures] == ["distributions", "by_group", "offline_vs_rig"]
            for figure in result.figures:
                assert figure.title and figure.alt, (name, these, figure.name)
                assert polish_problems(figure.figure) == [], (name, these, figure.name)
                assert [text for text in shown_text(figure.figure) if "_" in text] == [], (name, these, figure.name)
                assert "_" not in figure.title and "_" not in figure.alt, (name, these, figure.name)
                seen += 1
    assert seen == 3 * len(settings) * (3 + len(FUZZ) + 4)


def test_the_distributions_are_one_step_line_a_group_and_the_floor():
    rts = [0.1, 0.2, 0.3, 0.15, 0.25]
    trials = [SimTrial("correct", block_type="A")] * 3 + [SimTrial("correct", block_type="B")] * 2
    result = _run(_session(trials, [_saccade(k, rt) for k, rt in enumerate(rts, start=1)]), by=("block_type",))
    (ax,) = result.figures[0].figure.get_axes()
    steps = [line for line in ax.lines if line.get_drawstyle() == "steps-post"]
    assert [list(np.round(line.get_xdata(), 6)) for line in steps] == [[100.0, 100.0, 200.0, 300.0],
                                                                        [150.0, 150.0, 250.0]]
    assert [mcolors.to_hex(line.get_color()).upper() for line in steps] == [NAVY, MAGENTA]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["A (n = 3)", "B (n = 2)", "Floor (80 ms)"]
    (floor,) = [line for line in ax.lines if line.get_drawstyle() != "steps-post"]
    assert list(floor.get_xdata()) == [80.0, 80.0]
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == (
        "Reaction time (ms)", "Fraction of trials", "Reaction times, by block type")
    assert ax.get_xlim()[0] == 0.0


def test_a_time_axis_of_zeros_is_still_an_axis():
    result = _run(_rts([0.0], rig=[0.0]))
    for figure in result.figures:
        (ax,) = figure.figure.get_axes()
        assert ax.get_xlim() == (0.0, 100.0), figure.name
    later = _run(_rts([0.5], rig=[0.5]))
    for figure in later.figures:
        (ax,) = figure.figure.get_axes()
        assert ax.get_xlim() == (0.0, pytest.approx(540.0)), figure.name
    (ax,) = _run(_rts([0.05]), floor_s=0.2).figures[0].figure.get_axes()
    assert ax.get_xlim() == (0.0, pytest.approx(216.0))


def test_the_distributions_widen_for_long_group_names():
    def width(name):
        task = _session([SimTrial("correct", block_type=name)], [_saccade(1, 0.2)])
        return _run(task, by=("block_type",)).figures[0].figure.get_figwidth()

    assert width("A") == 5.2
    # Wider for a long name, but no wider than a label can be (`LABEL_BUDGET`, XE-008).
    assert 5.2 < width("a long block type name, longer than most") <= 4.0 + 0.06 * LABEL_BUDGET


def test_more_groups_than_colors_differ_by_their_dashes():
    trials = [SimTrial("correct", block_type=f"g{k}") for k in range(8)]
    result = _run(_session(trials, [_saccade(k, 0.1 + 0.01 * k) for k in range(1, 9)]), by=("block_type",))
    (ax,) = result.figures[0].figure.get_axes()
    steps = [line for line in ax.lines if line.get_drawstyle() == "steps-post"]
    looks = {(mcolors.to_hex(line.get_color()), line.get_linestyle()) for line in steps}
    assert len(steps) == len(looks) == 8


def test_the_boxes_are_the_table_s_percentiles():
    rts = [0.1, 0.2, 0.3, 0.4, 0.5]
    trials = [SimTrial("correct", block_type="A")] * 5 + [SimTrial("correct", block_type="B")]
    result = _run(_session(trials, [_saccade(k, rt) for k, rt in enumerate(rts, start=1)]), by=("block_type",))
    (ax,) = result.figures[1].figure.get_axes()
    assert [text.get_text() for text in ax.get_yticklabels()] == ["A (n = 5)", "B (n = 0)"]
    (box,) = ax.patches
    assert (box.get_x(), box.get_x() + box.get_width()) == (pytest.approx(200.0), pytest.approx(400.0))
    assert (box.get_y(), box.get_height()) == (pytest.approx(-0.275), pytest.approx(0.55))
    whiskers = sorted(round(float(x), 6) for line in ax.lines for x in line.get_xdata())
    assert whiskers[0] == pytest.approx(140.0) and whiskers[-1] == pytest.approx(460.0)
    assert any(list(np.round(line.get_xdata(), 6)) == [300.0, 300.0] for line in ax.lines)
    bottom, top = ax.get_ylim()
    assert bottom > top, "the first group is drawn at the top"


def test_a_long_group_label_with_no_reaction_time_does_not_widen_the_boxes():
    """A group whose label is long (a structured setting, written out) and holds no reaction time
    draws no box, so it does not widen the figure: the sample trees' pop-out once drew a no-data
    figure 25 inches wide."""
    trials = [SimTrial("correct", block_type="x" * 400)]
    figure = _run(_session(trials, [EyeTruth(1, None, (0.0, 0.0), (), 1.0)]), by=("block_type",)).figures[1]
    assert tuple(figure.figure.get_size_inches()) == (pytest.approx(4.8), pytest.approx(1.82))
    assert polish_problems(figure.figure) == []


def test_the_scatter_marks_disagreements_in_magenta_beside_the_identity_line():
    trials = [SimTrial("correct", rig_rt_s=0.20), SimTrial("correct"), SimTrial("correct", rig_rt_s=0.20),
              SimTrial("correct", rig_rt_s=0.30), SimTrial("correct", rig_rt_s=0.30)]
    task = _session(trials, [_saccade(1, 0.25), _saccade(2, 0.22), _saccade(4, 0.31), _saccade(5, 0.30)])
    (ax,) = _run(task).figures[2].figure.get_axes()
    agree, differ = ax.collections
    assert np.round(agree.get_offsets(), 6).tolist() == [[300.0, 310.0], [300.0, 300.0]]
    assert np.round(differ.get_offsets(), 6).tolist() == [[200.0, 250.0]]
    assert mcolors.to_hex(agree.get_facecolor()[0]).upper() == NAVY
    assert mcolors.to_hex(differ.get_facecolor()[0]).upper() == MAGENTA
    magenta = [artist for artist in (*ax.lines, *ax.collections)
               if MAGENTA in {mcolors.to_hex(color).upper() for color in mcolors.to_rgba_array(
                   artist.get_color() if artist in ax.lines else artist.get_facecolor())}]
    assert magenta == [differ], "magenta is the one accent"
    (identity,) = ax.lines
    assert list(identity.get_xdata()) == list(identity.get_ydata()) and identity.get_xdata()[0] == 0.0
    assert ax.get_xlim() == ax.get_ylim() and ax.get_aspect() == 1.0
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "Within 20 ms (n = 2)", "More than 20 ms apart (n = 1)", "Offline only: 1", "Rig only: 1", "Neither: 0"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Rig's reaction time (ms)", "Offline reaction time (ms)")


def test_the_scatter_says_when_there_is_nothing_to_compare():
    def said(task, **settings):
        (ax,) = _run(task, **settings).figures[2].figure.get_axes()
        return [text.get_text() for text in ax.texts]

    assert said(_rts([0.2], rig=[0.2]), rig_onset_code=None) == ["no rig onset code declared"]
    assert said(_rts([0.2, None], rig=[None, 0.2])) == ["no trial with both reaction times"]
    assert said(_rts([0.2], rig=[0.2])) == []


def test_the_block_imports_first_without_wl_xpreproc_or_matplotlib():
    code = ("import sys\nsys.modules['wl_xpreproc'] = sys.modules['wl_preproc'] = None\n"
            "import wl_xeval.reaction_times as b\nimport wl_xeval.blocks as r\n"
            "assert r.BLOCKS['reaction_times'] is b.ReactionTimes\n"
            "print(sorted(name for name, module in sys.modules.items()\n"
            "             if module is not None and name.split('.')[0] in ('wl_xpreproc', 'wl_preproc', 'matplotlib')))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
