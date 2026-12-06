"""Synthetic sessions and synthetic eye events, with known ground truth."""

from __future__ import annotations

import numpy as np
import pytest

from wl_xeval import sim
from wl_xeval.sim import EyeTruth, SimTrial


def _truths() -> list[EyeTruth]:
    return [EyeTruth(1, 0.18, (10.0, 0.0), (0.05,), 4.0),
            EyeTruth(2, 0.22, (0.0, -8.0), (), 5.0),
            EyeTruth(3, None, (0.0, 0.0), (0.1, 0.3), 6.0)]


def _session():
    return sim.synthetic_session([SimTrial("correct", go_s=0.5, rig_rt_s=0.2),
                                  SimTrial("error", block_type="Other", settings={"size": 4}, go_s=0.4),
                                  SimTrial("abort", go_s=None, fluid_ml=0.1, stepped=1, trial_kind="catch", run=2)])


def test_a_synthetic_session_lays_out_its_trials():
    view = _session()
    trials = view.trials.rows()
    assert [t["trial_id"] for t in trials] == [1, 2, 3]
    assert [t["outcome"] for t in trials] == ["correct", "error", "abort"]
    assert [t["rig_outcome"] for t in trials] == ["correct", "error", "abort"]
    assert [t["block_type"] for t in trials] == ["Main", "Other", "Main"]
    assert [t["run_number"] for t in trials] == [1, 1, 2]
    assert [t["stepped"] for t in trials] == [-1, -1, 1]
    assert [t["trial_kind"] for t in trials] == ["normal", "normal", "catch"]
    assert [t["fluid_ml"] for t in trials] == [0.0, 0.0, 0.1]
    assert [t["block_id"] for t in trials] == [1, 2, 3]
    assert all(a["stop_s"] < b["start_s"] for a, b in zip(trials, trials[1:]))
    assert view.runs.rows()[1]["run_number"] == 2 and view.tasks() == ["sim_task"]
    assert view.blocks.rows()[1]["block_type"] == "Other" and view.blocks.rows()[1]["n_trials"] == 1
    assert view.identity.source == "sim" and view.identity.synthetic == ("session",)
    assert view.identity.subject == "sim" and view.identity.demo is False
    part = view.for_task("sim_task")
    assert part.event_time(sim.GO_CODE) - part.trials["start_s"] == pytest.approx([0.5, 0.4, np.nan], nan_ok=True)
    assert part.event_time(sim.ONSET_CODE) - part.trials["start_s"] == pytest.approx([0.7, np.nan, np.nan],
                                                                                    nan_ok=True)
    assert list(part.setting("size")) == pytest.approx([np.nan, 4.0, np.nan], nan_ok=True)
    assert part.event_time(36)[2] <= part.trials["stop_s"][2]
    assert sim.synthetic_session([SimTrial("correct")], demo=True, subject="b").identity.demo is True


def test_synthetic_eye_puts_each_saccade_where_its_truth_says():
    view = sim.with_synthetic_eye(_session(), _truths())
    part = view.for_task("sim_task")
    go = part.event_time(sim.GO_CODE)
    saccades = view.eye.detections[("engbert_kliegl", "conjunction")]
    for truth, trial_go in zip(_truths()[:2], go[:2]):
        after = saccades.where((saccades["label"] == "saccade") & (saccades["start_s"] >= trial_go))
        assert after["start_s"][0] - trial_go == pytest.approx(truth.saccade_start_s, abs=1e-9)
        assert (after["end_x_deg"][0], after["end_y_deg"][0]) == truth.end_xy_deg
    first = saccades.where(saccades["label"] == "saccade").rows()
    assert len(first) == 2
    assert first[0]["end_eccentricity_deg"] == pytest.approx(10.0) and first[0]["end_polar_deg"] == pytest.approx(0)
    assert first[1]["direction_deg"] == pytest.approx(270.0) and first[1]["amplitude_deg"] == pytest.approx(8.0)
    micro = saccades.where(saccades["label"] == "microsaccade")
    start3 = part.trials["start_s"][2]  # trial 3 has no go: its truths count from its start
    np.testing.assert_allclose(micro["start_s"], [go[0] + 0.05, start3 + 0.1, start3 + 0.3])
    assert (micro["amplitude_deg"] < 1.0).all()
    assert view.identity.synthetic == ("session", "eye")


def test_synthetic_eye_is_seeded():
    one = sim.with_synthetic_eye(_session(), _truths(), seed=3)
    again = sim.with_synthetic_eye(_session(), _truths(), seed=3)
    other = sim.with_synthetic_eye(_session(), _truths(), seed=4)
    key = ("engbert_kliegl", "conjunction")
    assert one.eye.detections[key].rows() == again.eye.detections[key].rows()
    assert one.eye.detections[key].rows() != other.eye.detections[key].rows()


def test_synthetic_pupil_holds_its_value_through_each_trial_at_500_hz():
    view = sim.with_synthetic_eye(_session(), _truths(), detector="otero_millan", trace="left")
    assert list(view.eye.detections) == [("otero_millan", "left")]
    times, values = view.eye.pupil["left"]
    assert set(view.eye.pupil) == {"left", "right"}
    np.testing.assert_allclose(np.diff(times[:10]), 1 / 500)
    trials = view.trials.rows()
    for trial, truth in zip(trials, _truths()):
        inside = (times >= trial["start_s"]) & (times < trial["stop_s"])
        assert inside.sum() == pytest.approx((trial["stop_s"] - trial["start_s"]) * 500, abs=1)
        assert (values[inside] == truth.pupil).all()
    assert len(view.eye.validity["left"]) == 0 and view.eye.pupil_unit
    twice = sim.with_synthetic_eye(view, _truths())
    assert set(twice.eye.detections) == {("otero_millan", "left"), ("engbert_kliegl", "conjunction")}
    assert twice.identity.synthetic == ("session", "eye")
    with pytest.raises(KeyError, match="99"):
        sim.with_synthetic_eye(view, [EyeTruth(99, 0.2, (1.0, 1.0), (), 1.0)])


def test_a_synthetic_trial_carries_its_array_columns():
    view = sim.synthetic_session([SimTrial("correct", target_place=2, target_direction_deg=90.0,
                                           target_eccentricity_deg=8.0, set_size=6), SimTrial("abort")])
    rows = view.trials.rows()
    assert [row["trial_number"] for row in rows] == [row["trial_id"] for row in rows] == [1, 2]
    assert [(row["target_place"], row["target_direction_deg"], row["target_eccentricity_deg"], row["set_size"])
            for row in rows] == [(2, 90.0, 8.0, 6), (None, None, None, None)]


def test_a_synthetic_trial_names_its_condition():
    view = sim.synthetic_session([SimTrial("correct", condition="alone", settings={"size": 1}),
                                  SimTrial("correct", condition="crowd", settings={"size": 2}),
                                  SimTrial("abort")])
    assert list(view.trials["condition"]) == ["alone", "crowd", "sim"]
    assert view.conditions == {"alone": {"size": 1}, "crowd": {"size": 2}, "sim": {}}
