"""The `eye_dynamics` block: microsaccades and the pupil in declared epochs, by trial type, read
from wl-preproc's offline detections, pupil series and validity mask.

The sessions are synthetic, with synthetic eye events whose truth is exact (`sim.EyeTruth`, every
start time the truth's), and wl-xcon's fixture sessions with synthetic eye events laid on them.
Each figure the block draws is held to `figures.polish_problems` and shows no underscore.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.text import Text
from pydantic import ValidationError

from wl_xeval import blocks, preproc, runner, sim
from wl_xeval.eye_dynamics import BAND_OPACITY, CI_Z, COURSE_BIN_S, EyeDynamics
from wl_xeval.figures import MAGENTA, NAVY, SERIES_ON_PAPER, polish_problems
from wl_xeval.past import Past
from wl_xeval.report import dump
from wl_xeval.sim import DETECTION_COLUMNS, GO_CODE, TRIAL_START, VALIDITY_COLUMNS, EyeTruth, SimTrial
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())

#: One epoch: the half second after the go.
AFTER_GO = {"after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.5}}
#: A baseline before the go and an epoch after it.
TWO = {"fixation": {"align_code": GO_CODE, "start_s": -0.4, "stop_s": 0.0},
       "after_go": {"align_code": GO_CODE, "start_s": 0.1, "stop_s": 0.4}}


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _run(task, **settings):
    return EyeDynamics().run(task, EyeDynamics.Settings(**{"epochs": AFTER_GO, **settings}), Past.empty())


def _micro(trial_id, times, pupil=1.0):
    return EyeTruth(trial_id, None, (0.0, 0.0), tuple(times), pupil)


def _session(trials, truths, **eye):
    return _slice(sim.with_synthetic_eye(sim.synthetic_session(trials), truths, **eye))


def _replace_eye(task, **changes):
    eye = dataclasses.replace(task.session.eye, **changes)
    return dataclasses.replace(task, session=dataclasses.replace(task.session, eye=eye))


def _validity(rows):
    return Table.from_rows([dict(zip(VALIDITY_COLUMNS, row, strict=True)) for row in rows], columns=VALIDITY_COLUMNS)


def _with_pupil(task, value, eyes=("left", "right")):
    """`task` with each eye's pupil `value(eye, times)` at the synthetic series' own times."""
    times = task.session.eye.pupil["left"][0]
    return _replace_eye(task, pupil={eye: (times.copy(), np.asarray(value(eye, times), dtype=float)) for eye in eyes})


def _go(task):
    return task.event_time(GO_CODE)


def _row(table, **match):
    (row,) = [row for row in table.rows() if all(row[key] == value for key, value in match.items())]
    return row


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["eye_dynamics"] is EyeDynamics
    assert blocks.block_problems(EyeDynamics) == []
    # The pupil is not a need: without it the block still counts microsaccades (the brief's
    # `test_no_pupil_skips_only_the_pupil_metrics`), so the runner must not skip it whole.
    assert (EyeDynamics.name, EyeDynamics.version, EyeDynamics.needs) == (
        "eye_dynamics", 1, frozenset({"trials", "events", "eye_events"}))
    defaults = EyeDynamics.Settings(epochs=AFTER_GO)
    assert defaults.model_dump() == {
        "epochs": {"after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.5}}, "detector": "engbert_kliegl",
        "trace": "conjunction", "micro_labels": ("microsaccade",), "by": ("trial_kind", "outcome"),
        "pupil_baseline": None, "pupil_eye": "both"}
    fields = EyeDynamics.Settings.model_fields
    assert [name for name, field in fields.items() if "builder's default" not in (field.description or "")] == [
        "epochs"]
    assert "[@engbert2003microsaccades]" in fields["detector"].description
    assert "[@engbert2003microsaccades; @hafed2009neural]" in fields["micro_labels"].description
    assert {key: (metric.unit, metric.flaggable, metric.count) for key, metric in EyeDynamics.metrics.items()} == {
        "microsaccade_rate_hz": ("Hz", True, "n_epoch_trials"), "n_epoch_trials": ("trials", False, None),
        "microsaccade_amplitude_deg": ("deg", True, "n_microsaccades"),
        "n_microsaccades": ("microsaccades", False, None),
        "pupil_baseline": ("the file's pupil unit", True, "n_baseline_trials"),
        "n_baseline_trials": ("trials", False, None),
        "pupil_change": ("the file's pupil unit", True, "n_change_trials"),
        "n_change_trials": ("trials", False, None),
        "blink_rate_hz": ("Hz", True, None)}


def test_the_epochs_are_required_and_the_settings_are_bounded():
    with pytest.raises(ValidationError):
        EyeDynamics.Settings()
    for bad in ({"epochs": {}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": 0.5, "stop_s": 0.5}}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": 0.5, "stop_s": 0.1}}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": float("inf")}}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": float("nan"), "stop_s": 0.5}}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": float("-inf"), "stop_s": 0.5}}},
                {"epochs": {"after_go": {"align_code": -1, "start_s": 0.0, "stop_s": 0.5}}},
                {"epochs": {"after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.5, "extra": 1}}},
                {"epochs": {"After go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.5}}},
                {"pupil_baseline": "fixation"}, {"pupil_eye": "cyclops"}, {"micro_labels": ()}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            EyeDynamics.Settings(**{"epochs": AFTER_GO, **bad})
    assert EyeDynamics.Settings(epochs=TWO, pupil_baseline="fixation").pupil_baseline == "fixation"
    assert list(EyeDynamics.Settings(epochs=TWO).epochs) == ["fixation", "after_go"]
    assert EyeDynamics.Settings(epochs=AFTER_GO, pupil_eye="left").pupil_eye == "left"


def test_rate_counts_microsaccades_in_the_epoch():
    task = _session([SimTrial("correct")] * 10, [_micro(k, (0.1, 0.3, 0.7)) for k in range(1, 11)])
    result = _run(task)
    assert result.metrics["microsaccade_rate_hz"] == pytest.approx(4.0)
    assert result.metrics["n_epoch_trials"] == 10
    assert result.metrics["n_microsaccades"] == 20
    detections = task.session.eye.detections[("engbert_kliegl", "conjunction")]
    go = _go(task)
    starts = np.asarray(detections["start_s"], dtype=float)
    inside = np.zeros(len(starts), dtype=bool)
    for time_s in go:
        inside |= (starts >= time_s) & (starts < time_s + 0.5)
    expected = float(np.median(np.asarray(detections["amplitude_deg"], dtype=float)[inside]))
    assert result.metrics["microsaccade_amplitude_deg"] == pytest.approx(expected)
    row = _row(result.tables["rates_by_group"], epoch="after_go")
    assert (row["trial_kind"], row["outcome"], row["n_trials"], row["n_epoch_trials"], row["no_code"],
            row["eye_lost"], row["n_microsaccades"]) == ("normal", "correct", 10, 10, 0, 0, 20)
    assert row["rate_hz"] == pytest.approx(4.0)
    assert row["amplitude_median_deg"] == pytest.approx(expected)


def test_the_epoch_is_start_inclusive_and_stop_exclusive():
    task = _session([SimTrial("correct")], [_micro(1, (0.0, 0.25, 0.5))])
    assert _run(task).metrics["n_microsaccades"] == 2
    before = {"before": {"align_code": GO_CODE, "start_s": -0.3, "stop_s": 0.0}}
    task = _session([SimTrial("correct")], [_micro(1, (-0.3, -0.1, 0.0))])
    result = _run(task, epochs=before)
    assert (result.metrics["n_microsaccades"], result.metrics["microsaccade_rate_hz"]) == (2, pytest.approx(2 / 0.3))


def test_only_the_micro_labels_from_the_declared_detector_count():
    task = _session([SimTrial("correct")], [EyeTruth(1, 0.2, (8.0, 0.0), (0.1,), 1.0)])
    assert _run(task).metrics["n_microsaccades"] == 1
    assert _run(task, micro_labels=("saccade",)).metrics["n_microsaccades"] == 1
    assert _run(task, micro_labels=("saccade", "microsaccade")).metrics["n_microsaccades"] == 2
    assert _run(task, micro_labels=("drift",)).metrics["n_microsaccades"] == 0
    assert _run(task, micro_labels=("drift",)).metrics["microsaccade_rate_hz"] == 0.0
    assert _run(task, micro_labels=("drift",)).metrics["microsaccade_amplitude_deg"] is None
    # A microsaccade whose size was not measured is counted but has no size.
    go = float(_go(task)[0])
    unsized = {column: None for column in DETECTION_COLUMNS} | {"start_s": go + 0.3, "label": "microsaccade"}
    detections = task.session.eye.detections[("engbert_kliegl", "conjunction")]
    sized = float(detections["amplitude_deg"][list(detections["label"]).index("microsaccade")])
    task = _replace_eye(task, detections={("engbert_kliegl", "conjunction"): Table.from_rows(
        sorted(detections.rows() + [unsized], key=lambda row: row["start_s"]), columns=DETECTION_COLUMNS)})
    result = _run(task)
    assert (result.metrics["n_microsaccades"], result.metrics["microsaccade_amplitude_deg"]) == (2, sized)
    assert result.tables["rates_by_group"].rows()[0]["amplitude_median_deg"] == sized


def test_a_trial_without_its_align_code_is_left_out_and_counted():
    trials = [SimTrial("correct"), SimTrial("correct", go_s=None), SimTrial("correct"), SimTrial("correct")]
    task = _session(trials, [_micro(k, (0.1, 0.2)) for k in range(1, 5)])
    result = _run(task)
    assert result.metrics["n_epoch_trials"] == 3
    assert result.metrics["n_microsaccades"] == 6
    assert result.metrics["microsaccade_rate_hz"] == pytest.approx(6 / (3 * 0.5))
    row = _row(result.tables["rates_by_group"], epoch="after_go")
    assert (row["n_trials"], row["n_epoch_trials"], row["no_code"], row["eye_lost"]) == (4, 3, 1, 0)
    assert "after_go: 1 trial has no code 4139, so it is left out of the epoch" in result.notes
    mixed = _session([SimTrial("correct"), SimTrial("abort", go_s=None)], [_micro(1, (0.1,)), _micro(2, ())])
    rows = _run(mixed, by=("outcome",)).tables["rates_by_group"].rows()
    assert [(row["outcome"], row["n_trials"], row["no_code"], row["n_epoch_trials"]) for row in rows] == [
        ("abort", 1, 1, 0), ("correct", 1, 0, 1)]
    none = _run(_session([SimTrial("correct", go_s=None)] * 2, [_micro(1, (0.1,))]))
    assert (none.metrics["n_epoch_trials"], none.metrics["microsaccade_rate_hz"],
            none.metrics["microsaccade_amplitude_deg"]) == (0, None, None)
    assert "after_go: 2 trials have no code 4139, so they are left out of the epoch" in none.notes


def test_the_first_code_in_the_trial_aligns_it():
    task = _session([SimTrial("correct")], [_micro(1, (0.1, 0.2, 0.6))])
    go = float(_go(task)[0])
    events = task.events.rows() + [{"time_s": go + 0.5, "code": GO_CODE, "trial_id": 1}]
    task = dataclasses.replace(task, events=Table.from_rows(sorted(events, key=lambda row: row["time_s"])))
    assert _run(task).metrics["n_microsaccades"] == 2


def test_an_epoch_with_the_eye_lost_is_left_out_and_counted():
    task = _session([SimTrial("correct")] * 3, [_micro(k, (0.1, 0.2)) for k in range(1, 4)])
    go = _go(task)
    lost = _replace_eye(task, validity={"left": _validity([(go[1] + 0.45, go[1] + 0.6, "lost")]),
                                        "right": _validity([(go[2] - 0.2, go[2] - 0.01, "blink"),
                                                            (go[2] + 0.5, go[2] + 0.6, "blink")])})
    result = _run(lost)
    assert (result.metrics["n_epoch_trials"], result.metrics["n_microsaccades"]) == (2, 4)
    row = _row(result.tables["rates_by_group"], epoch="after_go")
    assert (row["n_epoch_trials"], row["eye_lost"], row["no_code"]) == (2, 1, 0)
    # A stretch ending just after the epoch starts hides it; one ending just before does not.
    edge = _replace_eye(task, validity={"left": _validity([(go[0] - 0.3, go[0] + 0.01, "blink"),
                                                           (go[1] - 0.3, go[1] - 0.01, "blink")])})
    assert _run(edge).metrics["n_epoch_trials"] == 2
    assert "after_go: the eye was not seen through it in 1 trial, so it is left out of the epoch" in result.notes
    # The left trace reads the left eye alone, so a stretch only on the right eye does not touch it;
    # the both-eyes trace reads both.
    detections = task.session.eye.detections
    right = _replace_eye(task, validity={"right": _validity([(go[0] + 0.1, go[0] + 0.2, "invalid")])},
                         detections={**detections, ("engbert_kliegl", "left"): detections[
                             ("engbert_kliegl", "conjunction")]})
    assert _run(right, trace="left").metrics["n_epoch_trials"] == 3
    assert _run(right).metrics["n_epoch_trials"] == 2


def test_rates_by_group_and_epoch():
    trials = [SimTrial("correct"), SimTrial("correct"), SimTrial("abort"), SimTrial("correct", trial_kind="catch")]
    truths = [_micro(1, (-0.3, 0.1)), _micro(2, (0.1, 0.2, 0.3)), _micro(3, (-0.2,)), _micro(4, ())]
    result = _run(_session(trials, truths), epochs=TWO)
    rows = result.tables["rates_by_group"].rows()
    assert [(row["trial_kind"], row["outcome"], row["epoch"]) for row in rows] == [
        ("catch", "correct", "fixation"), ("catch", "correct", "after_go"),
        ("normal", "abort", "fixation"), ("normal", "abort", "after_go"),
        ("normal", "correct", "fixation"), ("normal", "correct", "after_go")]
    assert [row["n_microsaccades"] for row in rows] == [0, 0, 1, 0, 1, 4]
    assert [row["rate_hz"] for row in rows] == pytest.approx([0.0, 0.0, 1 / 0.4, 0.0, 1 / 0.8, 4 / 0.6])
    assert [row["amplitude_median_deg"] is None for row in rows] == [True, True, False, True, False, False]
    # The metrics read the first epoch alone.
    assert result.metrics["microsaccade_rate_hz"] == pytest.approx(2 / (4 * 0.4))
    assert result.metrics["n_epoch_trials"] == 4
    by_outcome = _run(_session(trials, truths), epochs=TWO, by=("outcome",))
    assert by_outcome.tables["rates_by_group"].columns[:3] == ("outcome", "group_label", "epoch")
    whole = _run(_session(trials, truths), by=())
    assert [(row["epoch"], row["n_trials"]) for row in whole.tables["rates_by_group"].rows()] == [("after_go", 4)]


def test_a_by_key_may_be_a_setting_and_a_missing_one_is_named():
    trials = [SimTrial("correct", settings={"odd_color": color}) for color in ("red", "green", "red")]
    result = _run(_session(trials, [_micro(k, (0.1,)) for k in range(1, 4)]), by=("odd_color", "no_such_key"))
    assert [(row["setting_odd_color"], row["n_trials"]) for row in result.tables["rates_by_group"].rows()] == [
        ("green", 1), ("red", 2)]
    assert "by: the trials have no column or setting 'no_such_key', so it is left out of the groups" in result.notes


def test_a_whole_numbered_key_is_written_whole():
    trials = [SimTrial("correct", set_size=size) for size in (4, 8, None)]
    result = _run(_session(trials, [_micro(k, (0.1,)) for k in range(1, 4)]), by=("set_size",))
    assert [row["set_size"] for row in result.tables["rates_by_group"].rows()] == [4, 8, None]
    text = dump_table(result.tables["rates_by_group"])
    assert '"set_size":4,' in text and '"set_size":4.0' not in text


def dump_table(table):
    return json.dumps(table.rows(), separators=(",", ":"))


def test_another_detector_is_used_when_declared():
    view = sim.with_synthetic_eye(sim.synthetic_session([SimTrial("correct")]), [_micro(1, (0.1,))],
                                  detector="otero_millan")
    with pytest.raises(blocks.Skip) as skipped:
        _run(_slice(view))
    assert str(skipped.value) == ("no detections from engbert_kliegl on conjunction; this file has: "
                                  "otero_millan/conjunction")
    assert _run(_slice(view), detector="otero_millan").metrics["n_microsaccades"] == 1


def test_no_eye_events_skip_with_reason():
    task = _slice(sim.synthetic_session([SimTrial("correct")]))
    entry, numbers, figures = runner.run_block(EyeDynamics, task, {"epochs": AFTER_GO}, Past.empty())
    assert (entry.status, entry.reason, numbers, figures) == ("skipped", "no eye data in this file", None, ())


# --- The pupil ---------------------------------------------------------------------------------------------------

def _stepped_pupil(task, baselines, changes, *, offset=None, after=0.05):
    """Each trial's pupil at its baseline before `after` s past its go and baseline plus its change
    from then; the right eye `offset` above the left, when given."""
    go = _go(task)
    stops = np.asarray(task.trials["stop_s"], dtype=float)
    starts = np.asarray(task.trials["start_s"], dtype=float)

    def value(eye, times):
        out = np.full(len(times), np.nan)
        for row in range(len(go)):
            inside = (times >= starts[row]) & (times < stops[row])
            out[inside] = baselines[row] + np.where(times[inside] >= go[row] + after, changes[row], 0.0)
        return out + (offset if offset is not None and eye == "right" else 0.0)

    return _with_pupil(task, value)


def test_pupil_change_is_epoch_minus_baseline():
    task = _session([SimTrial("correct")] * 5, [_micro(k, ()) for k in range(1, 6)])
    baselines, changes = [3.0, 4.0, 5.0, 6.0, 17.0], [0.5, 1.0, 1.5, 2.0, 9.0]
    task = _stepped_pupil(task, baselines, changes)
    result = _run(task, epochs=TWO, pupil_baseline="fixation")
    assert result.metrics["pupil_baseline"] == pytest.approx(5.0)
    assert result.metrics["pupil_change"] == pytest.approx(1.5)
    assert (result.metrics["n_baseline_trials"], result.metrics["n_change_trials"]) == (5, 5)
    rows = result.tables["pupil_by_group"].rows()
    assert [(row["epoch"], row["n"], row["n_change"]) for row in rows] == [("fixation", 5, 0), ("after_go", 5, 5)]
    assert rows[0]["median_pupil"] == pytest.approx(5.0) and rows[0]["median_change"] is None
    assert rows[1]["median_pupil"] == pytest.approx(6.5) and rows[1]["median_change"] == pytest.approx(1.5)
    # The medians, not the means: the last trial's baseline and change are far above the rest.
    assert rows[0]["median_pupil"] == pytest.approx(5.0)
    assert "the pupil is in synthetic arbitrary units, the file's unit" in result.notes


def test_the_change_is_in_the_first_epoch_that_is_not_the_baseline():
    task = _stepped_pupil(_session([SimTrial("correct")] * 3, [_micro(k, ()) for k in range(1, 4)]),
                          [1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    epochs = {"after_go": TWO["after_go"], "fixation": TWO["fixation"],
              "late": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.04}}
    result = _run(task, epochs=epochs, pupil_baseline="fixation")
    assert (result.metrics["pupil_baseline"], result.metrics["pupil_change"]) == (1.0, 2.0)
    later = _run(task, epochs={"fixation": TWO["fixation"], "late": epochs["late"], "after_go": TWO["after_go"]},
                 pupil_baseline="fixation")
    assert later.metrics["pupil_change"] == pytest.approx(0.0)
    alone = _run(task, epochs={"fixation": TWO["fixation"]}, pupil_baseline="fixation")
    assert (alone.metrics["pupil_baseline"], alone.metrics["pupil_change"], alone.metrics["n_change_trials"]) == (
        1.0, None, 0)
    assert "pupil: no epoch but the baseline is declared, so there is no change" in alone.notes


def test_without_a_baseline_there_is_no_baseline_or_change_but_the_epochs_have_their_pupil():
    task = _stepped_pupil(_session([SimTrial("correct")] * 3, [_micro(k, ()) for k in range(1, 4)]),
                          [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    result = _run(task, epochs=TWO)
    assert (result.metrics["pupil_baseline"], result.metrics["pupil_change"]) == (None, None)
    assert (result.metrics["n_baseline_trials"], result.metrics["n_change_trials"]) == (0, 0)
    assert "pupil_baseline is not declared, so there is no pupil baseline or change" in result.notes
    rows = result.tables["pupil_by_group"].rows()
    assert [row["median_pupil"] for row in rows] == pytest.approx([2.0, 3.0])
    assert [row["median_change"] for row in rows] == [None, None]


def test_pupil_samples_the_mask_marked_are_left_out():
    task = _session([SimTrial("correct")] * 2, [_micro(k, ()) for k in range(1, 3)])
    go = _go(task)

    def value(eye, times):
        out = np.full(len(times), 4.0)
        out[(times >= go[0] + 0.2) & (times < go[0] + 0.3)] = 0.0   # a blink's dip, under the mask
        out[(times >= go[1] + 0.1) & (times < go[1] + 0.4)] = np.nan  # nothing recorded
        return out

    task = _with_pupil(task, value)
    marked = _replace_eye(task, validity={eye: _validity([(go[0] + 0.2, go[0] + 0.3, label)])
                                          for eye, label in (("left", "blink"), ("right", "invalid"))})
    result = _run(marked, epochs=TWO, pupil_baseline="fixation")
    assert result.metrics["pupil_change"] == pytest.approx(0.0)
    assert result.metrics["n_change_trials"] == 1
    assert _row(result.tables["pupil_by_group"], epoch="after_go")["n"] == 1
    unmarked = _run(task, epochs=TWO, pupil_baseline="fixation")
    # A third of the epoch's samples at 0, give or take the one sample its edges fall on.
    assert unmarked.metrics["pupil_change"] == pytest.approx(4.0 * 0.2 / 0.3 - 4.0, abs=0.05)
    # Each eye's own mask: a dip in the right eye alone, marked on the right eye alone.
    def right_dip(eye, times):
        out = np.full(len(times), 4.0)
        if eye == "right":
            out[(times >= go[0] + 0.2) & (times < go[0] + 0.3)] = 0.0
        return out

    own = _replace_eye(_with_pupil(task, right_dip),
                       validity={"left": _validity([]), "right": _validity([(go[0] + 0.2, go[0] + 0.3, "blink")])})
    assert _run(own, epochs=TWO, pupil_baseline="fixation").metrics["pupil_change"] == pytest.approx(0.0)
    lost = _replace_eye(task, validity={eye: _validity([(go[0] + 0.2, go[0] + 0.3, "lost")])
                                        for eye in ("left", "right")})
    assert _run(lost, epochs=TWO, pupil_baseline="fixation").metrics["pupil_change"] == pytest.approx(0.0)


def test_both_eyes_are_averaged_and_one_eye_may_be_chosen():
    task = _stepped_pupil(_session([SimTrial("correct")] * 3, [_micro(k, ()) for k in range(1, 4)]),
                          [2.0, 2.0, 2.0], [1.0, 1.0, 1.0], offset=2.0)
    assert _run(task, epochs=TWO, pupil_baseline="fixation").metrics["pupil_baseline"] == pytest.approx(3.0)
    assert _run(task, epochs=TWO, pupil_baseline="fixation", pupil_eye="left").metrics[
        "pupil_baseline"] == pytest.approx(2.0)
    assert _run(task, epochs=TWO, pupil_baseline="fixation", pupil_eye="right").metrics[
        "pupil_baseline"] == pytest.approx(4.0)
    left_only = _replace_eye(task, pupil={"left": task.session.eye.pupil["left"]})
    assert _run(left_only, epochs=TWO, pupil_baseline="fixation").metrics["pupil_baseline"] == pytest.approx(2.0)
    result = _run(left_only, epochs=TWO, pupil_baseline="fixation", pupil_eye="right")
    assert (result.metrics["pupil_baseline"], result.metrics["pupil_change"]) == (None, None)
    assert "no pupil series for the right eye in this file" in result.notes


def test_an_eye_without_a_baseline_sample_has_no_part_in_the_change():
    task = _stepped_pupil(_session([SimTrial("correct")], [_micro(1, ())]), [2.0], [1.0], offset=2.0)
    go = float(_go(task)[0])
    right_times, right_values = task.session.eye.pupil["right"]
    gone = right_values.copy()
    gone[(right_times >= go - 0.4) & (right_times < go)] = np.nan
    task = _replace_eye(task, pupil={"left": task.session.eye.pupil["left"], "right": (right_times, gone)})
    result = _run(task, epochs=TWO, pupil_baseline="fixation")
    # The baseline is the left eye's; the change is each eye's own epoch less its own baseline,
    # so the right eye, 2 above the left, does not enter it through the epoch alone.
    assert result.metrics["pupil_baseline"] == pytest.approx(2.0)
    assert result.metrics["pupil_change"] == pytest.approx(1.0)
    assert _row(result.tables["pupil_by_group"], epoch="after_go")["median_pupil"] == pytest.approx(4.0)


def test_no_pupil_skips_only_the_pupil_metrics():
    task = _session([SimTrial("correct")] * 10, [_micro(k, (0.1, 0.3, 0.7)) for k in range(1, 11)])
    task = _replace_eye(task, pupil={})
    result = _run(task, epochs={**AFTER_GO, "fixation": TWO["fixation"]}, pupil_baseline="fixation")
    assert {key: result.metrics[key] for key in ("pupil_baseline", "pupil_change")} == {
        "pupil_baseline": None, "pupil_change": None}
    assert (result.metrics["n_baseline_trials"], result.metrics["n_change_trials"]) == (0, 0)
    assert "no pupil series in this file" in result.notes
    assert result.metrics["microsaccade_rate_hz"] == pytest.approx(4.0)
    assert len(result.tables["pupil_by_group"]) == 0
    entry, numbers, figures = runner.run_block(EyeDynamics, task, {"epochs": AFTER_GO}, Past.empty())
    assert entry.status == "ran", entry.reason
    assert numbers.metrics["microsaccade_rate_hz"] == pytest.approx(4.0)
    assert numbers.metrics["pupil_baseline"] is None
    assert "no pupil series in this file" in numbers.notes


def test_unsorted_pupil_times_are_read_in_time_order():
    task = _stepped_pupil(_session([SimTrial("correct")] * 2, [_micro(k, ()) for k in range(1, 3)]),
                          [2.0, 3.0], [1.0, 1.0])
    times, values = task.session.eye.pupil["left"]
    order = np.random.default_rng(0).permutation(len(times))
    shuffled = _replace_eye(task, pupil={eye: (times[order], values[order]) for eye in ("left", "right")})
    first = _run(task, epochs=TWO, pupil_baseline="fixation").metrics
    assert _run(shuffled, epochs=TWO, pupil_baseline="fixation").metrics == first


# --- Blinks ------------------------------------------------------------------------------------------------------

def test_blink_rate_counts_blinks_per_second_of_the_task_s_runs():
    trials = [SimTrial("correct", run=1)] * 3 + [SimTrial("correct", run=2)] * 2
    task = _session(trials, [_micro(k, ()) for k in range(1, 6)])
    runs = task.session.runs
    run_time = float(np.sum(np.asarray(runs["stop_s"]) - np.asarray(runs["start_s"])))
    (start_1, start_2), (stop_1, stop_2) = runs["start_s"], runs["stop_s"]
    validity = {"left": _validity([(start_1 + 1.0, start_1 + 1.1, "blink"), (start_2 + 0.5, start_2 + 0.6, "blink"),
                                   (start_1 + 2.0, start_1 + 2.2, "lost"), (stop_2 + 1.0, stop_2 + 1.1, "blink")]),
                "right": _validity([(start_1 + 1.05, start_1 + 1.15, "blink"), (stop_1 + 0.5, stop_1 + 0.6, "blink")])}
    task = _replace_eye(task, validity=validity)
    # Left: two blinks in the runs (one after the last run is not); right: one, overlapping the
    # left's first, and one between the runs. Both eyes together: two.
    assert _run(task).metrics["blink_rate_hz"] == pytest.approx(2 / run_time)
    assert _run(task, pupil_eye="left").metrics["blink_rate_hz"] == pytest.approx(2 / run_time)
    assert _run(task, pupil_eye="right").metrics["blink_rate_hz"] == pytest.approx(1 / run_time)
    assert _run(_replace_eye(task, validity={})).metrics["blink_rate_hz"] is None
    assert "no validity mask for the eyes read in this file, so blinks are not counted" in _run(
        _replace_eye(task, validity={})).notes
    assert _run(_replace_eye(task, validity={"left": validity["left"]}), pupil_eye="right").metrics[
        "blink_rate_hz"] is None


def test_blinks_touching_end_to_end_are_one_and_only_the_task_s_runs_count():
    # Run 2, marked bad, is longer than run 1, so counting it would change the rate.
    trials = [SimTrial("correct", run=1)] * 2 + [SimTrial("correct", run=2)] * 3
    view = sim.with_synthetic_eye(sim.synthetic_session(trials, marked_bad_runs=(2,)),
                                  [_micro(k, ()) for k in range(1, 6)])
    task = _slice(view)
    (start_1, start_2), (stop_1, _) = view.runs["start_s"], view.runs["stop_s"]
    validity = {"left": _validity([(start_1 + 1.0, start_1 + 1.1, "blink"), (start_2 + 0.5, start_2 + 0.6, "blink")]),
                "right": _validity([(start_1 + 1.1, start_1 + 1.2, "blink")])}
    task = _replace_eye(task, validity=validity)
    assert _run(task).metrics["blink_rate_hz"] == pytest.approx(1 / (stop_1 - start_1))
    # A stretch inside another is part of it, and the one after them both, apart, another.
    nested = {"left": _validity([(start_1 + 1.0, start_1 + 1.5, "blink"), (start_1 + 2.0, start_1 + 2.1, "blink")]),
              "right": _validity([(start_1 + 1.1, start_1 + 1.2, "blink"), (start_1 + 1.3, start_1 + 1.4, "blink")])}
    assert _run(_replace_eye(task, validity=nested)).metrics["blink_rate_hz"] == pytest.approx(
        2 / (stop_1 - start_1))


def test_an_untimed_run_gives_no_blink_rate():
    task = _session([SimTrial("correct")], [_micro(1, ())])
    runs = task.session.runs
    untimed = Table({**{name: runs[name] for name in runs.columns}, "stop_s": [None]})
    task = dataclasses.replace(task, session=dataclasses.replace(task.session, runs=untimed))
    result = _run(task)
    assert result.metrics["blink_rate_hz"] is None
    assert "run 1 has no start or stop time, so there is no blink rate" in result.notes
    two = _session([SimTrial("correct", run=1), SimTrial("correct", run=2)], [_micro(k, ()) for k in (1, 2)])
    runs = two.session.runs
    two = dataclasses.replace(two, session=dataclasses.replace(two.session, runs=Table(
        {**{name: runs[name] for name in runs.columns}, "start_s": [None, None]})))
    assert "runs 1, 2 have no start or stop time, so there is no blink rate" in _run(two).notes


# --- The report --------------------------------------------------------------------------------------------------

def test_an_empty_slice_gives_missing_numbers():
    task = _session([SimTrial("correct")], [_micro(1, (0.1,))])
    nothing = dataclasses.replace(task, trials=task.trials.where([False]))
    result = _run(nothing, epochs=TWO, pupil_baseline="fixation")
    assert result.metrics == {"microsaccade_rate_hz": None, "n_epoch_trials": 0, "microsaccade_amplitude_deg": None,
                              "n_microsaccades": 0, "pupil_baseline": None, "n_baseline_trials": 0,
                              "pupil_change": None, "n_change_trials": 0,
                              "blink_rate_hz": result.metrics["blink_rate_hz"]}
    assert result.tables["rates_by_group"].rows() == [] and result.tables["pupil_by_group"].rows() == []
    assert [polish_problems(figure.figure) for figure in result.figures] == [[], [], []]


def test_it_runs_through_the_runner_and_writes_strict_json():
    task = _stepped_pupil(_session([SimTrial("correct"), SimTrial("correct", go_s=None)],
                                   [_micro(1, (0.1,)), _micro(2, ())]), [2.0, 2.0], [1.0, 1.0])
    entry, numbers, figures = runner.run_block(
        EyeDynamics, task, {"epochs": TWO, "pupil_baseline": "fixation"}, Past.empty())
    assert entry.status == "ran", entry.reason
    assert [figure.name for figure in figures] == ["microsaccade_rate", "main_sequence", "pupil_time_course"]
    text = dump(numbers).decode()
    assert "NaN" not in text and "Infinity" not in text
    loaded = json.loads(text)
    assert loaded["units"]["microsaccade_rate_hz"] == "Hz"
    assert loaded["settings"]["epochs"]["fixation"] == {"align_code": GO_CODE, "start_s": -0.4, "stop_s": 0.0}
    assert {row["epoch"] for row in loaded["tables"]["rates_by_group"]} == {"fixation", "after_go"}


def test_the_block_imports_first_without_wl_xpreproc_or_matplotlib():
    code = ("import sys\nsys.modules['wl_xpreproc'] = sys.modules['wl_preproc'] = None\n"
            "import wl_xeval.eye_dynamics as b\nimport wl_xeval.blocks as r\n"
            "assert r.BLOCKS['eye_dynamics'] is b.EyeDynamics\n"
            "print(sorted(name for name, module in sys.modules.items()\n"
            "             if module is not None and name.split('.')[0] in ('wl_xpreproc', 'wl_preproc', 'matplotlib')))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# --- The figures -------------------------------------------------------------------------------------------------

def _eye_on(view, seed=0):
    """`view` with synthetic eye events in each trial: microsaccades around its start, a saccade
    in most, a pupil a little different in each, and a blink in some."""
    rng = np.random.default_rng(seed)
    truths = []
    for row, trial_id in enumerate(view.trials["trial_id"]):
        micro = tuple(sorted(float(t) for t in rng.uniform(-0.4, 0.6, size=int(rng.integers(0, 4)))))
        saccade = None if row % 5 == 4 else float(rng.uniform(0.15, 0.3))
        truths.append(EyeTruth(int(trial_id), saccade, (float(rng.uniform(4, 12)), 0.0), micro,
                               float(rng.uniform(3.0, 5.0))))
    view = sim.with_synthetic_eye(view, truths)
    starts = np.asarray(view.trials["start_s"], dtype=float)
    blinks = [(start + 0.05, start + 0.15, "blink") for start in starts[::4] if np.isfinite(start)]
    eye = dataclasses.replace(view.eye, validity={"left": _validity(blinks), "right": _validity(blinks)})
    return dataclasses.replace(view, eye=eye)


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


#: The fixtures' epochs: the trial's start and the go, which a fuzzed session never strobes.
FIXTURE_EPOCHS = {"start": {"align_code": TRIAL_START, "start_s": -0.2, "stop_s": 0.3},
                  "after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.2}}


def _shaped(n, seed=1, groups=("normal", "catch")):
    """A long synthetic session: microsaccades more often before the go than after, the pupil
    dilating after it, a blink now and then."""
    rng = np.random.default_rng(seed)
    outcomes = ("correct", "correct", "correct", "fixation_break", "no_response")
    trials = [SimTrial(outcomes[k % 5], trial_kind=groups[k % len(groups)]) for k in range(n)]
    truths = [EyeTruth(k, float(rng.uniform(0.15, 0.3)), (8.0, 0.0),
                       tuple(sorted(float(t) for t in np.concatenate([rng.uniform(-0.45, 0.0, rng.poisson(1.0)),
                                                                      rng.uniform(0.0, 0.5, rng.poisson(0.3))]))),
                       4.0) for k in range(1, n + 1)]
    task = _session(trials, truths)
    go = _go(task)
    starts = np.asarray(task.trials["start_s"], dtype=float)
    stops = np.asarray(task.trials["stop_s"], dtype=float)

    def value(eye, times):
        out = np.full(len(times), np.nan)
        for row in range(len(go)):
            inside = (times >= starts[row]) & (times < stops[row])
            after = np.clip(times[inside] - go[row], 0.0, None)
            out[inside] = 4.0 + 0.2 * (row % 3) + 0.6 * (1 - np.exp(-after / 0.4)) + rng.normal(0, 0.03, inside.sum())
        return out

    return _with_pupil(task, value)


def _fixture_slices():
    yield "reference-mac", _slice(_eye_on(_read(REFERENCE_MAC)))
    yield "reference-wh-dws0", _slice(_eye_on(_read(REFERENCE_WH)))
    yield "popout-standard", _slice(_eye_on(_read(POPOUT)))
    for folder in FUZZ:
        yield folder.name, _slice(_eye_on(_read(folder / "task" / "2027-01-14_01", "A")))
    yield "one trial", _session([SimTrial("correct")], [_micro(1, (0.1,))])
    yield "no microsaccades", _session([SimTrial("correct")] * 3, [_micro(k, ()) for k in range(1, 4)])
    yield "shaped", _shaped(200)
    many = [SimTrial("correct", block_type=f"Block number {k % 9}", trial_kind=f"kind {k % 9}") for k in range(90)]
    yield "nine groups", _session(many, [_micro(k, (0.1, -0.2)) for k in range(1, 91)])
    long_names = [SimTrial("correct", trial_kind=f"a rather long trial kind name {k}") for k in range(6)]
    yield "long names", _session(long_names, [_micro(k, (0.05 * k,)) for k in range(1, 7)])


def shown_text(fig) -> list[str]:
    return [text.get_text() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def test_every_figure_is_polished(preproc_root):
    settings = [{}, {"epochs": FIXTURE_EPOCHS}, {"epochs": FIXTURE_EPOCHS, "pupil_baseline": "start"},
                {"epochs": FIXTURE_EPOCHS, "by": ("block_type",)}, {"by": ()}]
    seen = 0
    for name, task in _fixture_slices():
        for these in settings:
            result = _run(task, **these)
            assert [figure.name for figure in result.figures] == [
                "microsaccade_rate", "main_sequence", "pupil_time_course"]
            for figure in result.figures:
                assert figure.title and figure.alt, (name, these, figure.name)
                assert polish_problems(figure.figure) == [], (name, these, figure.name)
                assert [text for text in shown_text(figure.figure) if "_" in text] == [], (name, these, figure.name)
                assert "_" not in figure.title and "_" not in figure.alt, (name, these, figure.name)
                seen += 1
    assert seen == 3 * len(settings) * (3 + len(FUZZ) + 5)
    no_pupil = _run(_replace_eye(_shaped(20), pupil={}))
    assert polish_problems(no_pupil.figures[2].figure) == []
    assert "no pupil series in this file" in shown_text(no_pupil.figures[2].figure)


def test_the_rate_figure_is_each_trial_s_rate_and_the_group_s_with_its_interval():
    trials = [SimTrial("correct")] * 4 + [SimTrial("abort")] * 2
    truths = [_micro(1, (0.1, 0.2)), _micro(2, ()), _micro(3, (0.3,)), _micro(4, (0.1, 0.2, 0.3, 0.4)),
              _micro(5, (-0.1,)), _micro(6, (0.1,))]
    result = _run(_session(trials, truths), epochs=TWO, by=("outcome",))
    figure = result.figures[0]
    (ax,) = figure.figure.get_axes()
    assert [text.get_text() for text in ax.get_yticklabels()] == [
        "Abort: fixation (n = 2)", "Abort: after go (n = 2)", "Correct: fixation (n = 4)",
        "Correct: after go (n = 4)"]
    clouds = ax.collections
    assert len(clouds) == 4
    # Each trial's own rate: its count over the epoch's length.
    assert sorted(np.round(clouds[3].get_offsets()[:, 0], 6)) == pytest.approx(
        sorted([2 / 0.3, 0.0, 1 / 0.3, 3 / 0.3]))
    assert [mcolors.to_hex(cloud.get_facecolor()[0]).upper() for cloud in clouds] == [
        SERIES_ON_PAPER[0], SERIES_ON_PAPER[1]] * 2
    # The mean a short upright line, the interval a level one (only where two trials or more give one).
    means = [line for line in ax.lines if line.get_ydata()[0] != line.get_ydata()[1]]
    assert sorted(round(float(line.get_xdata()[0]), 6) for line in means) == pytest.approx(
        sorted([1 / 0.8, 1 / 0.6, 0.0, 6 / 1.2]))
    rows = result.tables["rates_by_group"].rows()
    assert [row["rate_hz"] for row in rows] == pytest.approx([1 / 0.8, 1 / 0.6, 0.0, 6 / 1.2])
    rates = np.array([2, 0, 1, 3]) / 0.3
    half = 1.96 * rates.std(ddof=1) / np.sqrt(4)
    intervals = sorted((round(float(min(line.get_xdata())), 6), round(float(max(line.get_xdata())), 6))
                       for line in ax.lines if line.get_ydata()[0] == line.get_ydata()[1])
    assert len(intervals) == 4
    assert (round(rates.mean() - half, 6), round(rates.mean() + half, 6)) in intervals
    assert ax.get_xlim()[0] == 0.0
    assert ax.get_xlabel() == "Microsaccades per second\ndots: each trial; line: the mean and its 95% interval"
    assert ax.get_title() == "Microsaccade rate, by outcome"
    bottom, top = ax.get_ylim()
    assert bottom > top, "the first group is drawn at the top"


def test_the_main_sequence_is_log_log_with_microsaccades_in_magenta():
    task = _session([SimTrial("correct")] * 3, [EyeTruth(k, 0.2, (8.0, 0.0), (0.1, -0.2), 1.0) for k in range(1, 4)])
    detections = task.session.eye.detections[("engbert_kliegl", "conjunction")]
    outside = {column: None for column in DETECTION_COLUMNS} | {
        "start_s": float(task.trials["stop_s"][-1]) + 10.0, "label": "microsaccade", "amplitude_deg": 0.3,
        "peak_velocity_deg_s": 20.0}
    drift = {column: None for column in DETECTION_COLUMNS} | {
        "start_s": float(task.trials["start_s"][0]) + 0.01, "label": "drift", "amplitude_deg": 0.1,
        "peak_velocity_deg_s": 2.0}
    task = _replace_eye(task, detections={("engbert_kliegl", "conjunction"): Table.from_rows(
        detections.rows() + [outside, drift], columns=DETECTION_COLUMNS)})
    (ax,) = _run(task).figures[1].figure.get_axes()
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    saccades, micro = ax.collections
    assert mcolors.to_hex(saccades.get_facecolor()[0]).upper() == NAVY
    assert mcolors.to_hex(micro.get_facecolor()[0]).upper() == MAGENTA
    assert (len(saccades.get_offsets()), len(micro.get_offsets())) == (3, 6)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Saccades (n = 3)", "Microsaccades (n = 6)"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Amplitude (deg)", "Peak velocity (deg/s)")
    (empty,) = _run(_session([SimTrial("correct")], [_micro(1, ())])).figures[1].figure.get_axes()
    assert [text.get_text() for text in empty.texts] == ["no saccades or microsaccades in this task's trials"]


def test_the_pupil_time_course_is_a_mean_and_band_a_group_aligned_to_the_first_epoch():
    trials = [SimTrial("correct")] * 3 + [SimTrial("abort")] * 2
    task = _stepped_pupil(_session(trials, [_micro(k, ()) for k in range(1, 6)]), [2.0, 3.0, 4.0, 1.0, 1.0],
                          [1.0, 1.0, 1.0, 0.0, 0.0], after=0.0)
    result = _run(task, epochs=TWO, by=("outcome",), pupil_baseline="fixation")
    (ax,) = result.figures[2].figure.get_axes()
    lines = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert [mcolors.to_hex(line.get_color()).upper() for line in lines] == [SERIES_ON_PAPER[0], SERIES_ON_PAPER[1]]
    bands = ax.collections
    assert len(bands) == 2 and [band.get_alpha() for band in bands] == [0.3, 0.3]
    x = lines[1].get_xdata()
    assert x[0] == pytest.approx(-400.0 + COURSE_BIN_S * 500) and x[-1] == pytest.approx(400.0 - COURSE_BIN_S * 500)
    y = lines[1].get_ydata()
    # Correct: each trial's change from its baseline, 0 before the go and 1 after it.
    assert y[x < 0] == pytest.approx(0.0) and y[x > 0] == pytest.approx(1.0)
    assert ax.get_xlabel() == "Time from code 4139 (ms)\nline: the mean; band: its 95% interval"
    assert ax.get_ylabel() == "Pupil change from fixation\n(synthetic arbitrary units)"
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Abort (n = 2)", "Correct (n = 3)"]
    assert ax.get_title() == "Pupil over time, by outcome"
    raw = _run(task, epochs=TWO, by=("outcome",))
    (ax,) = raw.figures[2].figure.get_axes()
    assert ax.get_ylabel() == "Pupil (synthetic arbitrary units)"
    lines = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert lines[1].get_ydata()[0] == pytest.approx(3.0)
    assert "band: the mean's 95% interval (1.96 standard errors)" in raw.figures[2].alt
    # The band is the mean's 95% interval: 1.96 times their spread (n - 1) over the root of n.
    bands = ax.collections
    (path,) = bands[1].get_paths()
    first_bin = path.vertices[np.isclose(path.vertices[:, 0], lines[1].get_xdata()[0]), 1]
    assert max(first_bin) - min(first_bin) == pytest.approx(2 * 1.96 * np.std([2.0, 3.0, 4.0], ddof=1) / np.sqrt(3))
    # The lab's band (wl-style's BRAND.md section 4): its line's color at 0.3 opacity, no outline.
    assert (CI_Z, BAND_OPACITY) == (1.96, 0.3)
    for band, line in zip(bands, lines, strict=True):
        assert mcolors.same_color(band.get_facecolor()[0][:3], line.get_color())
        assert band.get_alpha() == 0.3 and list(band.get_linewidths()) in ([], [0.0])


def _labeled_ticks(axis, low, high):
    ticks = [(tick.get_loc(), tick.label1.get_text()) for tick in axis.get_major_ticks()]
    return [text for loc, text in ticks if low <= loc <= high and text]


def test_a_narrow_main_sequence_still_reads_in_plain_numbers():
    task = _session([SimTrial("correct")], [_micro(1, (0.1, 0.2))])
    figure = _run(task).figures[1].figure
    figure.canvas.draw()
    (ax,) = figure.get_axes()
    for axis, (low, high) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        labels = _labeled_ticks(axis, low, high)
        assert len(labels) >= 2, labels
        assert all("$" not in text and "^" not in text for text in labels), labels
        assert high / low == pytest.approx(6.0) or high / low > 6.0
    wide = _session([SimTrial("correct")] * 3, [EyeTruth(k, 0.2, (12.0, 0.0), (0.1,), 1.0) for k in range(1, 4)])
    figure = _run(wide).figures[1].figure
    figure.canvas.draw()
    (ax,) = figure.get_axes()
    assert _labeled_ticks(ax.xaxis, *ax.get_xlim())[:2] == ["0.1", "1"]


def test_log_limits_pad_and_widen_about_the_middle():
    from wl_xeval.eye_dynamics import log_limits

    low, high = log_limits(1.0, 1.0)
    assert (high / low, low * high) == (pytest.approx(6.0), pytest.approx(1.0))
    assert log_limits(0.1, 10.0) == (pytest.approx(0.1 / 1.5), pytest.approx(15.0))
    low, high = log_limits(2.0, 4.0)
    assert (high / low, math.sqrt(low * high)) == (pytest.approx(6.0), pytest.approx(math.sqrt(8.0)))


def test_more_groups_than_colors_differ_by_their_dashes():
    trials = [SimTrial("correct", trial_kind=f"k{k}") for k in range(8)]
    result = _run(_session(trials, [_micro(k, ()) for k in range(1, 9)]))
    (ax,) = result.figures[2].figure.get_axes()
    lines = [line for line in ax.lines if len(line.get_xdata()) > 2]
    looks = {(mcolors.to_hex(line.get_color()), line.get_linestyle()) for line in lines}
    assert len(lines) == len(looks) == 8


def test_a_flat_pupil_draws_a_flat_line_at_zero():
    """A pupil that holds still through each trial changes by nothing from its baseline: the time
    course is drawn at exactly 0, not at float noise (the sample trees once drew 1e−16)."""
    trials = [SimTrial("correct", fluid_ml=0.1) for _ in range(6)]
    view = sim.synthetic_session(trials)
    view = sim.with_synthetic_eye(view, [EyeTruth(k, 0.2, (8.0, 0.0), (), 1.0 + 0.1 * ((5 * k) % 7) / 7)
                                         for k in range(1, 7)])
    settings = {"epochs": {"fixation": {"align_code": GO_CODE, "start_s": -0.4, "stop_s": 0.0},
                           "after_go": {"align_code": GO_CODE, "start_s": 0.0, "stop_s": 0.6}},
                "pupil_baseline": "fixation"}
    result = EyeDynamics().run(view.for_task("sim_task"), EyeDynamics.Settings(**settings), Past.empty())
    (course,) = [figure for figure in result.figures if figure.name == "pupil_time_course"]
    (ax,) = course.figure.get_axes()
    (line,) = [line for line in ax.lines if not line.get_label().startswith("_")]
    assert set(np.asarray(line.get_ydata(), dtype=float).tolist()) == {0.0}
    assert polish_problems(course.figure) == []
