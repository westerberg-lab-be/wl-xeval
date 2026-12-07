"""Synthetic sessions and synthetic eye events, with known ground truth, for tests and samples.

**Why synthetic eye events exist** (ask P2 in `docs/pending-wl-preproc-amendments.md`): neither
wl-xcon's fuzzed sessions nor its reference sessions carry an eye tracker's recording, so they have
no offline detections, and wl-xeval reads saccades from wl-preproc's detections, never recomputing
them. `with_synthetic_eye` attaches detections and pupil series whose truth is known exactly, so
the eye blocks can be tested to the sample. They are wl-xeval's labeled stand-in until wl-preproc
publishes canonical test files with an eye recording: `identity.synthetic` names `"eye"`, and every
report built on them says so.

**A synthetic session** lays its trials end to end. Each starts with `TRIAL_START`, strobes its go
`go_s` after its start (none when `go_s` is None), the rig's saccade onset `rig_rt_s` after the go
(none when either is None), then its outcome and `TRIAL_END`. Its `identity.source` is `"sim"`.

The layout's spans (`GAP_S`, `TAIL_S`, `RUN_GAP_S`) and the made-up saccade shapes below are
engineering defaults chosen to keep events apart, not measurements of anything.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Mapping, Sequence

import numpy as np

from wl_xeval.session import ARRAY_COLUMNS, EyeView, Identity, SessionView, split_settings
from wl_xeval.table import Table

#: wl-preproc's `contracts.events.Marker` values, frozen there (its spec section 4.2), written out
#: here because only `preproc.py` imports wl-preproc.
TRIAL_START = 32
TRIAL_END = 33
OUTCOME_CODES = {"correct": 34, "error": 35, "abort": 36, "fixation_break": 37, "no_response": 38}
#: The go and the rig's saccade onset, as wl-xcon's reference allocation names them
#: (`tasks/allocation.py`: `GO_CUE` 4139, `SACCADE_ONSET` 4098).
GO_CODE = 4139
ONSET_CODE = 4098

#: Between one trial's end and the next one's start; after a trial's last timed event; between runs.
GAP_S = 0.5
TAIL_S = 1.5
RUN_GAP_S = 5.0
#: The pupil's sampling rate (the plan's T2 step 5).
PUPIL_HZ = 500.0

DETECTION_COLUMNS = ("start_s", "stop_s", "label", "amplitude_deg", "peak_velocity_deg_s", "direction_deg",
                     "end_x_deg", "end_y_deg", "end_eccentricity_deg", "end_polar_deg", "flagged")
VALIDITY_COLUMNS = ("start_s", "stop_s", "label")


@dataclasses.dataclass(frozen=True)
class SimTrial:
    """One synthetic trial: what the rig scored, its block and settings, its go `go_s` after its
    start and the rig's onset `rig_rt_s` after the go, its staircase step (-1 none, 0 or 1), the
    fluid commanded, its kind and its run; its array's columns (`session.ARRAY_COLUMNS`), each as
    given, None for a trial with no array; its condition; and the training switch as it was drawn
    (`shaping`: on, frozen or full, as wl-preproc writes it; None when not recorded)."""

    outcome: str
    block_type: str = "Main"
    settings: Mapping[str, object] = dataclasses.field(default_factory=dict)
    go_s: float | None = 0.5
    rig_rt_s: float | None = None
    stepped: int = -1
    fluid_ml: float = 0.0
    trial_kind: str = "normal"
    run: int = 1
    target_place: int | None = None
    target_direction_deg: float | None = None
    target_eccentricity_deg: float | None = None
    set_size: int | None = None
    condition: str = "sim"
    shaping: str | None = None


@dataclasses.dataclass(frozen=True)
class EyeTruth:
    """One trial's eye, as truth: its saccade's start and end point (no saccade when
    `saccade_start_s` is None), each microsaccade's start, and the pupil through the trial. Every
    time counts from the trial's go, or from its start when it has none."""

    trial_id: int
    saccade_start_s: float | None
    end_xy_deg: tuple[float, float]
    microsaccades: Sequence[float]
    pupil: float


def synthetic_session(trials: Sequence[SimTrial], *, subject: str = "sim",
                      session_datetime: dt.datetime = dt.datetime(2027, 1, 14, 12, tzinfo=dt.timezone.utc),
                      task: str = "sim_task", demo: bool = False, marked_bad_runs: Sequence[int] = ()) -> SessionView:
    """A session of `trials`, end to end, every run of `task`, with `marked_bad_runs` marked bad.
    Its trials are numbered from 1; its blocks from 1, a new one at each change of run or block
    type; each trial is of its own condition, `"sim"` unless it names one."""
    rows, events, blocks, spans = [], [], [], {}
    clock, previous = 0.0, None
    for number, trial in enumerate(trials, start=1):
        if previous is not None and trial.run != previous.run:
            clock += RUN_GAP_S
        if previous is None or (trial.run, trial.block_type) != (previous.run, previous.block_type):
            blocks.append({"block_id": len(blocks) + 1, "run_number": trial.run, "block_type": trial.block_type,
                           "start_s": clock, "stop_s": clock, "n_trials": 0})
        start = clock
        go = None if trial.go_s is None else start + trial.go_s
        onset = None if go is None or trial.rig_rt_s is None else go + trial.rig_rt_s
        stop = max(time for time in (start, go, onset) if time is not None) + TAIL_S
        events += [{"time_s": time, "code": code, "trial_id": number}
                   for time, code in ((start, TRIAL_START), (go, GO_CODE), (onset, ONSET_CODE),
                                      (stop, OUTCOME_CODES.get(trial.outcome)), (stop, TRIAL_END))
                   if time is not None and code is not None]
        rows.append({"trial_id": number, "run_number": trial.run, "block_id": blocks[-1]["block_id"],
                     "block_type": trial.block_type, "start_s": start, "stop_s": stop, "outcome": trial.outcome,
                     "rig_outcome": trial.outcome, "trial_kind": trial.trial_kind, "stepped": trial.stepped,
                     "condition": trial.condition, "fluid_ml": trial.fluid_ml, "shaping": trial.shaping, "trial_number": number,
                     "target_place": trial.target_place, "target_direction_deg": trial.target_direction_deg,
                     "target_eccentricity_deg": trial.target_eccentricity_deg, "set_size": trial.set_size})
        blocks[-1].update(stop_s=stop, n_trials=blocks[-1]["n_trials"] + 1)
        spans[trial.run] = (spans.get(trial.run, (start, stop))[0], stop)
        clock, previous = stop + GAP_S, trial
    settings, constants = split_settings([trial.condition for trial in trials],
                                         [dict(trial.settings) for trial in trials])
    for position, row in enumerate(rows):
        row.update({name: values[position] for name, values in settings.items()})
    runs = [{"run_number": run, "start_s": start, "stop_s": stop, "task": task, "task_hash": "sha256:sim",
             "task_file": None, "plan": None, "config": None, "config_version": None, "stop_kind": "operator",
             "marked_bad": run in marked_bad_runs, "works_run_id": None} for run, (start, stop) in spans.items()]
    identity = Identity(identifier=f"sim-{subject}-{session_datetime:%Y%m%dT%H%M%SZ}", subject=subject,
                        session_id=f"{session_datetime:%Y-%m-%d}_01", session_datetime=session_datetime, rig=None,
                        montage_id=None, activation_id=None, supersedes_activation_id=None, demo=demo, source="sim",
                        synthetic=("session",))
    trial_columns = ("trial_id", "run_number", "block_id", "block_type", "start_s", "stop_s", "outcome",
                     "rig_outcome", "trial_kind", "stepped", "condition", "fluid_ml", "shaping", *ARRAY_COLUMNS,
                     *settings)
    return SessionView(identity=identity, runs=Table.from_rows(runs), blocks=Table.from_rows(blocks),
                       trials=Table.from_rows(rows, columns=trial_columns), conditions=constants,
                       events=Table.from_rows(events, columns=("time_s", "code", "trial_id")))


def _movement(start_s: float, label: str, end_x: float, end_y: float, rng: np.random.Generator) -> dict:
    """One saccadic row from the origin to `(end_x, end_y)`: its size and direction from the end
    point, a duration and peak speed from a main-sequence shape with seeded jitter."""
    amplitude = math.hypot(end_x, end_y)
    direction = math.degrees(math.atan2(end_y, end_x)) % 360.0 if amplitude > 0 else math.nan
    duration = 0.02 + 0.002 * amplitude + float(rng.uniform(0.0, 0.004))
    peak = 500.0 * (1.0 - math.exp(-max(amplitude, 0.05) / 5.0)) * float(rng.uniform(0.9, 1.1))
    return {"start_s": start_s, "stop_s": start_s + duration, "label": label, "amplitude_deg": amplitude,
            "peak_velocity_deg_s": peak, "direction_deg": direction, "end_x_deg": end_x, "end_y_deg": end_y,
            "end_eccentricity_deg": amplitude, "end_polar_deg": direction, "flagged": 0}


def with_synthetic_eye(view: SessionView, truth: Sequence[EyeTruth], *, detector: str = "engbert_kliegl",
                       trace: str = "conjunction", seed: int = 0) -> SessionView:
    """`view` with synthetic detections under `(detector, trace)`, beside any it has, and a pupil
    series for each eye at `PUPIL_HZ`, holding each truth's `pupil` through its trial. Each
    microsaccade's size (under 1 degree) and direction, and every movement's duration and peak
    speed, are drawn from `seed`; every start time is the truth's, exactly."""
    rng = np.random.default_rng(seed)
    trials = {int(row["trial_id"]): row for row in view.trials.rows()}
    go_times: dict[int, float] = {}
    for time_s, code, trial_id in zip(view.events["time_s"], view.events["code"], view.events["trial_id"],
                                      strict=True):
        if code == GO_CODE:
            go_times.setdefault(int(trial_id), float(time_s))
    rows, times, values = [], [], []
    for item in truth:
        if item.trial_id not in trials:
            raise KeyError(f"no trial {item.trial_id} in this session to put synthetic eye events in")
        trial = trials[item.trial_id]
        anchor = go_times.get(item.trial_id, trial["start_s"])
        if item.saccade_start_s is not None:
            rows.append(_movement(anchor + item.saccade_start_s, "saccade", *item.end_xy_deg, rng))
        for start in item.microsaccades:
            size, angle = float(rng.uniform(0.1, 0.8)), float(rng.uniform(0.0, 2 * math.pi))
            rows.append(_movement(anchor + start, "microsaccade", size * math.cos(angle), size * math.sin(angle), rng))
        samples = np.arange(trial["start_s"], trial["stop_s"], 1.0 / PUPIL_HZ)
        times.append(samples)
        values.append(np.full(len(samples), float(item.pupil)))
    rows.sort(key=lambda row: row["start_s"])
    pupil_times = np.concatenate(times) if times else np.zeros(0)
    pupil_values = np.concatenate(values) if values else np.zeros(0)
    previous = view.eye.detections if view.eye is not None else {}
    eye = EyeView(detections={**previous, (detector, trace): Table.from_rows(rows, columns=DETECTION_COLUMNS)},
                  pupil={eye: (pupil_times.copy(), pupil_values.copy()) for eye in ("left", "right")},
                  pupil_unit="synthetic arbitrary units",
                  validity={eye: Table.from_rows([], columns=VALIDITY_COLUMNS) for eye in ("left", "right")})
    synthetic = view.identity.synthetic + (() if "eye" in view.identity.synthetic else ("eye",))
    return dataclasses.replace(view, identity=dataclasses.replace(view.identity, synthetic=synthetic), eye=eye)
