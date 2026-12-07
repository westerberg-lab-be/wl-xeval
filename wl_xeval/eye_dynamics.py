"""The block `eye_dynamics`: microsaccades and the pupil in a task's declared epochs, by trial
type, read from wl-preproc's offline detections, pupil series and validity mask.

**Microsaccades are wl-preproc's detections, labeled by its detectors, never recomputed here**
[@engbert2003microsaccades; @hafed2009neural]. This block only counts them in declared epochs: a
detection by `detector` on `trace` whose label is one of `micro_labels` (wl-preproc's
`"microsaccade"`, `eye/detect/labels.py`) counts in an epoch when it starts inside it. With no
detections from the declared detector on the declared trace, the block skips and names those the
file has, as `reaction_times` does.

**An epoch** is a window from `start_s` to `stop_s` around each trial's first `align_code` in the
trial, start included and stop not, so two epochs end to end share no moment. A trial is
measured in an epoch when it has the code and the eye was seen throughout: a stretch wl-preproc's
validity mask marked (`reaction_times.UNSEEN`: a blink, an invalid or a lost one) overlapping the
epoch on an eye the trace reads would hide microsaccades in it. A trial not measured is left out
and counted, by why (`no_code`, `eye_lost`), never dropped silently (the plan's Review Focus 4).

**The metrics read the first declared epoch**: `microsaccade_rate_hz` is its microsaccades over
its measured trials' time (each trial the epoch's length), and `microsaccade_amplitude_deg` the
median size of those microsaccades. `rates_by_group` gives every epoch for every group.

**The pupil** is the file's series, in its unit, which this block does not convert. A trial's
pupil in an epoch is, for each eye `pupil_eye` reads, the mean of its samples inside the epoch
that are finite and inside no stretch the validity mask marked; with both eyes read, the eyes'
means are averaged. `pupil_baseline` names the epoch a trial's baseline is; the change is in the
first other declared epoch, each eye's mean there less its own baseline, averaged over the eyes
having both, so one eye's missing baseline does not mix the two eyes' levels. The baseline is
subtracted (epoch minus baseline), the plan's definition: an engineering default, with no paper
in wl-xcon's library behind it. The metrics are medians over trials. A file with no pupil series
leaves only the pupil's numbers missing, with a note: **the pupil is not one of the block's
`needs`**, so the runner does not skip the block for its absence.

**Blinks**: `blink_rate_hz` counts the validity mask's `blink` stretches starting inside one of
the task's runs, per second of those runs. With both eyes read, a stretch on one eye overlapping
or touching one on the other is one blink.

**What the defaults rest on** (each a setting a declaration may change): `detector` and `trace`
as `reaction_times` has them (Engbert-Kliegl, which wl-xcon's online detection mirrors, its
decision EYE-19, the PI's); `micro_labels`, wl-preproc's label; `by`, `pupil_baseline` and
`pupil_eye`, the builder's. The time course's bins (`COURSE_BIN_S`) and the figures' 95% interval
(`CI_Z`, the normal approximation) are engineering defaults, not measurements; showing a 95% interval,
and the band's fill, are the lab's style (wl-style's BRAND.md section 4).

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figures are drawn by
functions that import `figures` when they are called.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from wl_xeval.behavior_summary import group_labels, in_trial_order, present_columns
from wl_xeval.blocks import BlockResult, Figure, Metric, Skip
from wl_xeval.outcome_grid import key_part, object_column, whole_numbers
from wl_xeval.reaction_times import TRACE_EYES, UNSEEN, first_at_or_after
from wl_xeval.session import is_name
from wl_xeval.table import Table

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["EyeDynamics", "Epoch", "EYES", "COURSE_BIN_S", "CI_Z", "BAND_OPACITY", "merged", "overlapping", "log_limits"]

#: The eyes a pupil series and a validity mask may be of.
EYES = ("left", "right")
#: The pupil time course's bin, in seconds: an engineering default, not the tracker's rate.
COURSE_BIN_S = 0.02
#: The figures' 95% interval (the rate's, and the pupil time course's band): the mean plus and minus
#: this many standard errors, about 95% under the normal approximation; an engineering default. The
#: lab's style shows uncertainty as a 95% interval, not a standard error (wl-style's BRAND.md section 4).
CI_Z = 1.96
#: The band's fill: its line's color at this opacity, with no outline (wl-style's BRAND.md section 4,
#: "Uncertainty": "95% CI, fill at 0.3 opacity, no outline, same color as its line").
BAND_OPACITY = 0.3
#: Seconds to the milliseconds the time course shows.
_MS = 1000.0
#: How far a trial's dot may stray from its row, of the space between two rows, so the dots of
#: trials sharing a rate are seen as many.
_JITTER = 0.28
#: The half-height of the mean's mark, of the space between two rows.
_MARK = 0.32
#: Each group's line style in the time course, in turn once the lab's six colors are used.
_DASHES = ("-", "--", ":", "-.")


def _builders(text: str) -> str:
    return f"{text} The builder's default, not a decision of the PI's."


class Epoch(BaseModel):
    """A window around each trial's first `align_code`: from `start_s` to `stop_s` seconds after
    it (either may be negative), start included and stop not."""

    model_config = ConfigDict(extra="forbid")

    align_code: int = Field(ge=0, description="The event code the epoch is aligned to; a trial without it is "
                                              "left out of the epoch and counted.")
    start_s: float = Field(allow_inf_nan=False, description="The epoch's start, in seconds from the code.")
    stop_s: float = Field(allow_inf_nan=False, description="The epoch's end, in seconds from the code, after its "
                                                           "start.")

    @model_validator(mode="after")
    def _ordered(self) -> Epoch:
        if not self.stop_s > self.start_s:
            raise ValueError(f"an epoch ends after it starts; this one runs from {self.start_s} to {self.stop_s} s")
        return self

    @property
    def length_s(self) -> float:
        return self.stop_s - self.start_s


class EyeDynamics:
    """Microsaccades in declared epochs, their rate and size by group; the pupil in each epoch and
    its change from a baseline epoch; the main sequence; and the blinks per second."""

    name = "eye_dynamics"
    version = 1
    needs = frozenset({"trials", "events", "eye_events"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        epochs: dict[str, Epoch] = Field(min_length=1, description=(
            "The epochs, by name, in order; the metrics read the first. Required: the task declares them (an "
            "align code and the window around it). Each name keeps the lab's name rule."))
        detector: str = Field(default="engbert_kliegl", description=_builders(
            "The offline detector whose microsaccades are read: Engbert-Kliegl, which wl-xcon's online detection "
            "mirrors (its decision EYE-19, on [@engbert2003microsaccades])."))
        trace: str = Field(default="conjunction", description=_builders(
            "The trace the detector ran on: left, right or conjunction (both eyes together)."))
        micro_labels: tuple[str, ...] = Field(default=("microsaccade",), min_length=1, description=_builders(
            "The detection labels counted as microsaccades: wl-preproc's own label for them, read from its "
            "detections, never recomputed [@engbert2003microsaccades; @hafed2009neural]."))
        by: tuple[str, ...] = Field(default=("trial_kind", "outcome"), description=_builders(
            "The keys the groups are made by, each a trial column or a task setting by its own name; none, and "
            "every trial is one group."))
        pupil_baseline: str | None = Field(default=None, description=_builders(
            "The epoch whose pupil is each trial's baseline; the change is in the first other epoch, the epoch "
            "minus the baseline. None, and there is no baseline or change."))
        pupil_eye: Literal["both", "left", "right"] = Field(default="both", description=_builders(
            "The eye whose pupil and blinks are read; both, and the two eyes' means are averaged."))

        @model_validator(mode="after")
        def _named(self) -> EyeDynamics.Settings:
            for name in self.epochs:
                if not is_name(name):
                    raise ValueError(f"epoch {name!r}: a name keeps the lab's name rule (lowercase words joined by "
                                     f"underscores)")
            if self.pupil_baseline is not None and self.pupil_baseline not in self.epochs:
                raise ValueError(f"pupil_baseline {self.pupil_baseline!r} names no epoch; the epochs are "
                                 f"{', '.join(self.epochs)}")
            return self

    metrics = {
        "microsaccade_rate_hz": Metric("Hz", "Microsaccades per second in the first epoch, over its measured trials "
                                             "(those with its code, the eye seen throughout).",
                                       count="n_epoch_trials"),
        "n_epoch_trials": Metric("trials", "The trials measured in the first epoch.", flaggable=False),
        "microsaccade_amplitude_deg": Metric("deg", "The median size of the microsaccades counted in the first "
                                                    "epoch.", count="n_microsaccades"),
        "n_microsaccades": Metric("microsaccades", "The microsaccades counted in the first epoch.", flaggable=False),
        "pupil_baseline": Metric("the file's pupil unit", "The median over trials of the pupil in the baseline epoch "
                                                          "(pupil_baseline), in the file's unit.",
                                 count="n_baseline_trials"),
        "n_baseline_trials": Metric("trials", "The trials with a pupil in the baseline epoch.", flaggable=False),
        "pupil_change": Metric("the file's pupil unit", "The median over trials of the pupil in the first epoch "
                                                        "after the baseline's, less the baseline.",
                               count="n_change_trials"),
        "n_change_trials": Metric("trials", "The trials with a pupil change.", flaggable=False),
        "blink_rate_hz": Metric("Hz", "The validity mask's blinks per second of the task's runs."),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        starts, amplitudes = _microsaccades(task, settings)
        eye = task.session.eye
        trials = in_trial_order(task.trials)
        ids = np.asarray(trials["trial_id"])
        notes: list[str] = []
        trials, kept, by_notes = present_columns(trials, settings.by, task.session.conditions)
        notes += by_notes

        hidden = _marked(eye.validity, TRACE_EYES.get(settings.trace, EYES))
        epochs = {}
        for name, epoch in settings.epochs.items():
            align = first_at_or_after(task.events, epoch.align_code, ids, np.full(len(ids), -np.inf))
            low, high = align + epoch.start_s, align + epoch.stop_s
            no_code = ~np.isfinite(align)
            # A trial without the code has no bounds (NaN), which overlap nothing.
            lost = overlapping(low, high, *hidden)
            measured = ~no_code & ~lost
            first = np.searchsorted(starts, np.where(measured, low, 0.0), side="left")
            last = np.searchsorted(starts, np.where(measured, high, 0.0), side="left")
            # An unmeasured trial's bounds are both 0, so it counts none.
            counts = last - first
            epochs[name] = {"epoch": epoch, "align": align, "no_code": no_code, "lost": lost, "measured": measured,
                            "first": first, "last": last, "counts": counts}
            notes += _left_out(name, epoch.align_code, int(no_code.sum()), int(lost.sum()))

        pupil, pupil_notes = _pupil(task, settings, epochs)
        notes += pupil_notes
        blink_rate, blink_notes = _blink_rate(task, settings.pupil_eye)
        notes += blink_notes

        whole = {name: whole_numbers(trials[name]) for name in kept}
        keys = Table({**{name: object_column([key_part(value, whole[name]) for value in trials[name]])
                         for name in kept}, "row": np.arange(len(ids))})
        groups = keys.groups(kept)
        labels = group_labels([key for key, _ in groups])

        name0 = next(iter(epochs))
        first = epochs[name0]
        n_measured = int(first["measured"].sum())
        counted = _amplitudes(amplitudes, first, np.ones(len(ids), dtype=bool))
        metrics = {
            "microsaccade_rate_hz": (float(first["counts"].sum()) / (n_measured * first["epoch"].length_s)
                                     if n_measured else None),
            "n_epoch_trials": n_measured,
            "microsaccade_amplitude_deg": float(np.median(counted)) if counted.size else None,
            "n_microsaccades": int(first["counts"].sum()),
            **pupil["metrics"],
            "blink_rate_hz": blink_rate,
        }

        rate_rows, pupil_rows = [], []
        for (key, rows), text in zip(groups, labels, strict=True):
            members = np.zeros(len(ids), dtype=bool)
            members[np.asarray(rows["row"], dtype=int)] = True
            named = {**dict(zip(kept, key, strict=True)), "group_label": text}
            for name, held in epochs.items():
                measured = held["measured"] & members
                n = int(measured.sum())
                total = int(held["counts"][measured].sum())
                sizes = _amplitudes(amplitudes, held, members)
                rate_rows.append({**named, "epoch": name, "n_trials": int(members.sum()), "n_epoch_trials": n,
                                  "no_code": int((held["no_code"] & members).sum()),
                                  "eye_lost": int((held["lost"] & members).sum()), "n_microsaccades": total,
                                  "rate_hz": total / (n * held["epoch"].length_s) if n else None,
                                  "amplitude_median_deg": float(np.median(sizes)) if sizes.size else None})
                if pupil["values"] is not None:
                    values = pupil["values"][name][members]
                    values = values[np.isfinite(values)]
                    change = pupil["change"][members] if name == pupil["change_epoch"] else np.zeros(0)
                    change = change[np.isfinite(change)]
                    pupil_rows.append({**named, "epoch": name, "n": int(values.size),
                                       "median_pupil": float(np.median(values)) if values.size else None,
                                       "n_change": int(change.size),
                                       "median_change": float(np.median(change)) if change.size else None})
        rate_columns = (*kept, "group_label", "epoch", "n_trials", "n_epoch_trials", "no_code", "eye_lost",
                        "n_microsaccades", "rate_hz", "amplitude_median_deg")
        pupil_columns = (*kept, "group_label", "epoch", "n", "median_pupil", "n_change", "median_change")
        tables = {"rates_by_group": _table(rate_rows, rate_columns, (*kept, "epoch")),
                  "pupil_by_group": _table(pupil_rows, pupil_columns, (*kept, "epoch"))}

        figures = (_rate_figure(groups, labels, kept, epochs),
                   _main_sequence(task, settings),
                   _course_figure(task, settings, groups, labels, kept, epochs, pupil))
        return BlockResult(metrics=metrics, tables=tables, figures=figures, notes=tuple(notes))


def _table(rows: list[dict], columns: Sequence[str], keys: Sequence[str]) -> Table:
    """`rows` as a table of `columns`, the key columns as they are (whole numbers whole)."""
    return Table({name: object_column([row[name] for row in rows]) if name in keys else [row[name] for row in rows]
                  for name in columns})


def _count(n: int, thing: str) -> str:
    return f"{n} {thing}{'' if n == 1 else 's'}"


def _left_out(name: str, code: int, no_code: int, lost: int) -> list[str]:
    """The notes for an epoch's trials left out: those without its code, those with the eye lost."""
    notes = []
    if no_code:
        notes.append(f"{name}: {_count(no_code, 'trial')} {'has' if no_code == 1 else 'have'} no code {code}, so "
                     f"{'it is' if no_code == 1 else 'they are'} left out of the epoch")
    if lost:
        notes.append(f"{name}: the eye was not seen through it in {_count(lost, 'trial')}, so "
                     f"{'it is' if lost == 1 else 'they are'} left out of the epoch")
    return notes


def _microsaccades(task: TaskSlice, settings: BaseModel) -> tuple[np.ndarray, np.ndarray]:
    """The start and size of each detection labeled a microsaccade, in time order; `Skip` when the
    file holds none from the declared detector on the declared trace."""
    eye = task.session.eye
    held = sorted(eye.detections) if eye is not None else []
    if (settings.detector, settings.trace) not in held:
        have = ", ".join(f"{detector}/{trace}" for detector, trace in held) or "none"
        raise Skip(f"no detections from {settings.detector} on {settings.trace}; this file has: {have}")
    table = eye.detections[(settings.detector, settings.trace)]
    micro = np.isin(np.asarray(table["label"], dtype=object), list(settings.micro_labels))
    starts = np.asarray(table["start_s"], dtype=float)[micro]
    sizes = np.asarray(table["amplitude_deg"], dtype=float)[micro]
    order = np.argsort(starts, kind="stable")
    return starts[order], sizes[order]


def _amplitudes(sizes: np.ndarray, held: Mapping, rows: np.ndarray) -> np.ndarray:
    """The measured sizes of the microsaccades counted in an epoch on `rows`' trials."""
    picked = [sizes[first:last] for first, last, keep in zip(held["first"], held["last"], held["measured"] & rows,
                                                              strict=True) if keep]
    found = np.concatenate(picked) if picked else np.zeros(0)
    return found[np.isfinite(found)]


def _marked(validity: Mapping[str, Table], eyes: Sequence[str], labels: Sequence[str] = UNSEEN
            ) -> tuple[np.ndarray, np.ndarray]:
    """The starts and stops of the stretches the validity mask marked with one of `labels` on any
    of `eyes`."""
    starts, stops = [], []
    for eye in eyes:
        if eye not in validity:
            continue
        table = validity[eye]
        marked = np.isin(np.asarray(table["label"], dtype=object), list(labels))
        starts.append(np.asarray(table["start_s"], dtype=float)[marked])
        stops.append(np.asarray(table["stop_s"], dtype=float)[marked])
    return (np.concatenate(starts), np.concatenate(stops)) if starts else (np.zeros(0), np.zeros(0))


def overlapping(low: np.ndarray, high: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Whether each window from `low` to `high` (stop not included) shares a moment with a stretch
    from one of `starts` to its `stops` (both included)."""
    out = np.zeros(len(low), dtype=bool)
    for start, stop in zip(starts, stops, strict=True):
        out |= (start < high) & (stop >= low)
    return out


def merged(starts: np.ndarray, stops: np.ndarray) -> list[tuple[float, float]]:
    """The stretches from `starts` to `stops`, those overlapping or touching made one, in order."""
    out: list[list[float]] = []
    for start, stop in sorted(zip(starts.tolist(), stops.tolist())):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], stop)
        else:
            out.append([start, stop])
    return [(start, stop) for start, stop in out]


def _eyes(choice: str) -> tuple[str, ...]:
    return EYES if choice == "both" else (choice,)


def _series(times: np.ndarray, values: np.ndarray, hidden: tuple[np.ndarray, np.ndarray]
            ) -> tuple[np.ndarray, np.ndarray]:
    """A pupil series in time order, a sample the mask marked or not finite as NaN."""
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order].copy()
    for start, stop in zip(*hidden, strict=True):
        values[(times >= start) & (times <= stop)] = np.nan
    return times, values


def _window_mean(times: np.ndarray, values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Each window's mean of the finite values whose times fall from `low` to `high` (stop not
    included); NaN where none does."""
    first = np.searchsorted(times, np.nan_to_num(low, nan=np.inf), side="left")
    last = np.searchsorted(times, np.nan_to_num(high, nan=np.inf), side="left")
    out = np.full(len(low), np.nan)
    for row, (a, b) in enumerate(zip(first, last, strict=True)):
        inside = values[a:b]
        inside = inside[np.isfinite(inside)]
        if inside.size:
            out[row] = float(np.mean(inside))
    return out


def _mean_of_eyes(per_eye: list[np.ndarray], length: int) -> np.ndarray:
    """Each row's mean over the eyes with a value; NaN where none has one."""
    if not per_eye:
        return np.full(length, np.nan)
    stacked = np.vstack(per_eye)
    present = np.isfinite(stacked)
    total = np.where(present, stacked, 0.0).sum(axis=0)
    n = present.sum(axis=0)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def _pupil(task: TaskSlice, settings: BaseModel, epochs: Mapping[str, Mapping]) -> tuple[dict, list[str]]:
    """Each trial's pupil in each epoch, its change from the baseline, the metrics, and the notes."""
    eye = task.session.eye
    n_trials = len(next(iter(epochs.values()))["align"])
    nothing = {"pupil_baseline": None, "n_baseline_trials": 0, "pupil_change": None, "n_change_trials": 0}
    empty = {"metrics": nothing, "values": None, "change": None, "change_epoch": None, "series": {},
             "baseline": None}
    if not eye.pupil:
        return empty, ["no pupil series in this file"]
    read = [name for name in _eyes(settings.pupil_eye) if name in eye.pupil]
    if not read:
        return empty, [f"no pupil series for the {settings.pupil_eye} eye in this file"]
    series = {name: _series(*eye.pupil[name], _marked(eye.validity, (name,))) for name in read}
    per_eye = {name: {epoch: _window_mean(*series[name], held["align"] + held["epoch"].start_s,
                                          held["align"] + held["epoch"].stop_s)
                      for epoch, held in epochs.items()} for name in read}
    values = {epoch: _mean_of_eyes([per_eye[name][epoch] for name in read], n_trials) for epoch in epochs}
    notes = [f"the pupil is in {eye.pupil_unit}, the file's unit"]
    baseline_name = settings.pupil_baseline
    change_name = next((name for name in epochs if name != baseline_name), None)
    metrics = dict(nothing)
    baseline = change = None
    if baseline_name is None:
        notes.append("pupil_baseline is not declared, so there is no pupil baseline or change")
    else:
        baseline = values[baseline_name]
        found = baseline[np.isfinite(baseline)]
        metrics.update(pupil_baseline=float(np.median(found)) if found.size else None, n_baseline_trials=int(found.size))
        if change_name is None:
            notes.append("pupil: no epoch but the baseline is declared, so there is no change")
        else:
            change = _mean_of_eyes([per_eye[name][change_name] - per_eye[name][baseline_name] for name in read],
                                   n_trials)
            found = change[np.isfinite(change)]
            metrics.update(pupil_change=float(np.median(found)) if found.size else None,
                           n_change_trials=int(found.size))
    return {"metrics": metrics, "values": values, "change": change,
            "change_epoch": change_name if change is not None else None, "series": series,
            "baseline": {name: per_eye[name][baseline_name] for name in read} if baseline is not None else None,
            "unit": eye.pupil_unit}, notes


def _blink_rate(task: TaskSlice, choice: str) -> tuple[float | None, list[str]]:
    """The mask's blinks starting in the task's runs, per second of the runs; None, with a note,
    when the file has no mask for the eyes read or a run has no time."""
    validity = task.session.eye.validity
    eyes = [name for name in _eyes(choice) if name in validity]
    if not eyes:
        return None, ["no validity mask for the eyes read in this file, so blinks are not counted"]
    runs = task.session.runs.where(np.isin(np.asarray(task.session.runs["run_number"]), list(task.run_numbers)))
    starts = np.asarray(runs["start_s"], dtype=float)
    stops = np.asarray(runs["stop_s"], dtype=float)
    untimed = [int(number) for number, start, stop in zip(runs["run_number"], starts, stops, strict=True)
               if not (math.isfinite(start) and math.isfinite(stop))]
    if untimed:
        named = ", ".join(map(str, untimed))
        return None, [f"{'run' if len(untimed) == 1 else 'runs'} {named} {'has' if len(untimed) == 1 else 'have'} no "
                      f"start or stop time, so there is no blink rate"]
    run_time = float(np.sum(stops - starts))
    if run_time <= 0:
        return None, ["the task's runs last no time, so there is no blink rate"]
    blinks = merged(*_marked(validity, eyes, ("blink",)))
    n = sum(1 for start, _ in blinks if np.any((starts <= start) & (start <= stops)))
    return n / run_time, []


# --- The figures -------------------------------------------------------------------------------------------------

def _shown(label: str) -> str:
    """A group's label (`group_labels`) as a figure shows it: no underscore, the first letter capital."""
    text = label.replace("_", " ")
    return text[:1].upper() + text[1:]


def _by_title(kept: Sequence[str]) -> str:
    from wl_xeval.figures import names

    return f"by {names(kept)}" if kept else "all trials"


def _rate_figure(groups: list[tuple[tuple, Table]], labels: Sequence[str], kept: tuple[str, ...],
                 epochs: Mapping[str, Mapping]) -> Figure:
    """One row a group and epoch, top to bottom: each measured trial's own rate as a dot, in the
    epoch's color, and the mean as a short upright line with its 95% interval across it."""
    from wl_xeval.figures import SERIES_ON_PAPER, new_figure, no_data, phrase

    rows = []
    for (_, members), label in zip(groups, labels, strict=True):
        index = np.asarray(members["row"], dtype=int)
        for place, (name, held) in enumerate(epochs.items()):
            measured = index[held["measured"][index]]
            rates = held["counts"][measured] / held["epoch"].length_s
            rows.append((f"{_shown(label)}: {phrase(name)} (n = {rates.size})", place, rates))
    longest = max((len(text) for text, _, _ in rows), default=0)
    fig = new_figure(max(5.0, 3.4 + 0.06 * longest), 1.6 + 0.26 * max(1, len(rows)))
    ax = fig.add_subplot()
    title = f"Microsaccade rate, {_by_title(kept)}"
    ax.set_title(title)
    shown = [row for row in rows if row[2].size]
    if not shown:
        no_data(ax, "no trial measured in any epoch")
        alt = "No trial was measured in any epoch, so there are no microsaccade rates."
        return Figure(name="microsaccade_rate", title=title, alt=alt, figure=fig)
    jitter = np.random.default_rng(0)
    top = 0.0
    for position, (_, place, rates) in enumerate(rows):
        color = SERIES_ON_PAPER[place % len(SERIES_ON_PAPER)]
        spread = jitter.uniform(-_JITTER, _JITTER, rates.size)
        ax.scatter(rates, position + spread, s=6, color=color, linewidths=0)
        if not rates.size:
            continue
        mean = float(np.mean(rates))
        ax.plot([mean, mean], [position - _MARK, position + _MARK], color=color, linewidth=2.0,
                solid_capstyle="butt")
        top = max(top, float(rates.max()))
        if rates.size >= 2:
            half = CI_Z * float(np.std(rates, ddof=1)) / math.sqrt(rates.size)
            ax.plot([mean - half, mean + half], [position, position], color=color, linewidth=1.0)
            top = max(top, mean + half)
    ax.set_xlim(0.0, max(1.0, 1.08 * top))
    ax.set_yticks(range(len(rows)), [text for text, _, _ in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel("Microsaccades per second\ndots: each trial; line: the mean and its 95% interval")
    epochs_named = ", ".join(f"{phrase(name)} ({held['epoch'].start_s * _MS:g} to {held['epoch'].stop_s * _MS:g} ms "
                             f"from code {held['epoch'].align_code})" for name, held in epochs.items())
    alt = (f"Each measured trial's microsaccades per second as a dot, one row a group of the trials "
           f"({_by_title(kept)}) and epoch ({epochs_named}), with the mean as a short upright line and its 95% "
           f"interval across it.")
    return Figure(name="microsaccade_rate", title=title, alt=alt, figure=fig)


#: A log axis's least span, highest over lowest: wide enough that the ticks at 1, 2 and 5 of each
#: decade (at most 2.5 apart) put two on it.
_LOG_SPAN = 6.0


def log_limits(low: float, high: float) -> tuple[float, float]:
    """A log axis's ends for values from `low` to `high`: half as far again past each, and no
    narrower than `_LOG_SPAN`, widened evenly about the middle."""
    low, high = low / 1.5, high * 1.5
    if high / low < _LOG_SPAN:
        middle = math.sqrt(low * high)
        low, high = middle / math.sqrt(_LOG_SPAN), middle * math.sqrt(_LOG_SPAN)
    return low, high


def _main_sequence(task: TaskSlice, settings: BaseModel) -> Figure:
    """Peak velocity against amplitude, both on log axes, of the declared detector's saccades in
    navy and its microsaccades in magenta (the one accent), each starting inside one of the
    task's trials."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from wl_xeval.figures import MAGENTA, NAVY, new_figure, no_data

    table = task.session.eye.detections[(settings.detector, settings.trace)]
    start = np.asarray(table["start_s"], dtype=float)
    size = np.asarray(table["amplitude_deg"], dtype=float)
    peak = np.asarray(table["peak_velocity_deg_s"], dtype=float)
    labels = np.asarray(table["label"], dtype=object)
    inside = np.zeros(len(start), dtype=bool)
    for low, high in zip(np.asarray(task.trials["start_s"], dtype=float), np.asarray(task.trials["stop_s"], dtype=float),
                         strict=True):
        inside |= (start >= low) & (start <= high)
    usable = inside & np.isfinite(size) & np.isfinite(peak) & (size > 0) & (peak > 0)
    micro = usable & np.isin(labels, list(settings.micro_labels))
    saccades = usable & (labels == "saccade") & ~micro
    fig = new_figure(5.6, 3.2)
    ax = fig.add_subplot()
    title = "Main sequence"
    ax.set_title(title)
    if not (micro.any() or saccades.any()):
        no_data(ax, "no saccades or microsaccades in this task's trials")
        return Figure(name="main_sequence", title=title, figure=fig,
                      alt="No saccade or microsaccade from the declared detector starts in this task's trials.")
    ax.scatter(size[saccades], peak[saccades], s=8, color=NAVY, linewidths=0,
               label=f"Saccades (n = {int(saccades.sum())})")
    ax.scatter(size[micro], peak[micro], s=8, color=MAGENTA, linewidths=0,
               label=f"Microsaccades (n = {int(micro.sum())})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    shown = usable & (micro | saccades)
    for axis, values, set_limits in ((ax.xaxis, size[shown], ax.set_xlim), (ax.yaxis, peak[shown], ax.set_ylim)):
        low, high = log_limits(float(values.min()), float(values.max()))
        set_limits(low, high)
        # Plain numbers (0.1, 1, 10), not powers of ten; at 1, 2 and 5 of each decade where the
        # axis spans under two decades, so a narrow one still reads; the minor ticks unlabeled.
        axis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0) if high / low < 100 else (1.0,)))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Amplitude (deg)")
    ax.set_ylabel("Peak velocity (deg/s)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.0, borderaxespad=0.0)
    alt = (f"The peak velocity of each saccade ({int(saccades.sum())}, navy) and microsaccade ({int(micro.sum())}, "
           f"magenta) the offline detector found in this task's trials against its amplitude, both on log axes.")
    return Figure(name="main_sequence", title=title, alt=alt, figure=fig)


def _course(pupil: Mapping, align: np.ndarray, low: float, high: float, rows: np.ndarray) -> np.ndarray:
    """Each of `rows`' trials' pupil in `COURSE_BIN_S` bins from `low` to `high` seconds around its
    `align`, the eyes averaged, each eye less its own baseline when one is declared; NaN where a
    bin holds no sample."""
    n_bins = max(1, math.ceil(round((high - low) / COURSE_BIN_S, 9)))
    out = np.full((len(rows), n_bins), np.nan)
    for place, row in enumerate(rows):
        per_eye = []
        for name, (times, values) in pupil["series"].items():
            offset = 0.0
            if pupil["baseline"] is not None:
                offset = pupil["baseline"][name][row]
                if not np.isfinite(offset):
                    continue
            a = np.searchsorted(times, align[row] + low, side="left")
            b = np.searchsorted(times, align[row] + high, side="left")
            bins = np.floor((times[a:b] - align[row] - low) / COURSE_BIN_S).astype(np.int64)
            keep = np.isfinite(values[a:b]) & (bins >= 0) & (bins < n_bins)
            total = np.bincount(bins[keep], weights=values[a:b][keep] - offset, minlength=n_bins)
            n = np.bincount(bins[keep], minlength=n_bins)
            per_eye.append(np.where(n > 0, total / np.maximum(n, 1), np.nan))
        out[place] = _mean_of_eyes(per_eye, n_bins)
    # To 9 decimals, as `reaction_times` rounds: a pupil that held still changes by 0, not by the
    # float noise of a mean less a mean, which a figure would draw under a "1e−16" multiplier.
    return np.round(out, 9)


def _course_figure(task: TaskSlice, settings: BaseModel, groups: list[tuple[tuple, Table]], labels: Sequence[str],
                   kept: tuple[str, ...], epochs: Mapping[str, Mapping], pupil: Mapping) -> Figure:
    """The pupil over time from the first epoch's code, a group's mean as a line and its standard
    error as a band, from the earliest start to the latest stop of the epochs sharing that code."""
    from wl_xeval.figures import HAIRLINE, SERIES_ON_PAPER, new_figure, no_data, phrase

    first = next(iter(epochs.values()))
    code = first["epoch"].align_code
    sharing = [held["epoch"] for held in epochs.values() if held["epoch"].align_code == code]
    low, high = min(epoch.start_s for epoch in sharing), max(epoch.stop_s for epoch in sharing)
    title = f"Pupil over time, {_by_title(kept)}"
    lines = []
    if pupil["values"] is not None:
        for (_, members), label in zip(groups, labels, strict=True):
            index = np.asarray(members["row"], dtype=int)
            course = _course(pupil, first["align"], low, high, index[np.isfinite(first["align"][index])])
            course = course[np.any(np.isfinite(course), axis=1)] if len(course) else course
            if len(course):
                lines.append((label, course))
    longest = max((len(_shown(label)) for label, _ in lines), default=0)
    fig = new_figure(max(5.6, 4.4 + 0.06 * longest), max(2.8, 1.4 + 0.17 * (len(lines) + 1)))
    ax = fig.add_subplot()
    ax.set_title(title)
    if pupil["values"] is None or not lines:
        said = "no pupil series in this file" if pupil["values"] is None else "no trial with a pupil to show"
        no_data(ax, said)
        return Figure(name="pupil_time_course", title=title, figure=fig,
                      alt=f"No pupil over time: {said}.")
    centers = (low + COURSE_BIN_S * (np.arange(lines[0][1].shape[1]) + 0.5)) * _MS
    for place, (label, course) in enumerate(lines):
        color = SERIES_ON_PAPER[place % len(SERIES_ON_PAPER)]
        dashes = _DASHES[(place // len(SERIES_ON_PAPER)) % len(_DASHES)]
        n = np.isfinite(course).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, np.nansum(course, axis=0) / np.maximum(n, 1), np.nan)
            spread = np.sqrt(np.where(n > 1, np.nansum((course - mean) ** 2, axis=0) / np.maximum(n - 1, 1), np.nan))
            half = CI_Z * spread / np.sqrt(np.maximum(n, 1))
        # The lab's uncertainty band: the mean's 95% interval in its line's color at `BAND_OPACITY`, no
        # outline (wl-style's BRAND.md section 4).
        ax.fill_between(centers, mean - half, mean + half, color=color, alpha=BAND_OPACITY, linewidth=0)
        ax.plot(centers, mean, color=color, linestyle=dashes, label=f"{_shown(label)} (n = {len(course)})")
    ax.axvline(0.0, color=HAIRLINE, linewidth=0.8, linestyle=(0, (2.0, 2.0)))
    ax.set_xlim(low * _MS, high * _MS)
    ax.set_xlabel(f"Time from code {code} (ms)\nline: the mean; band: its 95% interval")
    if pupil["baseline"] is not None:
        ax.set_ylabel(f"Pupil change from {phrase(settings.pupil_baseline)}\n({pupil['unit']})")
    else:
        ax.set_ylabel(f"Pupil ({pupil['unit']})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.5, borderaxespad=0.0)
    alt = (f"The pupil from {low * _MS:g} to {high * _MS:g} ms around code {code}, in {COURSE_BIN_S * _MS:g} ms "
           f"bins, one line a group of the trials ({_by_title(kept)}) at its mean"
           f"{', each trial less its own baseline' if pupil['baseline'] is not None else ''}; band: the mean's "
           f"95% interval ({CI_Z:g} standard errors); a dashed line at the code.")
    return Figure(name="pupil_time_course", title=title, alt=alt, figure=fig)
