"""The block `reaction_times`: each answered trial's reaction time from wl-preproc's offline
saccade detection, beside the time the rig scored, and where the two disagree.

**Offline for everything** (the spec's call 1, the PI's rule): a trial's reaction time is the
start of the first offline detection, by `detector` on `trace`, that carries one of `labels` and
is at least `min_amplitude_deg` in size, from the go (`go_code`) to `max_rt_s` after it and
before the trial ends. A detection that starts before the go is no answer to it. wl-xeval reads
the detections and never recomputes them; with none from the declared detector on the declared
trace, the block skips and names those the file has.

**A reaction time that cannot be measured is counted, never dropped** (the plan's Review Focus 4).
Each considered trial (one that ended in `outcomes`) is a row of `per_trial`, and one without a
reaction time says why in `missing`: `"no_go"` (the go's code is not in the trial), `"eye_lost"`
(the go falls in a stretch wl-preproc's validity mask marked, a blink, an invalid or a lost one, on
an eye the trace reads, so where the eye was at the go is not known) or `"no_saccade"` (nothing
in the window). `share_missing` is their share of the considered trials.

**The rig's reaction time** is from the go to the first `rig_onset_code` at or after it, in the
trial. Where the two are compared (`rig_onset_code` declared, the go found and the eye seen at
it), `disagreement` is `"timing"` (both found a saccade, more than `disagree_s` apart), `"none"`
(both, within it), `"offline_only"`, `"rig_only"` or `"neither"`; a trial not compared has none.
`share_disagree` is timing, offline-only and rig-only over the trials compared, "neither" an
agreement: both say the animal did not answer in the window.

**What the defaults rest on** (each a setting a declaration may change):
- `detector`: Engbert-Kliegl, the detector wl-xcon's online saccade detection mirrors (wl-xcon's
  decision EYE-19, the PI's, on [@engbert2003microsaccades]), so the offline and the rig's
  reaction times come from one method; the builder's default.
- `trace`, `labels`, `min_amplitude_deg` (1 degree, above the microsaccade range wl-xeval's
  synthetic eye draws), `max_rt_s`, `outcomes`, `disagree_s` and `floor_s`: the builder's
  engineering defaults, not decisions of the PI's and not measurements. A declaration that judges
  an expectation on one of them cites its own basis (the plan's pop-out declaration, T13).
- The percentiles are numpy's `linear` method, named in the call (`PERCENTILE_METHOD`).
- The slope is a least-squares line (`numpy.polyfit`, degree 1) through each level's median, over
  the trials matching `slope_where`, given two levels or more holding a reaction time.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figures are drawn by
functions that import `figures` when they are called.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wl_xeval.behavior_summary import fraction, group_labels, in_trial_order, part_labels, present_columns, value_text
from wl_xeval.blocks import BlockResult, Figure, Metric, Skip
from wl_xeval.outcome_grid import key_part, object_column, whole_numbers
from wl_xeval.session import key_column
from wl_xeval.table import Table, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["ReactionTimes", "DISAGREEMENTS", "MISSING", "UNSEEN", "TRACE_EYES", "PERCENTILES", "PERCENTILE_METHOD",
           "offline_rt", "first_at_or_after", "slope"]

#: How the offline and the rig's reaction times compare, on a trial where they are compared.
DISAGREEMENTS = ("none", "timing", "offline_only", "rig_only", "neither")
#: The kinds of disagreement `share_disagree` counts.
DISAGREE = ("timing", "offline_only", "rig_only")
#: Why a considered trial has no offline reaction time.
MISSING = ("no_go", "eye_lost", "no_saccade")
#: The labels of wl-preproc's validity mask (`nwb/eye.py`, `eye_validity_<eye>`, at `aa743b5`):
#: a stretch under any of them leaves where the eye was not known.
UNSEEN = ("blink", "invalid", "lost")
#: The eyes each trace reads; a trace not named here (the both-eyes `conjunction`) reads both.
TRACE_EYES = {"left": ("left",), "right": ("right",)}
#: The percentiles of `by_group`, and numpy's method for them, its default, named.
PERCENTILES = (10, 25, 50, 75, 90)
PERCENTILE_METHOD = "linear"

#: Each group's line style in the distributions, in turn once the lab's six colors are used.
_DASHES = ("-", "--", ":", "-.")
#: Seconds to the milliseconds the figures show.
_MS = 1000.0
#: The decimals of a second a reaction time keeps: a difference of two session times carries the
#: floating point's noise (0.08 s after a go reads 0.0799999...), which would move a time at a
#: bound across it. A nanosecond is far below any tracker's sample; an engineering default.
DECIMALS = 9
#: Each box's height, of the space between two groups.
_BOX = 0.55
#: A time axis's end: a little past its largest time, and no less than this many milliseconds, so
#: an axis of times that are all 0 is still an axis.
_AXIS_MS = 100.0


def _axis_end(values_ms) -> float:
    return max(_AXIS_MS, 1.08 * float(np.max(values_ms)))


def _builders(text: str) -> str:
    return f"{text} The builder's default, not a decision of the PI's."


class ReactionTimes:
    """Each answered trial's reaction time from the offline detection, its spread by group, the
    share too fast to be an answer, the slope over a setting, and how the rig's scoring compares."""

    name = "reaction_times"
    version = 1
    needs = frozenset({"trials", "events", "eye_events"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        go_code: int = Field(ge=0, description="The go's event code, from which a reaction time runs. Required: "
                                               "the task declares it (wl-xcon's GO_CUE is 4139).")
        rig_onset_code: int | None = Field(
            default=None, ge=0, description=_builders(
                "The event code the rig strobes at the saccade's onset as it scored it (wl-xcon's SACCADE_ONSET is "
                "4098); none, and nothing is compared with the rig."))
        detector: str = Field(default="engbert_kliegl", description=_builders(
            "The offline detector whose saccades are read: Engbert-Kliegl, which wl-xcon's online detection "
            "mirrors (its decision EYE-19, on [@engbert2003microsaccades])."))
        trace: str = Field(default="conjunction", description=_builders(
            "The trace the detector ran on: left, right or conjunction (both eyes together)."))
        labels: tuple[str, ...] = Field(default=("saccade",), description=_builders(
            "The detection labels that may be an answer."))
        min_amplitude_deg: float = Field(default=1.0, ge=0.0, description=_builders(
            "The smallest detection, in degrees, that may be an answer; smaller ones are passed over."))
        max_rt_s: float = Field(default=1.0, gt=0.0, description=_builders(
            "The window after the go, in seconds, in which an answer is looked for."))
        outcomes: tuple[str, ...] = Field(default=("correct",), description=_builders(
            "The outcomes of the trials considered."))
        by: tuple[str, ...] = Field(default=(), description=_builders(
            "The keys the groups are made by, each a trial column or a task setting by its own name; none, and "
            "every considered trial is one group."))
        disagree_s: float = Field(default=0.020, ge=0.0, description=_builders(
            "How far apart, in seconds, the offline and the rig's reaction times may be and still agree."))
        floor_s: float = Field(default=0.080, ge=0.0, description=_builders(
            "Reaction times under this, in seconds, are counted in share_below_floor."))
        slope_by: str | None = Field(default=None, description=_builders(
            "The key of numbers (the set size) the slope is over, a trial column or a task setting by its own "
            "name; none, and there is no slope."))
        slope_where: dict[str, str] = Field(default_factory=dict, description=_builders(
            "The trials the slope is over: each key's value, as text, equal to the one given."))

    metrics = {
        "median_rt_s": Metric("s", "The median offline reaction time over the considered trials that have one.",
                              count="n_rt"),
        "n_rt": Metric("trials", "The considered trials with an offline reaction time.", flaggable=False),
        "share_missing": Metric("fraction", "The considered trials with no offline reaction time (no go, the eye "
                                            "not seen at the go, or no saccade in the window).", count="n_considered"),
        "n_considered": Metric("trials", "The trials that ended in one of `outcomes`.", flaggable=False),
        "share_below_floor": Metric("fraction", "The offline reaction times under `floor_s`.", count="n_rt"),
        "share_disagree": Metric("fraction", "The trials compared whose offline and rig reaction times differ by "
                                             "more than `disagree_s`, or where only one of the two found a saccade.",
                                 count="n_compared"),
        "n_compared": Metric("trials", "The considered trials compared with the rig: `rig_onset_code` declared, "
                                       "the go found and the eye seen at it.", flaggable=False),
        "slope_s_per_item": Metric("s per item", "The least-squares slope of the median reaction time over "
                                                 "`slope_by`, over the trials matching `slope_where`.",
                                   flaggable=False, count="n_rt"),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        detections = _detections(task, settings)
        trials = in_trial_order(task.trials)
        trials = trials.where(np.isin(np.asarray(trials["outcome"], dtype=object), list(settings.outcomes)))
        ids = np.asarray(trials["trial_id"])
        go = first_at_or_after(task.events, settings.go_code, ids, np.full(len(ids), -np.inf))
        unseen = _unseen(task, settings.trace, go)
        rts, missing = offline_rt(detections, settings, go, np.asarray(trials["stop_s"], dtype=float), unseen)
        notes: list[str] = []
        if settings.rig_onset_code is None:
            rig = np.full(len(ids), np.nan)
            notes.append("rig_onset_code is not declared, so no trial is compared with the rig's scoring")
        else:
            rig = np.round(first_at_or_after(task.events, settings.rig_onset_code, ids, go) - go, DECIMALS)
        compared = settings.rig_onset_code is not None
        disagreement = [_disagreement(rt, rig_rt, why, settings.disagree_s, compared)
                        for rt, rig_rt, why in zip(rts, rig, missing, strict=True)]

        trials, kept, by_notes = present_columns(trials, settings.by, task.session.conditions)
        notes += by_notes
        whole = {name: whole_numbers(trials[name]) for name in kept}
        per_trial = Table({
            "trial_id": ids,
            **{name: object_column([key_part(value, whole[name]) for value in trials[name]]) for name in kept},
            "go_s": go, "offline_rt_s": rts, "rig_rt_s": rig, "difference_s": np.round(rts - rig, DECIMALS),
            "disagreement": object_column(disagreement), "missing": object_column(missing)})

        found = rts[np.isfinite(rts)]
        n_compared = sum(kind is not None for kind in disagreement)
        the_slope, slope_notes = slope(trials, rts, settings.slope_by, settings.slope_where, task.session.conditions)
        notes += slope_notes
        metrics = {
            "median_rt_s": float(np.median(found)) if found.size else None,
            "n_rt": int(found.size),
            "share_missing": fraction(len(ids) - int(found.size), len(ids)),
            "n_considered": len(ids),
            "share_below_floor": fraction(int((found < settings.floor_s).sum()), int(found.size)),
            "share_disagree": fraction(sum(kind in DISAGREE for kind in disagreement), n_compared),
            "n_compared": n_compared,
            "slope_s_per_item": the_slope,
        }

        groups = per_trial.groups(kept)
        labels = group_labels([key for key, _ in groups])
        # The keys are `per_trial`'s, already as written (whole numbers whole).
        group_rows = [{**dict(zip(kept, key, strict=True)), "group_label": text,
                       "n_considered": len(rows), **_spread(np.asarray(rows["offline_rt_s"], dtype=float))}
                      for (key, rows), text in zip(groups, labels, strict=True)]
        by_group = Table({name: object_column([row[name] for row in group_rows]) if name in kept else
                          [row[name] for row in group_rows]
                          for name in (*kept, "group_label", "n_considered", "n", *(f"p{p}" for p in PERCENTILES),
                                       "mean")})

        figures = (_distributions(groups, labels, kept, settings.floor_s), _boxes(group_rows, kept),
                   _offline_vs_rig(per_trial, settings.disagree_s, compared))
        return BlockResult(metrics=metrics, tables={"per_trial": per_trial, "by_group": by_group},
                           figures=figures, notes=tuple(notes))


def _detections(task: TaskSlice, settings: BaseModel) -> np.ndarray:
    """The start of each detection that may be an answer, sorted; `Skip` when the file holds none
    from the declared detector on the declared trace."""
    eye = task.session.eye
    held = sorted(eye.detections) if eye is not None else []
    if (settings.detector, settings.trace) not in held:
        have = ", ".join(f"{detector}/{trace}" for detector, trace in held) or "none"
        raise Skip(f"no detections from {settings.detector} on {settings.trace}; this file has: {have}")
    table = eye.detections[(settings.detector, settings.trace)]
    labels = np.isin(np.asarray(table["label"], dtype=object), list(settings.labels))
    amplitude = np.asarray(table["amplitude_deg"], dtype=float)
    # NaN compares false, so a detection whose size is not measured is no answer.
    keep = labels & (amplitude >= settings.min_amplitude_deg)
    return np.sort(np.asarray(table["start_s"], dtype=float)[keep])


def first_at_or_after(events: Table, code: int, trial_ids: np.ndarray, after: np.ndarray) -> np.ndarray:
    """For each of `trial_ids`, the first time of event `code` in that trial at or after its
    `after`; NaN where there is none (or `after` is NaN)."""
    coded = events.where(np.asarray(events["code"]) == code)
    times: dict[int, list[float]] = {}
    for trial_id, time_s in zip(coded["trial_id"], coded["time_s"], strict=True):
        times.setdefault(int(trial_id), []).append(float(time_s))
    out = np.full(len(trial_ids), np.nan)
    for row, (trial_id, start) in enumerate(zip(trial_ids, after, strict=True)):
        later = [time_s for time_s in times.get(int(trial_id), ()) if time_s >= start]
        if later:
            out[row] = min(later)
    return out


def _unseen(task: TaskSlice, trace: str, go: np.ndarray) -> np.ndarray:
    """Whether each go falls in a stretch the validity mask marked (`UNSEEN`) on an eye `trace`
    reads."""
    validity = task.session.eye.validity
    out = np.zeros(len(go), dtype=bool)
    for eye in TRACE_EYES.get(trace, ("left", "right")):
        if eye not in validity:
            continue
        table = validity[eye]
        marked = np.isin(np.asarray(table["label"], dtype=object), list(UNSEEN))
        for start, stop in zip(np.asarray(table["start_s"], dtype=float)[marked],
                               np.asarray(table["stop_s"], dtype=float)[marked], strict=True):
            out |= (go >= start) & (go <= stop)
    return out


def offline_rt(starts: np.ndarray, settings: BaseModel, go: np.ndarray, stop: np.ndarray, unseen: np.ndarray
               ) -> tuple[np.ndarray, list[str | None]]:
    """Each trial's offline reaction time, the first of `starts` from its go to `max_rt_s` after it
    and no later than its `stop`, NaN where there is none; and why there is none (`MISSING`)."""
    rts = np.full(len(go), np.nan)
    missing: list[str | None] = []
    for row, (go_s, stop_s, lost) in enumerate(zip(go, stop, unseen, strict=True)):
        if not np.isfinite(go_s):
            missing.append("no_go")
            continue
        if lost:
            missing.append("eye_lost")
            continue
        first = int(np.searchsorted(starts, go_s, side="left"))
        if first < len(starts) and starts[first] <= min(go_s + settings.max_rt_s, stop_s):
            rts[row] = round(float(starts[first] - go_s), DECIMALS)
            missing.append(None)
        else:
            missing.append("no_saccade")
    return rts, missing


def _disagreement(rt: float, rig_rt: float, missing: str | None, disagree_s: float, compared: bool) -> str | None:
    """How a trial's two reaction times compare (`DISAGREEMENTS`); None where they are not."""
    if not compared or missing in ("no_go", "eye_lost"):
        return None
    offline, rig = bool(np.isfinite(rt)), bool(np.isfinite(rig_rt))
    if offline and rig:
        return "timing" if abs(round(rt - rig_rt, DECIMALS)) > disagree_s else "none"
    if offline:
        return "offline_only"
    return "rig_only" if rig else "neither"


def _spread(rts: np.ndarray) -> dict[str, float | int | None]:
    """A group's reaction times: how many, `PERCENTILES` (numpy's `linear` method) and the mean."""
    found = rts[np.isfinite(rts)]
    if not found.size:
        return {"n": 0, **{f"p{p}": None for p in PERCENTILES}, "mean": None}
    values = np.percentile(found, PERCENTILES, method=PERCENTILE_METHOD)
    return {"n": int(found.size), **{f"p{p}": float(value) for p, value in zip(PERCENTILES, values, strict=True)},
            "mean": float(np.mean(found))}


def slope(trials: Table, rts: np.ndarray, by: str | None, where: Mapping[str, str],
          conditions: Mapping[str, Mapping[str, object]]) -> tuple[float | None, list[str]]:
    """The least-squares slope of the median reaction time over the numbers in key `by`, over
    the trials whose keys in `where` read as given: as the value's text (`value_text`) or as its
    label among the column's values (`part_labels`, so `odd_color = "blue"` finds a blue Disc); None, with a note,
    where fewer than two levels hold a reaction time. Each key is a trial column or a task setting
    by its own name, as a `by` key is (`session.key_column`)."""
    if by is None:
        return None, []
    columns = {}
    for name in (by, *where):
        found = key_column(trials, name, conditions)
        if found is None:
            return None, [f"slope: the trials have no column or setting {name!r}, so there is no slope"]
        columns[name] = found[1]
    mask = np.isfinite(rts)
    for name, wanted in where.items():
        mask &= np.array([wanted in (value_text(value), text)
                          for value, text in zip(columns[name], part_labels(list(columns[name])), strict=True)],
                         dtype=bool)
    levels: dict[float, list[float]] = {}
    for value, rt in zip(columns[by][mask], rts[mask], strict=True):
        value = plain(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            levels.setdefault(float(value), []).append(float(rt))
    if len(levels) < 2:
        held = "one level" if levels else "no level"
        return None, [f"slope: {held} of {by!r} holds a reaction time, and a slope takes two or more"]
    x = sorted(levels)
    medians = [float(np.median(levels[level])) for level in x]
    return float(np.polyfit(x, medians, 1)[0]), []


def _by_title(kept: Sequence[str]) -> str:
    from wl_xeval.figures import names

    return f"by {names(kept)}" if kept else "all trials"


def _distributions(groups: list[tuple[tuple, Table]], labels: Sequence[str], kept: tuple[str, ...],
                   floor_s: float) -> Figure:
    """One empirical cumulative distribution of the offline reaction times a group, named by its
    label (`group_labels`), and the floor."""
    from wl_xeval.figures import HAIRLINE, SERIES_ON_PAPER, ecdf, new_figure, no_data

    shown = [(text, np.asarray(rows["offline_rt_s"], dtype=float)) for text, (_, rows) in zip(labels, groups,
                                                                                              strict=True)]
    shown = [(text, rts[np.isfinite(rts)]) for text, rts in shown]
    entries = sum(1 for _, rts in shown if rts.size) + 1
    longest = max((len(text) for text, rts in shown if rts.size), default=0)
    # Wide enough for the legend beside the axes, at about 0.06 inches a 7 pt character.
    fig = new_figure(max(5.2, 4.0 + 0.06 * longest), max(2.6, 1.3 + 0.17 * entries))
    ax = fig.add_subplot()
    ax.set_title(f"Reaction times, {_by_title(kept)}")
    drawn = 0
    for text, rts in shown:
        if not rts.size:
            continue
        colors = len(SERIES_ON_PAPER)
        ecdf(ax, rts * _MS, color=SERIES_ON_PAPER[drawn % colors], label=f"{text} (n = {rts.size})")
        ax.lines[-1].set_linestyle(_DASHES[(drawn // colors) % len(_DASHES)])
        drawn += 1
    if not drawn:
        no_data(ax, "no reaction times")
    else:
        ax.axvline(floor_s * _MS, color=HAIRLINE, linewidth=0.8, linestyle=(0, (2.0, 2.0)),
                   label=f"Floor ({floor_s * _MS:g} ms)")
        ax.set_xlim(0.0, _axis_end([floor_s * _MS, *(float(rts.max()) * _MS for _, rts in shown if rts.size)]))
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Reaction time (ms)")
        ax.set_ylabel("Fraction of trials")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=2.0, borderaxespad=0.0)
    alt = (f"The cumulative distribution of the offline reaction times, one step line a group of the trials "
           f"({_by_title(kept)}; {drawn} with a reaction time), from 0 to 1, with the floor of "
           f"{floor_s * _MS:g} ms as a dashed line." if drawn else "No offline reaction times, so no distributions.")
    return Figure(name="distributions", title=f"Distributions of the reaction times, {_by_title(kept)}", alt=alt,
                  figure=fig)


def _boxes(group_rows: list[dict], kept: tuple[str, ...]) -> Figure:
    """One horizontal box a group, top to bottom, drawn from `by_group`'s own percentiles: the box
    from the 25th to the 75th, the line at the median, the whiskers at the 10th and the 90th."""
    from matplotlib.patches import Rectangle

    from wl_xeval.figures import NAVY, PAPER, new_figure, no_data

    labels = [f"{row['group_label']} (n = {row['n']})" for row in group_rows]
    # Wide enough for the labels beside the boxes and the two-line axis label under them, at about
    # 0.06 inches a 7 pt character; with no box drawn no label is shown, so none widens it.
    shown = labels if any(row["n"] for row in group_rows) else []
    fig = new_figure(max(4.8, 3.6 + 0.06 * max(map(len, shown), default=0)), 1.5 + 0.32 * max(1, len(group_rows)))
    ax = fig.add_subplot()
    ax.set_title(f"Reaction times, {_by_title(kept)}")
    boxed = [(position, row) for position, row in enumerate(group_rows) if row["n"]]
    if not boxed:
        no_data(ax, "no reaction times")
    else:
        # Drawn from the table's numbers, not `bxp`: matplotlib 3.11 deprecates its `vert` argument
        # (its own warning, seen in this build), and `pyproject.toml` allows matplotlib from 3.8.
        half = _BOX / 2
        for position, row in boxed:
            p10, p25, p50, p75, p90 = (row[f"p{p}"] * _MS for p in PERCENTILES)
            ax.add_patch(Rectangle((p25, position - half), p75 - p25, _BOX, facecolor=PAPER, edgecolor=NAVY,
                                   linewidth=1.0))
            ax.plot([p50, p50], [position - half, position + half], color=NAVY, linewidth=2.0,
                    solid_capstyle="butt")
            for end, edge in ((p10, p25), (p90, p75)):
                ax.plot([end, edge], [position, position], color=NAVY, linewidth=1.0)
                ax.plot([end, end], [position - half / 2, position + half / 2], color=NAVY, linewidth=1.0)
        ax.set_xlim(0.0, _axis_end([row["p90"] * _MS for _, row in boxed]))
        ax.set_yticks(range(len(group_rows)), labels)
        ax.set_ylim(len(group_rows) - 0.4, -0.6)
        ax.set_xlabel("Reaction time (ms)\nbox: 25th to 75th percentile; whiskers: 10th to 90th")
    alt = (f"One horizontal box a group of the trials ({_by_title(kept)}; {len(boxed)} of {len(group_rows)} with a "
           f"reaction time): the box spans the 25th to the 75th percentile with a line at the median, and the "
           f"whiskers reach the 10th and the 90th." if boxed else "No offline reaction times, so no boxes.")
    return Figure(name="by_group", title=f"Reaction times as boxes, {_by_title(kept)}", alt=alt, figure=fig)


def _offline_vs_rig(per_trial: Table, disagree_s: float, compared: bool) -> Figure:
    """Each trial with both reaction times, the rig's across and the offline one up, the identity
    line, and those more than `disagree_s` apart in magenta, the one accent; the trials only one
    found a saccade in, counted in the legend."""
    from matplotlib.lines import Line2D

    from wl_xeval.figures import HAIRLINE, MAGENTA, NAVY, new_figure, no_data

    kinds = list(per_trial["disagreement"]) if len(per_trial) else []
    count = {kind: sum(1 for value in kinds if value == kind) for kind in DISAGREEMENTS}
    within = f"{disagree_s * _MS:g} ms"
    fig = new_figure(5.6, 3.2)
    ax = fig.add_subplot()
    ax.set_title("Offline against the rig's reaction time")
    both = np.isin(np.asarray(per_trial["disagreement"], dtype=object), ["none", "timing"]) if kinds else []
    if not compared:
        no_data(ax, "no rig onset code declared")
    elif not np.any(both):
        no_data(ax, "no trial with both reaction times")
    else:
        rig = np.asarray(per_trial["rig_rt_s"], dtype=float) * _MS
        offline = np.asarray(per_trial["offline_rt_s"], dtype=float) * _MS
        timing = np.asarray(per_trial["disagreement"], dtype=object) == "timing"
        agree = both & ~timing
        top = _axis_end(np.concatenate([rig[both], offline[both]]))
        ax.plot([0.0, top], [0.0, top], color=HAIRLINE, linewidth=0.8, linestyle=(0, (2.0, 2.0)))
        ax.scatter(rig[agree], offline[agree], s=10, color=NAVY, linewidths=0,
                   label=f"Within {within} (n = {count['none']})")
        ax.scatter(rig[timing], offline[timing], s=12, color=MAGENTA, linewidths=0,
                   label=f"More than {within} apart (n = {count['timing']})")
        handles, labels = ax.get_legend_handles_labels()
        for kind, text in (("offline_only", "Offline only"), ("rig_only", "Rig only"), ("neither", "Neither")):
            handles.append(Line2D([], [], linestyle="none"))
            labels.append(f"{text}: {count[kind]}")
        ax.set_xlim(0.0, top)
        ax.set_ylim(0.0, top)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Rig's reaction time (ms)")
        ax.set_ylabel("Offline reaction time (ms)")
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.04, 1.0), handlelength=1.0,
                  borderaxespad=0.0)
    alt = (f"Each trial with both reaction times as a point, the rig's across and the offline one up, with the "
           f"identity line: {count['none']} within {within} of each other, {count['timing']} further apart, in "
           f"magenta. A saccade only offline in {count['offline_only']}, only by the rig in {count['rig_only']}, by "
           f"neither in {count['neither']}." if compared else "No rig onset code declared, so nothing is compared.")
    return Figure(name="offline_vs_rig", title="Offline reaction times against the rig's", alt=alt, figure=fig)
