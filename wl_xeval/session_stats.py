"""The block `session_stats`: how many trials the task's runs held and how long they ran, the fluid
its trials commanded, its trials and rewards over time, and what the people at the rig did (their
acts on a setting, their pauses).

**The task's runs are its slice's** (`TaskSlice.run_numbers`): a run marked bad or not selected is
left out of every number here, as it is of the trials. `run_time_s` sums each run's stop less its
start, and `span_s` is the first run's start to the last run's stop, gaps between runs included;
both are how long the task ran, on the record's clock, and **neither is a claim about the system's
timing**. A run with no start or stop leaves both, and the rate over them, missing, with a note
naming it, never a sum that silently leaves it out.

**Fluid is commanded, not delivered** (the PI's rule, 2026-10-18): the delivered line is a count of
reward commands, and the fluid the animal received is a reservoir reading. **`fluid_commanded_ml`
agrees with wl-xcon's own total of fluid commanded** (the coordinator's ruling, 2026-12-06), which
adds each trial's `fluid_ml` and each manual reward's `ml` (`wl_xcon/resume.py`, `commanded`): it is
`fluid_trials_ml` plus `fluid_manual_ml`, both written beside it so the split stays visible. A
manual reward is a `reward` control given from the console, counted in the task's runs. A view
whose source carries no control record, or a manual reward that states no amount, leaves the
manual fluid and the total missing, with a note, never a total short by an unknown amount.
`n_rewarded` counts the trials that commanded any. A trial with no fluid recorded counts toward
neither its sum nor `n_rewarded`, with a note.

**A person's acts on a setting are counted as wl-preproc counts them** (its
`events/rigrecords.py::acts` at `aa743b5`, the requester's decision of 2026-11-07, its design spec
`2026-11-07-rig-record-fields-design.md` section 7): one an act id among the change rows of
`SETTING_KINDS`, a row with no id (written before wl-xcon's engine build C3) an act of its own. So
a revert's rows are one act, and a clear, a training switch, the rig's suggestion and a decline are
none. **A pause is a `pause` control a person sent**, the rig's own (`by_kind` `system`) left out
with a note, as wl-preproc's session listing counts `pauses` beside `system_pauses`
(`listing/entry.py`). Each counts the rows naming one of the task's runs; a row naming no run
counts toward no task, and a note says how many. A view whose source carries no such record
(`sim.py`'s sessions, a live stream) gives None, with a note, never 0; a rig record without the
file made none (`preproc.read_rig_session`).

**`over_time`** counts the trials started, and those rewarded, in each `bin_s` from the first run's
start (or the first trial's, when earlier or when no run is timed) to the last run's stop, so the
bins between runs show as empty. `bin_start_s` is each bin's start, in seconds from there. A trial
with no start time is left out of the bins, with a note. `bin_s`, five minutes, is the builder's
default.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figure is drawn by a
function that imports `figures` when it is called.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.table import Table, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["SessionStats", "SETTING_KINDS", "PAUSE", "SYSTEM", "REWARD", "acts"]

#: The change kinds that are a person's act on a setting: wl-preproc's `rigrecords.SETTING_KINDS`
#: at `aa743b5`, written out here because only `preproc.py` imports wl-preproc; a test holds the
#: two to one value.
SETTING_KINDS = ("set", "hand_back", "range", "revert", "form")
#: The control a pause is, and the sender that is the rig itself (wl-preproc's `nwb/rig_record.py`
#: controls table: `kind`, `by_kind` box, member or system).
PAUSE = "pause"
SYSTEM = "system"
#: A manual reward given from the console: a control whose own fields hold its `ml`
#: (wl-xcon's `ManualReward`; its `resume.py` adds them to the trials' fluid for its total).
REWARD = "reward"


def _builders(text: str) -> str:
    return f"{text} The builder's default, not a decision of the PI's."


def _count(n: int, one: str) -> str:
    return f"{n} {one if n == 1 else one + 's'}"


def _act_id(value: object) -> int | None:
    """A change row's act id, None where it has none (None, NaN, or the NWB's -1)."""
    value = plain(value)
    return None if value is None or value == -1 else int(value)


def acts(kinds: Sequence[object], changes: Sequence[object]) -> int:
    """A person's acts on a setting among change rows of `kinds` with act ids `changes`: one an id
    among rows of `SETTING_KINDS`, each row with none an act of its own (wl-preproc's
    `rigrecords.acts`)."""
    ids, alone = set(), 0
    for kind, change in zip(kinds, changes, strict=True):
        if plain(kind) not in SETTING_KINDS:
            continue
        act = _act_id(change)
        if act is None:
            alone += 1
        else:
            ids.add(act)
    return len(ids) + alone


class SessionStats:
    """The task's trials, runs, run time and span, rewarded trials and fluid commanded, its rate,
    the people's acts on a setting and their pauses, and trials and rewards over time."""

    name = "session_stats"
    version = 2
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        bin_s: float = Field(default=300.0, ge=1.0, description=_builders(
            "The width of each bin of `over_time`, in seconds; at least one."))

    metrics = {
        "total_trials": Metric("trials", "Every trial of the task's runs."),
        "n_runs": Metric("runs", "The task's runs analyzed.", flaggable=False),
        "run_time_s": Metric("s", "The sum of the task's runs' stop less start, on the record's clock: how long "
                                  "they ran, not a claim about the system's timing."),
        "span_s": Metric("s", "The first run's start to the last run's stop, gaps between runs included."),
        "n_rewarded": Metric("trials", "The trials that commanded fluid (`fluid_ml` above 0)."),
        "fluid_commanded_ml": Metric("mL", "The fluid commanded, not delivered (the delivered line counts reward "
                                           "commands, and the fluid received is a reservoir reading; the PI's rule, "
                                           "2026-10-18): the trials' and the manual rewards', as wl-xcon totals it."),
        "fluid_trials_ml": Metric("mL", "The sum of the trials' `fluid_ml`."),
        "fluid_manual_ml": Metric("mL", "The sum of the manual rewards' `ml`, given from the console in the task's "
                                        "runs."),
        "trials_per_min": Metric("trials/min", "Trials over the run time, in minutes.", count="total_trials"),
        "n_parameter_changes": Metric("acts", "A person's acts on a setting in the task's runs, as wl-preproc "
                                              "counts them: one an act, a revert's rows one."),
        "n_pauses": Metric("pauses", "The pauses a person sent in the task's runs, the rig's own left out."),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        trials = task.trials
        runs = _runs(task)
        notes: list[str] = []

        starts = np.asarray(runs["start_s"], dtype=float)
        stops = np.asarray(runs["stop_s"], dtype=float)
        lengths = stops - starts
        untimed = [int(number) for number, length in zip(runs["run_number"], lengths, strict=True)
                   if not np.isfinite(length)]
        run_time = span = None
        if untimed:
            notes.append(f"{_count(len(untimed), 'run')} ({', '.join(f'run {n}' for n in untimed)}) "
                         f"{'has' if len(untimed) == 1 else 'have'} no start or stop, so the run time, the span and "
                         f"the rate are not given")
        elif len(runs):
            run_time = float(lengths.sum())  # every length finite here
            span = float(stops.max() - starts.min())

        fluid = np.asarray(trials["fluid_ml"], dtype=float)
        if (missing := int((~np.isfinite(fluid)).sum())):
            notes.append(f"{_count(missing, 'trial')} {'has' if missing == 1 else 'have'} no fluid recorded, so "
                         f"{'it counts' if missing == 1 else 'they count'} toward neither the fluid nor the rewarded")
        rewarded = fluid > 0  # a missing fluid (NaN) is no reward
        total = len(trials)

        changes, change_notes = _in_runs(task.session.parameter_changes, task, "parameter change",
                                         "parameter-change record", "the acts on a setting")
        controls, control_notes = _in_runs(task.session.controls, task, "control", "control record",
                                           "the pauses and the manual rewards")
        notes += change_notes + control_notes
        n_pauses = manual = None
        if controls is not None:
            manual, note = _manual(controls)
            notes += note
            paused = np.asarray(controls["kind"], dtype=object) == PAUSE
            by_rig = paused & (np.asarray(controls["by_kind"], dtype=object) == SYSTEM)
            n_pauses = int((paused & ~by_rig).sum())
            if by_rig.any():
                notes.append(f"{_count(int(by_rig.sum()), 'pause')} the rig itself sent "
                             f"{'is' if by_rig.sum() == 1 else 'are'} not counted")

        metrics = {
            "total_trials": total,
            "n_runs": len(runs),
            "run_time_s": run_time,
            "span_s": span,
            "n_rewarded": int(rewarded.sum()),
            # fsum: a sum of 52 rewards of 0.1 mL is 5.2, not 5.1999999999999975.
            "fluid_commanded_ml": None if manual is None else math.fsum([*fluid[np.isfinite(fluid)], *manual]),
            "fluid_trials_ml": math.fsum(fluid[np.isfinite(fluid)]),
            "fluid_manual_ml": None if manual is None else math.fsum(manual),
            "trials_per_min": total / (run_time / 60.0) if run_time else None,
            "n_parameter_changes": None if changes is None else acts(changes["kind"], changes["change"]),
            "n_pauses": n_pauses,
        }

        in_run = np.asarray(trials["run_number"])
        per_run = Table({
            "run_number": np.asarray(runs["run_number"], dtype=np.int64),
            **{name: runs[name] for name in ("task_hash", "plan", "config", "stop_kind")},
            "trials": np.array([int((in_run == number).sum()) for number in runs["run_number"]], dtype=np.int64),
            "run_time_s": lengths,
        })
        over_time, note = _over_time(trials, rewarded, starts, stops, settings.bin_s)
        notes += note
        figure = _figure(over_time, settings.bin_s)
        return BlockResult(metrics=metrics, tables={"per_run": per_run, "over_time": over_time}, figures=(figure,),
                           notes=tuple(notes))


def _ml(detail: object) -> float | None:
    """A manual reward's `ml` from its control's own fields (JSON text), None where it states none."""
    try:
        value = json.loads(detail).get("ml") if isinstance(detail, str) else None
    except (ValueError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _manual(controls: Table) -> tuple[list[float] | None, list[str]]:
    """Each manual reward's `ml` in the task's runs, and a note; None, with the note, when one
    states no amount, since the total would then be short by an unknown amount."""
    hand = np.asarray(controls["kind"], dtype=object) == REWARD
    amounts = [_ml(detail) for detail in controls["detail"][hand]]
    if (unstated := sum(ml is None for ml in amounts)):
        return None, [f"{_count(unstated, 'manual reward')} of {len(amounts)} {'states' if unstated == 1 else 'state'} "
                      f"no amount, so the manual fluid and the fluid commanded are not given"]
    return amounts, []


def _runs(task: TaskSlice) -> Table:
    """The task's runs, as the session records them, in run order."""
    runs = task.session.runs
    mask = np.isin(np.asarray(runs["run_number"]), list(task.run_numbers))
    kept = runs.where(mask)
    order = np.argsort(np.asarray(kept["run_number"]), kind="stable")
    return Table({name: kept[name][order] for name in kept.columns})


def _in_runs(table: Table | None, task: TaskSlice, row: str, record: str, what: str
             ) -> tuple[Table | None, list[str]]:
    """The rows of `table` naming one of the task's runs, and the notes: one when the view carries
    no such record (`table` None), one for the rows naming no run."""
    if table is None:
        return None, [f"this file carries no {record}, so {what} are not counted"]
    numbers = np.asarray(table["run_number"], dtype=float)
    unnamed = int((~np.isfinite(numbers) | (numbers < 0)).sum())
    notes = [f"{_count(unnamed, row)} {'names' if unnamed == 1 else 'name'} no run, so "
             f"{'it counts' if unnamed == 1 else 'they count'} toward no task"] if unnamed else []
    return table.where(np.isin(numbers, list(task.run_numbers))), notes


def _over_time(trials: Table, rewarded: np.ndarray, starts: np.ndarray, stops: np.ndarray, bin_s: float
               ) -> tuple[Table, list[str]]:
    """The trials started, and those rewarded, in each `bin_s` from the first start to the last
    stop (the runs', else the trials' own), and a note for the trials with no start time."""
    times = np.asarray(trials["start_s"], dtype=float)
    timed = np.isfinite(times)
    notes = []
    if (untimed := int((~timed).sum())):
        notes.append(f"{_count(untimed, 'trial')} {'has' if untimed == 1 else 'have'} no start time, so "
                     f"over time leaves {'it' if untimed == 1 else 'them'} out")
    edges = np.concatenate([starts, stops, times])
    edges = edges[np.isfinite(edges)]
    if not timed.any() or not edges.size:
        return Table({"bin_start_s": np.zeros(0), "trials": np.zeros(0, dtype=np.int64),
                      "rewards": np.zeros(0, dtype=np.int64)}), notes
    origin = float(edges.min())
    n_bins = max(1, math.ceil((float(edges.max()) - origin) / bin_s))
    index = np.minimum(((times[timed] - origin) // bin_s).astype(np.int64), n_bins - 1)
    return Table({"bin_start_s": np.arange(n_bins, dtype=float) * bin_s,
                  "trials": np.bincount(index, minlength=n_bins),
                  "rewards": np.bincount(index[rewarded[timed]], minlength=n_bins)}), notes


def _bin(bin_s: float) -> str:
    """A bin's width as the figure says it: whole minutes in minutes, else seconds."""
    return f"{bin_s / 60:g} min" if bin_s % 60 == 0 else f"{bin_s:g} s"


def _figure(over_time: Table, bin_s: float) -> Figure:
    """Each bin's trials filled in navy, and the rewarded trials among them over them in magenta
    (the one accent), over minutes from the first run's start; counts tick in whole numbers."""
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import MAGENTA, NAVY, new_figure, no_data

    title = "Trials and rewards over time"
    fig = new_figure(6.0, 2.6)
    ax = fig.add_subplot()
    if not len(over_time):
        no_data(ax, "no timed trials")
        return Figure(name="over_time", title=title, figure=fig,
                      alt="No trial has a start time, so no trials or rewards over time.")
    # Filled steps, not bars: a long session in fine bins draws hundreds, which bars with gaps alias.
    edges = np.arange(len(over_time) + 1, dtype=float) * bin_s / 60.0
    counts = np.asarray(over_time["trials"])
    ax.stairs(counts, edges, fill=True, color=NAVY, linewidth=0, label="Trials")
    ax.stairs(np.asarray(over_time["rewards"]), edges, fill=True, color=MAGENTA, linewidth=0, label="Rewarded")
    # The steps' baseline holds the count axis at 0, its top 5% over the highest bin.
    ax.set_xlim(0.0, edges[-1])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.set_xlabel("Minutes from the first run's start")
    ax.set_ylabel(f"Trials per {_bin(bin_s)}")
    # The title first, then the legend under it, above the plot: padded clear of the legend's line.
    ax.set_title(title, pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, borderaxespad=0.1)
    alt = (f"The trials started in each {_bin(bin_s)} bin from the first run's start, "
           f"{_count(int(counts.sum()), 'trial')} in all over {_count(len(over_time), 'bin')}, filled in navy, with the "
           f"{int(np.sum(over_time['rewards']))} rewarded among them filled in magenta over them.")
    return Figure(name="over_time", title=title, alt=alt, figure=fig)
