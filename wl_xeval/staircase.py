"""The block `staircase`: how far a session went through a task's training stages, the path each
stage's staircase took, where it settled, and whether the full task ran.

**A stage is a block type**, and `stages` lists them easiest first, as a task's training
progression runs them (the pop-out's Alone, Fade-in, Crowd: wl-xcon's TSK-72, the PI's
"Automatic within a stage"). `stage_reached` is the index of the furthest stage any of the task's
trials ran in, so a session that fell back still reached where it went. A block type not among
`stages` counts toward none, and a note says so.

**A staircase steps one task setting in a stage** (`variables`: the block type, and the setting by
its own name, or its `setting_<name>` column's). Its path is the stage's stepped trials in trial
order, each at the setting's value as the trial ran (`TaskSlice.setting`: its own column, else its
condition's constant). A stepped trial is wl-preproc's `stepped == 1`: its outcome counted on its
block's staircase. A special trial, a value a person held, an outcome neither success nor failure,
or a frozen trial (`stepped == 0`), and a trial whose block has no staircase or whose line does not
say (`-1`), moved nothing; they are left out of the path, the rate and every staircase number.

**The last staircased stage** is the furthest of `stages` that names a setting in `variables` and
holds a stepped trial with a value. Its numbers are the session's: the value at its last stepped
trial (`stage_hardest_value`), the median of its last `settle_n` stepped trials' values
(`settled_value`, over fewer when it has fewer, its count `n_stepped_last`), and its reversals.
After a fall back, that is still the furthest stage's staircase, where the animal's hardest work
was. These are the plan's definitions; the median of the last trials is the plan's estimate of
where a staircase sits, not Levitt's mean of reversal midpoints.

**A reversal is a change in the direction the value moved**, a step of no change passed over
[@levitt1971transformed]: a transformed up-down staircase converges where a "down" sequence has
probability 0.5, near 79% correct for three-down, one-up (Sec. II.B; Table I, p. 471), which is
what `percent_correct_stepped` is read against. With equal steps, where a staircase settles
depends on its steps [@garciaperez1998forcedchoice]. A path's reversals are counted across every
block of its stage in trial order, as one path: in a training progression a stage the run returns
to resumes where its staircase was (wl-xcon's TSK-57, amended 2026-11-08), so a move between
visits is the staircase's own.

**The full task** is any trial drawn with the training switch at `full_value` (wl-preproc's
`shaping`: on, frozen or full). `stage_change_from_last` is `stage_reached` less the one in the
last earlier report that gave one, at this block's version.

**What cannot be read is noted, never raised** (the PI, 2026-10-11: warn, refuse rarely): a stage
in `variables` that is not one of `stages`, and a stepped stage whose setting is missing or is
text, give a note and no values.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figures are drawn by
functions that import `figures` when they are called.
"""

from __future__ import annotations

import dataclasses
import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wl_xeval.behavior_summary import fraction, in_trial_order
from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.session import SETTING_PREFIX
from wl_xeval.table import Table, natural, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["Staircase", "reversals"]


def _builders(text: str) -> str:
    return f"{text} The builder's default, not a decision of the PI's."


def reversals(values: Sequence[float]) -> int:
    """The changes of direction in `values`, a step of no change passed over
    [@levitt1971transformed]."""
    steps = [after - before for before, after in zip(values, values[1:]) if after != before]
    return sum(1 for first, second in zip(steps, steps[1:]) if (first > 0) != (second > 0))


def _number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


@dataclasses.dataclass(frozen=True)
class _Stage:
    """One of `stages`: its name, its setting (None without a staircase), its trials' count, and
    its stepped trials' ids, values (NaN where none) and whether each was correct."""

    name: str
    variable: str | None
    n: int
    ids: np.ndarray
    values: np.ndarray
    correct: np.ndarray

    @property
    def found(self) -> np.ndarray:
        return self.values[np.isfinite(self.values)]

    def settled(self, settle_n: int) -> float | None:
        last = self.values[-settle_n:]
        last = last[np.isfinite(last)]
        return float(np.median(last)) if last.size else None


class Staircase:
    """How far the session went through the task's stages, each stage's staircase path, where the
    last one settled, its reversals, the rate correct on stepped trials, and the full task."""

    name = "staircase"
    version = 1
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        stages: tuple[str, ...] = Field(min_length=1, description=(
            "The task's stages, as block types, easiest first; the task's own training progression."))
        variables: dict[str, str] = Field(default_factory=dict, description=(
            "Each staircased stage's block type, and the task setting its staircase steps, by the setting's own "
            "name."))
        settle_n: int = Field(default=20, ge=1, description=_builders(
            "The last stepped trials of the last staircased stage whose values' median is the settled value."))
        correct: tuple[str, ...] = Field(default=("correct",), description=(
            "The outcomes that are a staircase's success: wl-xcon's TSK-33, the PI's (correct is success)."))
        full_value: str = Field(default="full", description=(
            "The training switch's value (wl-preproc's `shaping`: on, frozen or full) on the full task."))

    metrics = {
        "stage_reached": Metric("stage", "The index in `stages` of the furthest stage a trial ran in.",
                                flaggable=False),
        "stage_hardest_value": Metric("setting's unit", "The setting's value at the last stepped trial of the last "
                                                        "staircased stage.", count="n_stepped_last"),
        "settled_value": Metric("setting's unit", "The median value of the last `settle_n` stepped trials of the "
                                                  "last staircased stage.", count="n_stepped_last"),
        "n_stepped_last": Metric("trials", "The stepped trials of the last staircased stage.", flaggable=False),
        "reversals": Metric("reversals", "The changes of direction in the last staircased stage's path.",
                            count="n_stepped_last"),
        "percent_correct_stepped": Metric("fraction", "Correct over the stepped trials of every stage.",
                                          count="n_stepped"),
        "n_stepped": Metric("trials", "The trials whose outcome counted on their block's staircase.",
                            flaggable=False),
        "full_task": Metric("0 or 1", "1 when any trial ran with the training switch at `full_value`, else 0.",
                            flaggable=False),
        "stage_change_from_last": Metric("stages", "`stage_reached` less the last earlier session's.",
                                         flaggable=False),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        task = dataclasses.replace(task, trials=in_trial_order(task.trials))
        trials = task.trials
        block_types = np.asarray(trials["block_type"], dtype=object)
        stepped = np.asarray(trials["stepped"], dtype=float) == 1
        correct = np.isin(np.asarray(trials["outcome"], dtype=object), list(settings.correct))
        notes = [f"variables: {stage!r} is not one of the stages, so its staircase is not read"
                 for stage in settings.variables if stage not in settings.stages]
        notes += [f"block type {block_type!r} is not one of the stages, so it counts toward none"
                  for block_type in sorted({plain(value) for value in block_types} - set(settings.stages),
                                           key=lambda value: (value is None, natural(value)))]

        values = np.full(len(trials), np.nan)
        stages = []
        for stage in settings.stages:
            rows = block_types == stage
            variable = settings.variables.get(stage)
            if variable is not None:
                read, note = _values(task, stage, variable, rows & stepped)
                values[rows] = read[rows]
                notes += note
            mask = rows & stepped
            stages.append(_Stage(stage, variable, int(rows.sum()), np.asarray(trials["trial_id"])[mask],
                                 values[mask], correct[mask]))

        reached = [index for index, stage in enumerate(stages) if stage.n]
        stage_reached = max(reached) if reached else None
        # A stage with no setting holds no value, so a stage with a value is staircased.
        staircased = [stage for stage in stages if stage.found.size]
        last = staircased[-1] if staircased else None
        n_stepped = int(stepped.sum())
        earlier = past.values(f"{self.name}.stage_reached", self.version, task.session.identity.session_datetime)
        shaping = np.asarray(trials["shaping"], dtype=object)
        metrics = {
            "stage_reached": stage_reached,
            "stage_hardest_value": float(last.found[-1]) if last else None,
            "settled_value": last.settled(settings.settle_n) if last else None,
            "n_stepped_last": len(last.values) if last else 0,
            "reversals": reversals(list(last.found)) if last else None,
            "percent_correct_stepped": fraction(int((correct & stepped).sum()), n_stepped),
            "n_stepped": n_stepped,
            "full_task": int(bool(np.any(shaping == settings.full_value))),
            "stage_change_from_last": (stage_reached - int(earlier[-1][1])
                                       if earlier and stage_reached is not None else None),
        }

        path = Table({"trial_id": np.asarray(trials["trial_id"])[stepped],
                      "block_type": _objects(block_types[stepped]),
                      "value": values[stepped],
                      "stepped": np.ones(n_stepped, dtype=np.int64),
                      "correct": correct[stepped]})
        summaries = [{"block_type": stage.name, "n": stage.n, "n_stepped": len(stage.values),
                      **({"first_value": float(stage.found[0]), "last_value": float(stage.found[-1]),
                          "settled_value": stage.settled(settings.settle_n),
                          "reversals": reversals(list(stage.found))}
                         if stage.found.size else {})} for stage in stages]
        columns = ("block_type", "n", "n_stepped", "first_value", "last_value", "settled_value", "reversals")
        # A count is written whole beside a stage without one (null), not as a float.
        per_stage = Table({name: _objects([row.get(name) for row in summaries]) if name == "reversals"
                           else [row.get(name) for row in summaries] for name in columns})
        past_stages = [value for _, value in earlier]
        figures = (_path(staircased, settings.settle_n), _over_sessions(settings.stages, past_stages, stage_reached))
        return BlockResult(metrics=metrics, tables={"path": path, "per_stage": per_stage}, figures=figures,
                           notes=tuple(notes))


def _objects(values) -> np.ndarray:
    """`values` as an object column: text stays text, a whole number whole and a missing one None."""
    out = np.empty(len(values), dtype=object)
    out[:] = list(values)
    return out


def _values(task: TaskSlice, stage: str, variable: str, stepped: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Each trial's value of the stage's setting, NaN where it has none, and a note when the stage's
    stepped trials hold no number of it."""
    read = task.setting(variable.removeprefix(SETTING_PREFIX))
    if read.dtype.kind == "f":
        values = read
    else:
        values = np.array([float(value) if _number(value) else np.nan for value in read], dtype=float)
    if not stepped.any() or np.isfinite(values[stepped]).any():
        return values, []
    held = [plain(value) for value in read[stepped] if plain(value) not in (None, "")]
    if held:
        return values, [f"variables: stage {stage!r} has setting {variable!r} that is not a number, so its path "
                        f"holds no values"]
    return values, [f"variables: stage {stage!r} has no setting {variable!r}, so its path holds no values"]


def _path(staircased: list[_Stage], settle_n: int) -> Figure:
    """One panel a staircased stage, top down in the stages' order, sharing the trial axis: the value
    over the stage's stepped trials as a step line, each trial a dot, correct in magenta (the one
    accent) and not correct open in navy, and the last stage's settled value dashed over the trials
    it is the median of."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import MAGENTA, NAVY, QUIET, TEAL_ON_PAPER, label, new_figure, no_data

    if not staircased:
        fig = new_figure(5.6, 2.2)
        no_data(fig.add_subplot(), "no stepped trials")
        return Figure(name="path", title="Staircase path, by stage", figure=fig,
                      alt="No stepped trials with a value in a staircased stage, so no staircase path.")
    longest = max(len(label(stage.variable)) for stage in staircased)
    # Wide enough for the y label's words beside the ticks, at about 0.06 inches a 7 pt character.
    fig = new_figure(max(6.0, 5.2 + 0.06 * longest), 0.7 + 1.6 * len(staircased))
    axes = fig.subplots(len(staircased), 1, sharex=True, squeeze=False)[:, 0]
    for ax, stage in zip(axes, staircased, strict=True):
        shown = np.isfinite(stage.values)
        ids, values, right = stage.ids[shown].astype(float), stage.values[shown], stage.correct[shown]
        ax.plot(ids, values, drawstyle="steps-post", color=QUIET, linewidth=0.8, zorder=1)
        if right.any():
            ax.scatter(ids[right], values[right], s=12, color=MAGENTA, linewidths=0, zorder=3)
        if (~right).any():
            ax.scatter(ids[~right], values[~right], s=12, facecolors="none", edgecolors=NAVY, linewidths=0.8,
                       zorder=2)
        ax.set_title(stage.name)
        ax.set_ylabel(label(stage.variable))
        span = values.max() - values.min()
        pad = 0.1 * span if span else max(0.5, 0.1 * abs(float(values[0])))
        ax.set_ylim(values.min() - pad, values.max() + pad)
        if np.all(values == np.round(values)):
            # A setting of whole numbers (the set size) is shown in whole numbers only.
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    last = staircased[-1]
    tail = last.values[-settle_n:]
    tail_ids = last.ids[-settle_n:][np.isfinite(tail)].astype(float)
    settled = last.settled(settle_n)
    axes[-1].plot([tail_ids[0], tail_ids[-1]], [settled, settled], color=TEAL_ON_PAPER, linewidth=1.0,
                  linestyle=(0, (3.0, 2.0)), zorder=4)
    axes[-1].set_xlabel("Trial")
    first = min(float(stage.ids[0]) for stage in staircased)
    final = max(float(stage.ids[-1]) for stage in staircased)
    axes[-1].set_xlim(first - 1.0, final + 1.0)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4, color=MAGENTA, markeredgewidth=0),
               Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="none",
                      markeredgecolor=NAVY, markeredgewidth=0.8),
               Line2D([], [], color=TEAL_ON_PAPER, linewidth=1.0, linestyle=(0, (3.0, 2.0)))]
    fig.legend(handles, ["Correct", "Not correct", f"Settled: median of the last {settle_n}"], loc="outside lower center",
               ncols=3, frameon=False, handlelength=2.0)
    named = ", ".join(f"{stage.name} ({label(stage.variable).lower()}, {len(stage.values)} stepped trials)"
                      for stage in staircased)
    alt = (f"The staircase's value over the stepped trials, one panel a stage: {named}. Each trial is a dot, "
           f"correct in magenta and not correct open; the last stage's settled value, {settled:g}, the median of "
           f"its last {settle_n} stepped trials, is a dashed line over them.")
    return Figure(name="path", title="Staircase path, by stage", alt=alt, figure=fig)


def _over_sessions(stages: Sequence[str], past: list[float], reached: int | None) -> Figure:
    """The stage reached in each earlier session, oldest first, in navy, and this one's in
    magenta (the one accent), each stage by its name."""
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import HAIRLINE, MAGENTA, NAVY, new_figure, no_data

    points = len(past) + (reached is not None)
    longest = max(len(stage) for stage in stages)
    # Wide enough for the stages' names beside the axis, at about 0.06 inches a 7 pt character.
    fig = new_figure(max(4.8, 3.6 + 0.06 * longest), max(2.4, 1.2 + 0.22 * len(stages)))
    ax = fig.add_subplot()
    if not points:
        no_data(ax, "no stage reached")
        return Figure(name="stages_over_sessions", title="Stage reached, over sessions", figure=fig,
                      alt="No stage reached in this session or an earlier one, so no stages to show.")
    series = [*past, *([reached] if reached is not None else [])]
    x = np.arange(1, len(series) + 1, dtype=float)
    ax.plot(x, series, color=HAIRLINE, linewidth=0.8, zorder=1)
    if past:
        ax.scatter(x[:len(past)], past, s=14, color=NAVY, linewidths=0, zorder=2)
    if reached is not None:
        ax.scatter([x[-1]], [reached], s=22, color=MAGENTA, linewidths=0, zorder=3)
    ax.set_yticks(range(len(stages)), list(stages))
    ax.set_ylim(-0.5, len(stages) - 0.5)
    ax.set_xlim(0.5, len(series) + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.set_xlabel("Session, oldest first")
    ax.set_title("Stage reached")
    this = f"this session's, {stages[reached]}, in magenta" if reached is not None else \
        "this session reached none of the stages"
    alt = (f"The stage reached in each of {len(past)} earlier sessions, oldest first, as dots joined by a line; "
           f"{this}. The stages up the side, easiest at the bottom: {', '.join(stages)}.")
    return Figure(name="stages_over_sessions", title="Stage reached, over sessions", alt=alt, figure=fig)
