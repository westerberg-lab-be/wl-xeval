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
trial (`stage_hardest_value`), its settled value (`settled_value`, below), its stepped trials'
count (`n_stepped_last`) and its reversals. After a fall back, that is still the furthest stage's
staircase, where the animal's hardest work was.

**The settled value is Levitt's estimate** (the decision, in the form of wl-xcon's
`docs/references/decisions.md`):
- *Decided:* 2026-12-06, the PI, answering wl-xeval's Task 13: Levitt's estimate, over the median
  of the last stepped trials the plan had, and "not enough reversals" when the staircase has not
  turned often enough.
- *Where:* `settled` here (`settled_value`, and `per_stage`'s `settled_value`).
- *Basis:* PI decision, on the method's own estimate [@levitt1971transformed]: the peaks and
  valleys of the runs (a run: steps in one direction only) are averaged, an even number of them,
  "equivalent to taking the midpoint of every second run" (p. 470, Sec. II.A, after Wetherill
  1963), and with a transformed rule "the midpoint of a run is an estimate of the 50% point of the
  transformed response curve" (p. 472, Sec. II.B), near 79% correct for three-down, one-up. So
  the value is the mean of the midpoints of pairs of reversals, the first `skip_reversals` left
  out and an unpaired last one with them. With fewer than `min_reversals` reversals, or no pair
  left, it is NaN, written null, with a note saying "not enough reversals", never the median of
  the last trials in its place. `skip_reversals` (2) and `min_reversals` (6) are engineering
  defaults, each with its reason in its setting's description.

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

**The stage bar is the rig's bar to move up** (`percent_correct_stage_bar`, over
`n_stage_bar` answers), the decision in the form of wl-xcon's `docs/references/decisions.md`:
- *Decided:* 2026-12-07, the PI, answering wl-xeval build 1's final review (I1): the pop-out's
  `stage_bar` expectation (75% of the last 50) counts only the answers given at the current
  stage's hardest step, as the rig does. Until then it read `behavior_summary`'s last 50 answers
  of the whole session, across every stage and step.
- *Where:* `_stage_bar` here; the expectation `stage_bar` in wl-xtasks'
  `tasks/popout_search/analysis.toml` reads it.
- *Basis:* PI decision, which is the rig's own bar (wl-xcon `paradigms` at `62edee3b`:
  `scheduler.Scheduler._bar` and `suggestion`, "Hardest step reached, 80% there"; `task.at_hardest`).
How it is read from the trials, each as the rig reads it:
- **the current stage** is the block type of the last trial that fed a bar, and its window is that
  stage's trailing visit, the trials since the run last entered it: the rig starts both windows
  afresh at a stage's entry. A trial drawn with the training switch frozen or on the full task
  (`shaping` other than on; a line from before the switch, none, is on) feeds no bar and ends no
  visit, as the rig's replay of a record passes over it (`taskd.went_on`);
- **an answer** is a trial whose outcome is one of `answered` (`behavior_summary.ANSWERED`, which
  is the rig's answers with the PI's `catch_break`), right when one of `correct`;
- **at the hardest step** is every trial of a stage without a staircase, and in a staircased stage
  a trial whose setting was at the stage's `hardest` value (to within 1e-9) or beyond it the
  harder way (`task.at_hardest`). A staircased stage whose hardest step is not declared has no
  bar, and a note says so;
- **a trial a person's live change eased** (the trials' `eased`, where they carry it) is left out,
  as the rig leaves it out of the bar to move up;
- the last `bar_n` such answers are counted, the stage's `move_up_window`.
What the trials do not carry, and so is not read: the rig also starts its windows afresh at a
person's hold or decline and at a run that does not go on from the last, and leaves out a trial
run at a chosen target position and, under its "first answers" setting, a repeat's answer. A
special trial is judged by its own value of the setting, where the rig reads its staircase's
level; the two differ only where a special kind sets the setting itself.

**What cannot be read is noted, never raised** (the PI, 2026-10-11: warn, refuse rarely): a stage
in `variables` that is not one of `stages`, and a stepped stage whose setting is missing or is
text, give a note and no values.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figures are drawn by
functions that import `figures` when they are called.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wl_xeval.behavior_summary import ANSWERED, CORRECT, fraction, in_trial_order
from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.session import SETTING_PREFIX
from wl_xeval.table import Table, natural, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["Staircase", "Hardest", "AT_HARDEST_TOLERANCE", "at_hardest", "reversal_points", "reversals",
           "settled"]

#: How near a stage's hardest value a trial's value is at it: wl-xcon's `task.at_hardest`'s 1e-9.
AT_HARDEST_TOLERANCE = 1e-9


def _builders(text: str) -> str:
    return f"{text} The builder's default, not a decision of the PI's."


def reversal_points(values: Sequence[float]) -> list[tuple[int, float]]:
    """Each change of direction in `values`, a step of no change passed over
    [@levitt1971transformed]: the index of the last value before the staircase turned, and that
    value, a peak or a valley."""
    # The index of each value that differs from the one before it (the first value too), and the
    # index of the last value of each level's stay.
    starts = [index for index in range(len(values)) if index == 0 or values[index] != values[index - 1]]
    ends = [*(start - 1 for start in starts[1:]), len(values) - 1]
    levels = [values[start] for start in starts]
    return [(ends[k], levels[k]) for k in range(1, len(levels) - 1)
            if (levels[k] > levels[k - 1]) != (levels[k + 1] > levels[k])]


def reversals(values: Sequence[float]) -> int:
    """The changes of direction in `values`, a step of no change passed over
    [@levitt1971transformed]."""
    return len(reversal_points(values))


def settled(values: Sequence[float], skip_reversals: int, min_reversals: int) -> tuple[float, str | None]:
    """Levitt's estimate over `values` [@levitt1971transformed, pp. 470, 472]: the mean of the
    midpoints of pairs of reversals, the first `skip_reversals` left out and an unpaired last one
    too; NaN, with the reason, under `min_reversals` reversals or with no pair left."""
    points = reversal_points(values)
    kept = points[skip_reversals:]
    kept = kept[:len(kept) - len(kept) % 2]
    if len(points) < min_reversals or not kept:
        return math.nan, (f"not enough reversals: {len(points)}, and the estimate needs at least "
                          f"{max(min_reversals, skip_reversals + 2)}")
    return math.fsum(value for _, value in kept) / len(kept), None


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

    @property
    def found_ids(self) -> np.ndarray:
        return self.ids[np.isfinite(self.values)]

    def settled(self, settings: BaseModel) -> tuple[float, str | None]:
        return settled(list(self.found), settings.skip_reversals, settings.min_reversals)

    def used(self, settings: BaseModel) -> np.ndarray:
        """The trial ids of the reversals the settled value averages, empty where there is none."""
        value, _ = self.settled(settings)
        if math.isnan(value):
            return np.array([], dtype=float)
        kept = reversal_points(list(self.found))[settings.skip_reversals:]
        kept = kept[:len(kept) - len(kept) % 2]
        return self.found_ids[[index for index, _ in kept]].astype(float)


class Hardest(BaseModel):
    """A staircased stage's hardest step: its last level, and which way the setting is harder."""

    model_config = ConfigDict(extra="forbid")

    value: float = Field(description=(
        "The setting's value at the stage's hardest step: its staircase's last level, as the task declares it."))
    harder: Literal["higher", "lower"] = Field(description=(
        "Which way the setting makes the task harder: a value beyond `value` that way is at the hardest step too "
        "(wl-xcon's `task.at_hardest`)."))


def at_hardest(values: np.ndarray, hardest: Hardest) -> np.ndarray:
    """Each of `values` at `hardest`'s step, as wl-xcon's `task.at_hardest` judges it: equal to its
    value to within `AT_HARDEST_TOLERANCE`, or beyond it the harder way; a value that is no finite
    number never is."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    beyond = values > hardest.value if hardest.harder == "higher" else values < hardest.value
    with np.errstate(invalid="ignore"):
        return finite & ((np.abs(values - hardest.value) <= AT_HARDEST_TOLERANCE) | beyond)


class Staircase:
    """How far the session went through the task's stages, each stage's staircase path, where the
    last one settled, its reversals, the rate correct on stepped trials, and the full task."""

    name = "staircase"
    #: 3 since the stage bar (the PI, 2026-12-07) and a correct rejection being a staircase's
    #: success, as the rig's; 2 since `settled_value` became Levitt's estimate (the PI,
    #: 2026-12-06), the median of the last `settle_n` stepped trials before.
    version = 3
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        stages: tuple[str, ...] = Field(min_length=1, description=(
            "The task's stages, as block types, easiest first; the task's own training progression."))
        variables: dict[str, str] = Field(default_factory=dict, description=(
            "Each staircased stage's block type, and the task setting its staircase steps, by the setting's own "
            "name."))
        skip_reversals: int = Field(default=2, ge=0, description=(
            "The first reversals left out of the settled value. An engineering default, not a decision of the "
            "PI's: the first reversals are made on the way from the level a stage starts at, so they say more "
            "about the start than about where the staircase settles; two keep the pairs a peak and a valley "
            "each, as an even number of runs does, which Levitt recommends to reduce estimation bias "
            "[@levitt1971transformed, p. 470]."))
        min_reversals: int = Field(default=6, ge=1, description=(
            "The fewest reversals, the skipped ones included, with which the settled value is given; with "
            "fewer, it is not given (not enough reversals). An engineering default, not a decision of the "
            "PI's: Levitt recommends testing until at least six or eight reversals are obtained "
            "[@levitt1971transformed, p. 469, Sec. II.A], and six is the lower."))
        correct: tuple[str, ...] = Field(default=CORRECT, description=(
            "The outcomes that are a right answer, for the stepped trials' rate and the stage bar: wl-xcon's TSK-33, "
            "the PI's (correct is success), as the rig's staircase reads it (`task.RIGHT`: correct and "
            "correct_reject, which wl-xcon's codes mark correct too); `behavior_summary`'s default."))
        answered: tuple[str, ...] = Field(default=ANSWERED, description=(
            "The outcomes that are an answer, right or wrong, for the stage bar: `behavior_summary`'s default, the "
            "rig's bar's answers with a break on a catch trial a failure (the PI, 2026-12-07)."))
        hardest: dict[str, Hardest] = Field(default_factory=dict, description=(
            "Each staircased stage's hardest step, by its block type: the value of its setting there, and which "
            "way is harder. A stage without a staircase is at its hardest step on every trial."))
        units: dict[str, str] = Field(default_factory=dict, description=(
            "Each staircased setting's unit, by the setting's own name, as the task declares it (its setting's "
            "`unit` in wl-xtasks' `tasks/index.json`): the unit `stage_hardest_value` and `settled_value` are in, "
            "which the catalogue can only call the setting's. Shown beside the setting in the figures; a setting "
            "without one is shown by its name alone."))
        bar_n: int = Field(default=50, ge=1, description=(
            "How many of the current stage's last answers at its hardest step the stage bar counts: the task's "
            "`move_up_window` (the pop-out's 50, the PI's \"last 50\")."))
        full_value: str = Field(default="full", description=(
            "The training switch's value (wl-preproc's `shaping`: on, frozen or full) on the full task."))

    metrics = {
        "stage_reached": Metric("stage", "The index in `stages` of the furthest stage a trial ran in.",
                                flaggable=False),
        "stage_hardest_value": Metric("setting's unit", "The setting's value at the last stepped trial of the last "
                                                        "staircased stage.", count="n_stepped_last"),
        "settled_value": Metric("setting's unit", "Levitt's estimate in the last staircased stage: the mean of the "
                                                  "midpoints of pairs of reversals, the first `skip_reversals` left "
                                                  "out; null under `min_reversals` reversals.",
                                count="n_stepped_last"),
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
        "percent_correct_stage_bar": Metric("fraction", "The rig's bar to move up: correct over the current stage's "
                                                        "last `bar_n` answers at its hardest step.",
                                            count="n_stage_bar"),
        "n_stage_bar": Metric("answers", "The answers `percent_correct_stage_bar` is over: `bar_n`, or every answer "
                                         "at the current stage's hardest step when there are fewer.", flaggable=False),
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
        settled_value, why = last.settled(settings) if last else (None, None)
        if why:
            notes.append(f"settled_value: stage {last.name!r}: {why}")
        notes += [f"hardest: {stage!r} has no staircase in `variables`, so its hardest step is not read"
                  for stage in settings.hardest if stage not in settings.variables]
        bar_correct, bar_n, bar_notes = _stage_bar(trials, values, settings)
        notes += bar_notes
        earlier = past.values(f"{self.name}.stage_reached", self.version, task.session.identity.session_datetime)
        shaping = np.asarray(trials["shaping"], dtype=object)
        metrics = {
            "stage_reached": stage_reached,
            "stage_hardest_value": float(last.found[-1]) if last else None,
            "settled_value": settled_value,
            "n_stepped_last": len(last.values) if last else 0,
            "reversals": reversals(list(last.found)) if last else None,
            "percent_correct_stepped": fraction(int((correct & stepped).sum()), n_stepped),
            "n_stepped": n_stepped,
            "full_task": int(bool(np.any(shaping == settings.full_value))),
            "stage_change_from_last": (stage_reached - int(earlier[-1][1])
                                       if earlier and stage_reached is not None else None),
            "percent_correct_stage_bar": fraction(bar_correct, bar_n),
            "n_stage_bar": bar_n,
        }

        path = Table({"trial_id": np.asarray(trials["trial_id"])[stepped],
                      "block_type": _objects(block_types[stepped]),
                      "value": values[stepped],
                      "stepped": np.ones(n_stepped, dtype=np.int64),
                      "correct": correct[stepped]})
        summaries = [{"block_type": stage.name, "n": stage.n, "n_stepped": len(stage.values),
                      **({"first_value": float(stage.found[0]), "last_value": float(stage.found[-1]),
                          "settled_value": stage.settled(settings)[0],
                          "reversals": reversals(list(stage.found))}
                         if stage.found.size else {})} for stage in stages]
        columns = ("block_type", "n", "n_stepped", "first_value", "last_value", "settled_value", "reversals")
        # A count is written whole beside a stage without one (null), not as a float.
        per_stage = Table({name: _objects([row.get(name) for row in summaries]) if name == "reversals"
                           else [row.get(name) for row in summaries] for name in columns})
        past_stages = [value for _, value in earlier]
        figures = (_path(staircased, settings), _over_sessions(settings.stages, past_stages, stage_reached))
        return BlockResult(metrics=metrics, tables={"path": path, "per_stage": per_stage}, figures=figures,
                           notes=tuple(notes))


def _stage_bar(trials: Table, values: np.ndarray, settings: BaseModel) -> tuple[int, int, list[str]]:
    """**The stage bar** (the module's docstring): how many of the current stage's last `bar_n`
    answers at its hardest step were right, how many there are, and the notes on what could not be
    judged. `trials` are in trial order, and `values` each one's value of its stage's staircased
    setting (NaN where none)."""
    shaping = [plain(value) for value in trials["shaping"]]
    fed = np.array([value in ("on", None) for value in shaping], dtype=bool)
    if not len(fed):
        return 0, 0, []
    if not fed.any():
        return 0, 0, ["stage bar: no trial was drawn with the training switch on, so no answer fed a bar"]
    block_types = [plain(value) for value in trials["block_type"]]
    rows = np.flatnonzero(fed)
    current = block_types[rows[-1]]
    if current not in settings.stages:
        # A block type outside the stages is noted already, as counting toward none.
        return 0, 0, []
    visit = np.zeros(len(fed), dtype=bool)
    for row in rows[::-1]:
        if block_types[row] != current:
            break
        visit[row] = True
    variable = settings.variables.get(current)
    if variable is None:
        hardest = np.ones(len(fed), dtype=bool)
    elif current in settings.hardest:
        hardest = at_hardest(values, settings.hardest[current])
    else:
        return 0, 0, [f"stage bar: stage {current!r} steps {variable!r}, but `hardest` names no hardest step for it, "
                      "so no stage bar is judged"]
    eased = (np.array([bool(plain(value)) for value in trials["eased"]], dtype=bool) if trials.has("eased")
             else np.zeros(len(fed), dtype=bool))
    outcomes = np.asarray(trials["outcome"], dtype=object)
    answers = np.flatnonzero(visit & hardest & ~eased & np.isin(outcomes, list(settings.answered)))
    last = answers[max(0, len(answers) - settings.bar_n):]
    return int(np.isin(outcomes[last], list(settings.correct)).sum()), len(last), []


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


def _path(staircased: list[_Stage], settings: BaseModel) -> Figure:
    """One panel a staircased stage, top down in the stages' order, sharing the trial axis: the value
    over the stage's stepped trials as a step line, each trial a dot, correct in magenta (the one
    accent) and not correct open in navy, and the last stage's settled value, Levitt's estimate,
    dashed from the first reversal it averages to the last; with not enough reversals, no line, and
    the legend and the alt text say so."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import MAGENTA, NAVY, QUIET, TEAL_ON_PAPER, label, new_figure, no_data

    if not staircased:
        fig = new_figure(5.6, 2.2)
        ax = fig.add_subplot()
        ax.set_title("Staircase path, by stage")
        no_data(ax, "no stepped trials")
        return Figure(name="path", title="Staircase path, by stage", figure=fig,
                      alt="No stepped trials with a value in a staircased stage, so no staircase path.")
    def ylabel(variable: str) -> str:
        unit = settings.units.get(variable.removeprefix(SETTING_PREFIX))
        return label(variable) + (f" ({unit})" if unit else "")

    longest = max(len(ylabel(stage.variable)) for stage in staircased)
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
        ax.set_ylabel(ylabel(stage.variable))
        span = values.max() - values.min()
        pad = 0.1 * span if span else max(0.5, 0.1 * abs(float(values[0])))
        ax.set_ylim(values.min() - pad, values.max() + pad)
        if np.all(values == np.round(values)):
            # A setting of whole numbers (the set size) is shown in whole numbers only.
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    last = staircased[-1]
    value, why = last.settled(settings)
    used = last.used(settings)
    if used.size:
        axes[-1].plot([used[0], used[-1]], [value, value], color=TEAL_ON_PAPER, linewidth=1.0,
                      linestyle=(0, (3.0, 2.0)), zorder=4)
    axes[-1].set_xlabel("Trial")
    first = min(float(stage.ids[0]) for stage in staircased)
    final = max(float(stage.ids[-1]) for stage in staircased)
    axes[-1].set_xlim(first - 1.0, final + 1.0)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4, color=MAGENTA, markeredgewidth=0),
               Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="none",
                      markeredgecolor=NAVY, markeredgewidth=0.8)]
    texts = ["Correct", "Not correct"]
    if used.size:
        handles.append(Line2D([], [], color=TEAL_ON_PAPER, linewidth=1.0, linestyle=(0, (3.0, 2.0))))
        texts.append("Settled: mean of reversal midpoints")
    else:
        handles.append(Line2D([], [], linestyle="none"))
        texts.append("Not settled: not enough reversals")
    fig.legend(handles, texts, loc="outside lower center", ncols=3, frameon=False, handlelength=2.0)
    named = ", ".join(f"{stage.name} ({label(stage.variable).lower()}, {len(stage.values)} stepped trials)"
                      for stage in staircased)
    if used.size:
        said = (f"the last stage's settled value, {value:g}, the mean of the midpoints of {used.size // 2} pairs of "
                f"reversals (the first {settings.skip_reversals} left out), is a dashed line from the first of those "
                f"reversals to the last.")
    else:
        said = f"the last stage has no settled value: {why}."
    alt = (f"The staircase's value over the stepped trials, one panel a stage: {named}. Each trial is a dot, "
           f"correct in magenta and not correct open; {said}")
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
