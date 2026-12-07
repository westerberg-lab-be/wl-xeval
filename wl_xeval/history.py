"""The block `history`: the animal's sessions on the task since its first, each series a metric of
the task's other blocks, with its training steps marked (the spec's "History on the task", asked
for by the PI on 2026-12-06: across days, weeks, months and years, with training steps marked).

**A history is per session, oldest first, and as of its own session.** It holds every earlier
report of the animal on the task (`Past.sessions`, a replaced canonical counted once, the reports
dated after this one left out and counted), then this session. wl.works' day, week, month and year
views aggregate the `series` table (its ask W3); this block gives them each session.

**Each series is `<block>.<metric>`**, a metric of a block the declaration uses offline
(`History.use_problems`, which `declaration.check` calls). An earlier session's value is its
report's; this session's is its own block's, run before this one (`runs_last`: the runner runs
this block after the task's others and hands it their numbers as `past.this_session`). **A value
given at another version of its block is left out**, with a note, as flags leave it out: a version
is raised when a metric's meaning changes, so the two do not share an axis. `wlxe rerun` re-runs
those sessions under the current code. The version shown is this session's block's, else the
latest among the earlier sessions.

**A marker is a training step: wherever consecutive sessions differ** in one of `KINDS`:
- `stage`: the furthest stage reached, by its name (the `staircase` block's `stage_reached` in
  its own `stages`; a stage is a block type, wl-xcon's TSK-72);
- `config`: each of the task's runs' config and its version, as the run record names them;
- `task_version`: the task's content hashes (the report's `task_hashes`);
- `declaration_version`: the analysis declaration's version, which a threshold moves (spec, call 5);
- `full_task`: whether any trial ran the full task (the `staircase` block's `full_task`).
A session that cannot say a kind (no `staircase` numbers, or a report older than this block,
which records the config in its `series` table) neither makes nor hides a change: the next session
that says is compared with the last that said. The first session has no markers.

**A session is placed on its lab day**, the date its session id names (`YYYY-MM-DD_NN`, wl-xcon's
day, never converted to UTC): a session that runs past midnight UTC is drawn on the day the lab
ran it. Sessions of one day are drawn a fifth of a day apart in their id's order (`_SAME_DAY`). A
session whose id names no day is placed on its UTC date, and a note says so.

**Demos are left out** of the earlier sessions unless `include_demo` (the plan's Review Focus 2).
This session is always shown, a demo or not, and a note says when it is one.

**A side report's history** (`wlxe run --past-from DIR`, `past.this_session.side`) is the live
tree's past, read from DIR, then this session **marked partial**: `True` in the `series` table's
`partial` column (every other row `False`), drawn as an open magenta ring, keyed "This session
(partial)", and a note naming the runs it covers and those left out. wl-xpreproc writes a side
report for a request covering only some of a task's runs, which by the PI's ruling (2026-12-07)
never enters history or flags: `read_past` never reads a side report, so no later history shows it,
and the note says so. (The builder's call, asked for by wl-xpreproc's P3: what such a history
shows.)

**What a history reads is not listed among the manifest's inputs**: every earlier report would be,
and a long history would outgrow the manifest's bound. wl.works re-runs a file's history oldest
first (its W1), so each history reads the reports before it as they now are.

These choices are the plan's and the builder's engineering defaults; none rests on the literature.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4): the figure is drawn by a
function that imports it when called.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.session import is_name
from wl_xeval.table import Table, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past, PastSession
    from wl_xeval.report import BlockNumbers
    from wl_xeval.session import TaskSlice

__all__ = ["History", "KINDS", "KIND_LABELS", "MAX_SERIES", "STAIRCASE"]

#: What a marker can mark, in the order a session's markers are listed.
KINDS = ("stage", "config", "task_version", "declaration_version", "full_task")
#: Each kind as the figure labels it.
KIND_LABELS = {"stage": "Stage", "config": "Config", "task_version": "Task version",
               "declaration_version": "Analysis version", "full_task": "Full task"}
#: The most series one figure draws, a panel each: an engineering default, so the figure stays
#: readable and under its bound.
MAX_SERIES = 8
#: The block whose numbers say a session's stage and whether it ran the full task.
STAIRCASE = "staircase"

#: The figure's layout, in inches: an engineering default. The axes are about `_AXES_IN` wide, and
#: markers closer than `_GAP_IN` there are drawn as one band.
_WIDTH_IN = 6.4
_AXES_IN = 5.4
_GAP_IN = 0.2
_PANEL_IN = 1.35
#: A panel's height, inches, for a series with no value: a band holding its title and "no values".
_EMPTY_IN = 0.5
#: How many days the date axis reaches past the first and last sessions, at least: a history of
#: one day still reads in days, not hours.
_PAD_DAYS = 2.0
#: Past this many dated sessions each is a point of the line alone, not a dot: the dots would
#: merge into a bar.
_DOTS_MAX = 150
#: About how wide a 7 pt character of a change's label is, and the gap kept between two labels.
_CHAR_IN = 0.055
_LABEL_GAP_IN = 0.08
#: How tall a row of change labels is, and the most rows: past them, nearby changes are joined.
_ROW_IN = 0.16
_MAX_ROWS = 3
#: A session id's lab day and its number that day (wl-xcon's `YYYY-MM-DD_NN`), and how far apart
#: in days sessions of one day are drawn (at most five apart; a later one shares the fifth's place).
_SESSION_ID = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d+)$")
_SAME_DAY = 0.2
#: The longest label two kinds of one session are named by, else they are counted.
_JOINED_MAX = 20
#: The most markers the alt text names one by one.
_ALT_MARKERS = 8


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


@dataclasses.dataclass(frozen=True)
class _Row:
    """One session as the history shows it: its values by series, and what each kind was."""

    identifier: str
    when: dt.datetime | None
    #: Where the session is drawn, in days (`matplotlib.dates.date2num`): its lab day, a fifth of a
    #: day on for each session before it that day; None when it has no date.
    x: float | None
    demo: bool
    values: dict[str, float | None]
    state: dict[str, str | None]
    #: This session, in a side report (`past.this_session.side`): never any later session's past.
    partial: bool = False


class History:
    """The animal's sessions on the task since its first: each series by session, the training
    steps between them, and how long it has been on the task."""

    name = "history"
    version = 1
    needs = frozenset({"trials"})
    #: Runs after the task's other blocks, which it reads (`past.this_session.numbers`).
    runs_last = True

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        series: tuple[str, ...] = Field(min_length=1, max_length=MAX_SERIES, description=(
            "The metrics drawn over the sessions, each `<block>.<metric>` of a block the declaration uses, at most "
            f"{MAX_SERIES} (the builder's default)."))
        include_demo: bool = Field(default=False, description=(
            "Whether earlier demo sessions are shown. They are left out by default (the plan's Review Focus 2)."))

        @field_validator("series")
        @classmethod
        def _keys(cls, value: tuple[str, ...]) -> tuple[str, ...]:
            for key in value:
                block, dot, metric = key.partition(".")
                if not (dot and is_name(block) and is_name(metric)):
                    raise ValueError(f"{key!r} is not <block>.<metric>")
            repeated = sorted({key for key in value if value.count(key) > 1})
            if repeated:
                raise ValueError(f"{', '.join(map(repr, repeated))} is given more than once")
            return value

    metrics = {
        "n_sessions": Metric("sessions", "The sessions on the task: the earlier ones shown, and this one.",
                             flaggable=False),
        "days_on_task": Metric("days", "From the first session on the task to this one, in days.", flaggable=False),
        "first_session": Metric("s since 1970-01-01 UTC", "When the first session on the task began, as a POSIX "
                                                          "time.", flaggable=False),
    }

    @classmethod
    def use_problems(cls, settings: BaseModel, declaration: Any, used: Mapping[str, type]) -> list[str]:
        """One line per series that names no metric of a block the declaration runs offline."""
        when = {use.name: use.when for use in declaration.blocks}
        lines = []
        for index, key in enumerate(settings.series):
            block, _, metric = key.partition(".")
            if block == cls.name:
                problem = f"{key!r} is history's own; it draws other blocks' metrics"
            elif block not in used:
                problem = f"{key!r} names {block!r}, a block this declaration does not use"
            elif metric not in used[block].metrics:
                problem = f"{key!r}: {block!r} has no metric {metric!r}"
            elif when.get(block) == "online":
                problem = f"{key!r}: {block!r} runs online only, so no report holds its numbers"
            else:
                continue
            lines.append(f"series[{index}]: {problem}")
        return lines

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        identity = task.session.identity
        this = past.this_session
        # An undated session is before nothing and after nothing: no earlier session is shown with it.
        earlier = ([] if identity.session_datetime is None
                   else past.sessions(identity.session_datetime, include_demo=settings.include_demo))
        notes: list[str] = []
        # This session's own earlier report, read again when it is re-run, is not a later session.
        later = 0 if identity.session_datetime is None else sum(
            1 for session in past.sessions(include_demo=settings.include_demo)
            if session.session_datetime >= identity.session_datetime and session.identifier != identity.identifier)
        if later:
            notes.append(f"{_plural(later, 'session')} dated after this one {'is' if later == 1 else 'are'} left out: "
                         "a history is as of its session")

        versions = _versions(settings.series, this.numbers, earlier)
        rows, unknown_config = [], 0
        other_version = dict.fromkeys(settings.series, 0)
        for session in earlier:
            values = {}
            for key in settings.series:
                values[key], other = _past_value(session, key, versions)
                other_version[key] += other
            state = _past_state(session)
            unknown_config += state["config"] is None
            rows.append(_Row(session.identifier, session.session_datetime,
                             _place(session.manifest.session_id, session.session_datetime), session.manifest.demo,
                             values, state))
        rows.append(_Row(identity.identifier, identity.session_datetime,
                         _place(identity.session_id, identity.session_datetime), identity.demo,
                         {key: _value(this.numbers.get(key.partition(".")[0]), key.partition(".")[2])
                          for key in settings.series},
                         _this_state(task, this.numbers, this.declaration_version), partial=this.side))

        for key, count in other_version.items():
            if count:
                block = key.partition(".")[0]
                notes.append(f"{key}: {_plural(count, 'earlier session')} gave it at another version of {block}, so "
                             f"{'it shows' if count == 1 else 'they show'} no value there (wlxe rerun re-runs "
                             f"{'it' if count == 1 else 'them'})")
        notes += [f"{key}: this session's {key.partition('.')[0]} gave no numbers" for key in settings.series
                  if key.partition(".")[0] not in this.numbers]
        if unknown_config:
            notes.append(f"{_plural(unknown_config, 'earlier session')} {'shows' if unknown_config == 1 else 'show'} "
                         f"no config: {'its report holds' if unknown_config == 1 else 'their reports hold'} no "
                         "history numbers, which record it")
        if all(row.state["stage"] is None and row.state["full_task"] is None for row in rows):
            notes.append(f"no stage or full-task markers: no session here has the {STAIRCASE} block's numbers, which "
                         "read them")
        if this.side:
            notes.append(_partial_note(task))
        if identity.demo:
            notes.append("this session is a demo: it is shown here, and left out of later sessions' history unless "
                         "include_demo")
        if identity.session_datetime is None:
            notes.append("this session has no date, so no earlier session is shown with it, and it is not placed in "
                         "time")
        no_day = sum(1 for session in earlier if _lab_day(session.manifest.session_id) is None) + int(
            identity.session_datetime is not None and _lab_day(identity.session_id) is None)
        if no_day:
            notes.append(f"{_plural(no_day, 'session')} {'has an id' if no_day == 1 else 'have ids'} naming no lab day "
                         "(YYYY-MM-DD_NN), so placed on the UTC date")

        markers = _markers(rows)
        dated = [row.when for row in rows if row.when is not None]
        first = min(dated) if dated else None
        metrics = {
            "n_sessions": len(rows),
            "days_on_task": (None if identity.session_datetime is None or first is None
                             else (identity.session_datetime - first).total_seconds() / 86400.0),
            "first_session": None if first is None else first.timestamp(),
        }
        units = _units(settings.series, this.numbers, earlier)
        shown = _shown(settings.series, this.numbers, earlier)
        return BlockResult(metrics=metrics,
                           tables={"series": _series_table(rows, settings.series),
                                   "markers": Table.from_rows(markers, columns=("identifier", "session_datetime",
                                                                                "kind", "from", "to"))},
                           figures=(_figure(rows, settings.series, units, markers, shown),), notes=tuple(notes))


def _partial_note(task: TaskSlice) -> str:
    """What a side report's history says of this session: the runs it covers and those left out."""
    runs = ", ".join(str(number) for number in task.run_numbers) or "none"
    left = sorted({item.run_number for item in task.excluded})
    out = f", runs {', '.join(map(str, left))} left out" if left else ""
    return (f"this session is partial: a side report of the task's runs {runs}{out}, its past read from the live "
            "tree; it is shown here, and no later history shows it")


def _lab_day(session_id: str | None) -> tuple[dt.date, int] | None:
    """The lab day a session id names, and the session's number that day; None for another id."""
    found = _SESSION_ID.match(session_id or "")
    if found is None:
        return None
    try:
        return dt.date(int(found[1]), int(found[2]), int(found[3])), int(found[4])
    except ValueError:
        return None


def _place(session_id: str | None, when: dt.datetime | None) -> float | None:
    """Where a session is drawn: its lab day (the id's, never converted), on by a fifth of a day
    for each session before it that day; its UTC date when its id names none; None undated."""
    import matplotlib.dates as mdates

    if when is None:
        return None
    named = _lab_day(session_id)
    day, number = named if named is not None else (when.astimezone(dt.timezone.utc).date(), 1)
    return float(mdates.date2num(dt.datetime(day.year, day.month, day.day))) + _SAME_DAY * min(max(number - 1, 0), 4)


def _value(numbers: BlockNumbers | None, metric: str) -> float | None:
    if numbers is None:
        return None
    value = numbers.metrics.get(metric)
    return None if value is None else float(value)


def _versions(series: Sequence[str], present: Mapping[str, BlockNumbers], earlier: Sequence[PastSession]
              ) -> dict[str, int | None]:
    """Each series' block's version shown: this session's, else the latest an earlier session gave."""
    out = {}
    for key in series:
        block = key.partition(".")[0]
        if block in present:
            out[block] = present[block].block_version
        else:
            given = [session.numbers[block].block_version for session in earlier if block in session.numbers]
            out[block] = max(given) if given else None
    return out


def _past_value(session: PastSession, key: str, versions: Mapping[str, int | None]) -> tuple[float | None, int]:
    """An earlier session's value of `key`, and 1 when it gave one at another version (left out)."""
    block, _, metric = key.partition(".")
    numbers = session.numbers.get(block)
    if numbers is None:
        return None, 0
    if numbers.block_version != versions[block]:
        return None, int(numbers.metrics.get(metric) is not None)
    return _value(numbers, metric), 0


def _stage(numbers: BlockNumbers | None) -> str | None:
    """The stage a `staircase` result reached, by its name in that result's own `stages`."""
    if numbers is None or numbers.metrics.get("stage_reached") is None:
        return None
    index = int(numbers.metrics["stage_reached"])
    stages = numbers.settings.get("stages") or []
    return str(stages[index]) if 0 <= index < len(stages) else f"stage {index}"


def _full_task(numbers: BlockNumbers | None) -> str | None:
    if numbers is None or numbers.metrics.get("full_task") is None:
        return None
    return "yes" if numbers.metrics["full_task"] == 1 else "no"


def _past_config(session: PastSession) -> str | None:
    """The config an earlier session's own history recorded for it; None before this block ran."""
    numbers = session.numbers.get(History.name)
    if numbers is None:
        return None
    for row in numbers.tables.get("series", []):
        if row.get("identifier") == session.identifier:
            return row.get("config")
    return None


def _past_state(session: PastSession) -> dict[str, str | None]:
    staircase = session.numbers.get(STAIRCASE)
    return {"stage": _stage(staircase), "config": _past_config(session),
            "task_version": ", ".join(sorted(session.report.task_hashes)) or None,
            "declaration_version": session.report.declaration.version, "full_task": _full_task(staircase)}


def _this_state(task: TaskSlice, present: Mapping[str, BlockNumbers], declaration_version: str | None
                ) -> dict[str, str | None]:
    """This session's kinds: the stage from its staircase, the configs and hashes of its runs."""
    runs = task.session.runs
    mine = np.isin(np.asarray(runs["run_number"]), list(task.run_numbers))
    configs, hashes = set(), set()
    for keep, config, version, task_hash in zip(mine, runs["config"], runs["config_version"], runs["task_hash"],
                                                strict=True):
        if not keep:
            continue
        config, version, task_hash = plain(config), plain(version), plain(task_hash)
        configs.add("none" if config is None else f"{config} {version}" if version is not None else str(config))
        if task_hash is not None:
            hashes.add(str(task_hash))
    staircase = present.get(STAIRCASE)
    return {"stage": _stage(staircase), "config": ", ".join(sorted(configs)) or None,
            "task_version": ", ".join(sorted(hashes)) or None, "declaration_version": declaration_version,
            "full_task": _full_task(staircase)}


def _iso(when: dt.datetime | None) -> str | None:
    return None if when is None else when.isoformat()


def _day_text(x: float | None) -> str | None:
    """The lab day a session is drawn on, as `YYYY-MM-DD`."""
    import matplotlib.dates as mdates

    return None if x is None else mdates.num2date(x).date().isoformat()


def _markers(rows: Sequence[_Row]) -> list[dict[str, Any]]:
    """A marker for each kind at each session that says a value other than the last said."""
    last: dict[str, str] = {}
    markers = []
    for row in rows:
        for kind in KINDS:
            value = row.state[kind]
            if value is None:
                continue
            if kind in last and last[kind] != value:
                markers.append({"identifier": row.identifier, "session_datetime": _iso(row.when), "kind": kind,
                                "from": last[kind], "to": value})
            last[kind] = value
    return markers


def _series_table(rows: Sequence[_Row], series: Sequence[str]) -> Table:
    columns = ("identifier", "session_datetime", "session_date", "demo", "partial", *series, *KINDS[:2], "task_hashes",
               "declaration_version", "full_task")
    out = []
    for row in rows:
        state = row.state
        out.append({"identifier": row.identifier, "session_datetime": _iso(row.when), "session_date": _day_text(row.x),
                    "demo": bool(row.demo), "partial": bool(row.partial),
                    **row.values, "stage": state["stage"], "config": state["config"],
                    "task_hashes": state["task_version"], "declaration_version": state["declaration_version"],
                    "full_task": state["full_task"]})
    return Table.from_rows(out, columns=columns)


def _units(series: Sequence[str], present: Mapping[str, BlockNumbers], earlier: Sequence[PastSession]
           ) -> dict[str, str]:
    """Each series' unit as its numbers state it, this session's first."""
    out = {}
    for key in series:
        block, _, metric = key.partition(".")
        for numbers in [present.get(block), *(session.numbers.get(block) for session in reversed(earlier))]:
            if numbers is not None and metric in numbers.units:
                out[key] = numbers.units[metric]
                break
    return out


#: A unit a metric's catalogue gives in place of its setting's, which `_shown` resolves.
SETTING_UNIT = "setting's unit"
#: A metric's unit that is a stage, drawn by the stages' names (`_shown`).
STAGE_UNIT = "stage"


def _latest(block: str, present: Mapping[str, BlockNumbers], earlier: Sequence[PastSession]) -> BlockNumbers | None:
    """`block`'s numbers: this session's, else the latest earlier session's."""
    if block in present:
        return present[block]
    return next((session.numbers[block] for session in reversed(earlier) if block in session.numbers), None)


def _staircased(numbers: BlockNumbers) -> str | None:
    """The setting a `staircase` result's last staircased stage steps: the furthest stage of its
    `per_stage` with a value, its setting in `variables`; the one setting where it names one alone."""
    variables = numbers.settings.get("variables") or {}
    stepped = [row.get("block_type") for row in numbers.tables.get("per_stage", []) if row.get("last_value") is not None]
    if stepped and stepped[-1] in variables:
        return str(variables[stepped[-1]])
    settings = set(variables.values())
    return str(settings.pop()) if len(settings) == 1 else None


def _shown(series: Sequence[str], present: Mapping[str, BlockNumbers], earlier: Sequence[PastSession]
           ) -> dict[str, dict]:
    """How each series is shown beyond its label (XE review, Minor 6): `setting` and `unit` for a
    metric in its setting's unit (the `staircase` block's settled value and hardest value: the
    setting its last staircased stage steps, and that setting's unit as the block's `units`
    declares it), and `stages` for a metric whose unit is a stage, the block's own `stages`, so a
    stage is drawn by its name. Each read from this session's numbers, else the latest earlier."""
    out: dict[str, dict] = {}
    for key in series:
        block, _, metric = key.partition(".")
        numbers = _latest(block, present, earlier)
        if numbers is None:
            continue
        unit = numbers.units.get(metric)
        if unit == SETTING_UNIT:
            setting = _staircased(numbers)
            declared = (numbers.settings.get("units") or {}).get(setting) if setting else None
            out[key] = {"setting": setting, "unit": declared}
        elif unit == STAGE_UNIT and numbers.settings.get("stages"):
            out[key] = {"stages": [str(stage) for stage in numbers.settings["stages"]]}
    return out


def _title(key: str, series: Sequence[str], units: Mapping[str, str], shown: Mapping[str, dict] | None = None
           ) -> str:
    """A panel's title: the metric's plain label, its block's when two series share the metric's
    name, and its unit. **A metric in its setting's unit names that setting and the setting's own
    unit** (`_shown`), and none where neither is known: never the catalogue's placeholder."""
    from wl_xeval.figures import label, phrase

    block, _, metric = key.partition(".")
    shared = sum(1 for other in series if other.partition(".")[2] == metric) > 1
    text = label(metric) + (f", {phrase(block)}" if shared else "")
    unit = units.get(key)
    if unit == SETTING_UNIT:
        about = (shown or {}).get(key, {})
        if about.get("setting"):
            text += f", {phrase(about['setting'])}"
        unit = about.get("unit")
    if not unit or unit.lower() in text.lower().split():
        return text
    return f"{text} ({unit.replace('_', ' ')})"


@dataclasses.dataclass
class _Group:
    """Markers drawn together: one session's (a line), or a dense run's (a band)."""

    first: float
    last: float
    kinds: list[str]
    sessions: int

    @property
    def text(self) -> str:
        """One session's one or two kinds by name (two when short enough), else the count."""
        if self.sessions == 1 and len(self.kinds) == 1:
            return KIND_LABELS[self.kinds[0]]
        if self.sessions == 1 and len(self.kinds) == 2:
            first, second = (KIND_LABELS[kind] for kind in self.kinds)
            joined = f"{first} and {second[:1].lower()}{second[1:]}"
            if len(joined) <= _JOINED_MAX:
                return joined
        return f"{len(self.kinds)} changes"


def _label_rows(groups: Sequence[_Group], low: float, high: float) -> list[tuple[_Group, int, str]] | None:
    """Each group's label row and side: level, beside its line (on its right, or on its left where
    the right would run past the axes), in the lowest row where it meets no other label and crosses
    no line rising past it, and its own line crosses no label below it. Placed left to right, else
    right to left (an earlier label then rising over a later one); None when either takes more
    than `_MAX_ROWS` rows."""
    for order in (list(groups), list(reversed(groups))):
        placed = _rows_in(order, low, high)
        if placed is not None:
            where = {id(group): index for index, group in enumerate(groups)}
            return sorted(placed, key=lambda item: where[id(item[0])])
    return None


def _rows_in(order: Sequence[_Group], low: float, high: float) -> list[tuple[_Group, int, str]] | None:
    scale = _AXES_IN / (high - low)
    spans: list[list[tuple[float, float]]] = []
    lines: list[tuple[float, int]] = []
    placed = []
    for group in order:
        at = ((group.first + group.last) / 2 - low) * scale
        wide = _CHAR_IN * len(group.text) + 0.05
        side = "left" if at + wide <= _AXES_IN else "right"
        start, stop = (at, at + wide) if side == "left" else (at - wide, at)
        for row in range(_MAX_ROWS):
            taken = row < len(spans) and any(start < end + _LABEL_GAP_IN and begin < stop + _LABEL_GAP_IN
                                              for begin, end in spans[row])
            crossed = any(start - _LABEL_GAP_IN < line < stop + _LABEL_GAP_IN for line, top in lines if top >= row)
            # Its own line rises through every row below its label: no label there may sit across it.
            blocks = any(begin - _LABEL_GAP_IN < at < end + _LABEL_GAP_IN
                         for below in spans[:row] for begin, end in below)
            if not (taken or crossed or blocks):
                break
        else:
            return None
        while len(spans) <= row:
            spans.append([])
        spans[row].append((start, stop))
        lines.append((at, row))
        placed.append((group, row, side))
    return placed


def _groups(markers: Sequence[dict], x_of: Mapping[str, float], gap: float) -> list[_Group]:
    """The markers, a group a session, then groups closer than `gap` joined into one band."""
    by_session: dict[float, list[str]] = {}
    for marker in markers:
        x = x_of.get(marker["identifier"])
        if x is not None:
            by_session.setdefault(x, []).append(marker["kind"])
    groups: list[_Group] = []
    for x in sorted(by_session):
        if groups and x - groups[-1].last < gap:
            groups[-1].last = x
            groups[-1].kinds += by_session[x]
            groups[-1].sessions += 1
        else:
            groups.append(_Group(x, x, list(by_session[x]), 1))
    return groups


def _figure(rows: Sequence[_Row], series: Sequence[str], units: Mapping[str, str], markers: Sequence[dict],
            shown: Mapping[str, dict] | None = None) -> Figure:
    """A panel a series, over the sessions' lab days, sharing the date axis: each earlier session
    a navy dot (a demo open), joined in order, and this one in magenta (the one accent); each
    marker a hairline across the panels, labeled by its kind level beside it just above them (in a
    second or third row only where two labels would meet), and a dense run of them one band labeled
    with its count."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import HAIRLINE, MAGENTA, NAVY, day_axis, new_figure, no_data

    title = "History on the task"
    dated = [row for row in rows if row.when is not None]
    if not dated:
        fig = new_figure(_WIDTH_IN, 2.2)
        no_data(fig.add_subplot(), "no dated sessions")
        return Figure(name="series", title=title, figure=fig,
                      alt="No session on the task has a date, so none can be placed in time.")
    x = np.array([row.x for row in dated], dtype=float)
    x_of = {row.identifier: row.x for row in dated}
    pad = max(_PAD_DAYS, 0.04 * float(x.max() - x.min()))
    low, high = float(x.min()) - pad, float(x.max()) + pad
    gap = (high - low) * _GAP_IN / _AXES_IN
    groups = _groups(markers, x_of, gap)
    placed = _label_rows(groups, low, high)
    while placed is None:
        gap *= 1.5
        groups = _groups(markers, x_of, gap)
        placed = _label_rows(groups, low, high)
    rows_used = 1 + max((row for _, row, _ in placed), default=-1)
    strip_in = _ROW_IN * rows_used
    # A series with no value is a short band saying so, not a full panel (the review's Minor 6).
    panels = [_PANEL_IN if any(row.values[key] is not None for row in dated) else _EMPTY_IN for key in series]
    height = 0.75 + sum(panels) + strip_in
    fig = new_figure(_WIDTH_IN, height)
    fig.suptitle(title)
    ratios = ([strip_in] if groups else []) + panels
    axes = list(fig.subplots(len(ratios), 1, sharex=True, squeeze=False, height_ratios=ratios)[:, 0])
    if groups:
        strip = axes.pop(0)
        strip.set_axis_off()
        strip.set_ylim(0.0, float(rows_used))
        for group, row, side in placed:
            middle = (group.first + group.last) / 2
            level = row + 0.5
            strip.plot([middle, middle], [0.0, level + 0.3], color=HAIRLINE, linewidth=0.8)
            strip.annotate(group.text, (middle, level), xytext=(2.5 if side == "left" else -2.5, 0.0),
                           textcoords="offset points", ha=side, va="center", fontsize=7.0, annotation_clip=False)
    this = rows[-1]
    earlier = np.array([row is not this for row in dated])
    demo = np.array([row.demo for row in dated])
    dots = len(dated) <= _DOTS_MAX
    drawn = []
    for ax, key in zip(axes, series, strict=True):
        values = np.array([np.nan if row.values[key] is None else row.values[key] for row in dated], dtype=float)
        ax.set_title(_title(key, series, units, shown), loc="left")
        if not np.isfinite(values).any():
            no_data(ax, "no values")
            continue
        drawn.append(ax)
        for group in groups:
            if group.sessions > 1:
                ax.axvspan(group.first, group.last, color=HAIRLINE, alpha=0.3, linewidth=0, zorder=0)
            else:
                ax.axvline(group.first, color=HAIRLINE, linewidth=0.8, zorder=0)
        ax.plot(x, values, color=NAVY, linewidth=0.8 if dots else 0.6, zorder=1)
        filled, open_ = earlier & ~demo & dots, earlier & demo & dots
        if filled.any():
            ax.scatter(x[filled], values[filled], s=10, color=NAVY, linewidths=0, zorder=2)
        if open_.any():
            ax.scatter(x[open_], values[open_], s=10, facecolors="none", edgecolors=NAVY, linewidths=0.8, zorder=2)
        if not earlier.all():
            if this.partial:
                ax.scatter(x[~earlier], values[~earlier], s=22, facecolors="none", edgecolors=MAGENTA,
                           linewidths=1.2, zorder=3)
            else:
                ax.scatter(x[~earlier], values[~earlier], s=22, color=MAGENTA, linewidths=0, zorder=3)
        finite = values[np.isfinite(values)]
        stages = (shown or {}).get(key, {}).get("stages")
        if stages and np.all((finite == np.round(finite)) & (finite >= 0) & (finite < len(stages))):
            # A stage by its name, every stage of the block's up the side, easiest at the bottom.
            ax.set_yticks(range(len(stages)), stages)
            ax.set_ylim(-0.5, len(stages) - 0.5)
        elif np.all(finite == np.round(finite)):
            # A count, or a stage's index, ticks in whole numbers only.
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes[-1].set_xlim(low, high)
    if not drawn:
        return Figure(name="series", title=title, alt=_alt(dated, series, markers, this), figure=fig)
    # The date axis is the lowest panel with values: a panel saying "no values" has none.
    bottom = drawn[-1]
    day_axis(bottom.xaxis)
    bottom.xaxis.set_tick_params(labelbottom=True)
    bottom.set_xlabel("Session date")
    handles, names = [], []
    if earlier.any():
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=3.5, color=NAVY, markeredgewidth=0)
                       if dots else Line2D([], [], color=NAVY, linewidth=0.6))
        names.append("Earlier sessions")
    if not earlier.all() and this.partial:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=4.5, markerfacecolor="none",
                              markeredgecolor=MAGENTA, markeredgewidth=1.2))
        names.append("This session (partial)")
    elif not earlier.all():
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=4.5, color=MAGENTA, markeredgewidth=0))
        names.append("This session")
    if dots and (earlier & demo).any():
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=3.5, markerfacecolor="none",
                              markeredgecolor=NAVY, markeredgewidth=0.8))
        names.append("Earlier demo")
    if any(group.sessions == 1 for group in groups):
        handles.append(Line2D([], [], color=HAIRLINE, linewidth=0.8))
        names.append("A change")
    if any(group.sessions > 1 for group in groups):
        handles.append(Patch(facecolor=HAIRLINE, alpha=0.3, linewidth=0))
        names.append("Changes close together")
    # One row of four keys at most; five would run past the canvas, so they take two rows, filled a
    # column at a time: the sessions' keys, then the changes'.
    fig.legend(handles, names, loc="outside lower center", ncols=len(names) if len(names) <= 4 else 3,
               frameon=False)
    return Figure(name="series", title=title, alt=_alt(dated, series, markers, this), figure=fig)


def _alt(dated: Sequence[_Row], series: Sequence[str], markers: Sequence[dict], this: _Row) -> str:
    from wl_xeval.figures import phrase

    shown = ", ".join(phrase(key.partition(".")[2]) for key in series)
    first, last = _day_text(min(row.x for row in dated)), _day_text(max(row.x for row in dated))
    where = (("as an open magenta ring, partial (a side report of some of its runs)" if this.partial else "in magenta")
             if this in dated else "not placed, since it has no date")
    text = (f"{shown.capitalize()} in each of the {_plural(len(dated), 'dated session')} on the task from "
            f"{first} to {last} (lab days), one panel a series over the sessions' dates: earlier sessions as "
            f"navy dots joined in order, this session {where}.")
    if not markers:
        return text + " No training step is marked."
    day_of = {row.identifier: _day_text(row.x) for row in dated}
    named = [f"{KIND_LABELS[marker['kind']].lower()} on {day_of[marker['identifier']]}"
             for marker in markers if marker["identifier"] in day_of]
    more = len(named) - _ALT_MARKERS
    listed = ", ".join(named[:_ALT_MARKERS]) + (f", and {more} more" if more > 0 else "")
    return (text + f" {_plural(len(markers), 'change')} marked as gray lines across the panels, a dense run of them "
            f"as one band labeled with its count: {listed}.")
