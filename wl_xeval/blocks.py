"""The block interface: what an analysis block is, what it gives back, and the registry of blocks.

The plan's "The block interface". A block is a class with a permanent `name` (under the name
rule), a `version` raised when a metric's meaning changes, the data it `needs`, a `Settings` model
(its defaults are the block's own; `extra="forbid"`), and its `metrics`. Its `run` receives one
task's slice of a session, its settings resolved from the declaration over its defaults, and the
animal's earlier reports (`past.Past`). It returns numbers, tables, figures and notes. Expectations
and flags are not a block's job: the runner judges them from the numbers it writes.

**A result gives exactly the declared metrics** (`result_problems`), each a number or None. The
runner fails a block whose result does not, with a reason naming the key, so a reader never meets a
metric the catalogue does not describe, nor misses one it does.

**Two optional members** (built for `history`, T12): `runs_last = True` makes the runner run the
block after the task's other blocks and hand it their numbers (`past.this_session`), and a class
method `use_problems(settings, declaration, used)` gives the lines `declaration.check` refuses a use
of the block for, given the blocks the declaration uses (`used`, name to class). A class without
them is run in the declaration's order and checked by its `Settings` alone.

**`BLOCKS` holds every block**, each a module and one line at the end of this one. The block
modules import this one for `Metric`, `Figure` and `BlockResult`, and this one imports them to
register them, so the package's `__init__` imports this module first: whichever module a reader
imports, the names a block module needs are defined before it is read. Tests pass their own
registry wherever one is taken (`catalogue`, `runner.run`, `declaration.check`).

**Importing this module needs neither wl-preproc nor matplotlib** (wl-xonline's ask XE4): a figure
is typed `matplotlib.figure.Figure` for readers only.
"""

from __future__ import annotations

import dataclasses
import numbers
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, get_args

from pydantic import BaseModel

from wl_xeval.session import is_name
from wl_xeval.table import Table

if TYPE_CHECKING:
    import matplotlib.figure

    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["Need", "NEEDS", "Metric", "Figure", "BlockResult", "Skip", "Block", "BLOCKS", "CATALOGUE_SCHEMA",
           "block_problems", "result_problems", "catalogue"]

Need = Literal["trials", "events", "eye_events", "pupil", "units", "rf"]
#: Every need a block may name.
NEEDS: tuple[str, ...] = get_args(Need)

#: The catalogue's own schema tag, as each report model carries one.
CATALOGUE_SCHEMA = "wl-xeval/blocks/1"


@dataclasses.dataclass(frozen=True)
class Metric:
    """One number a block gives: its unit (`"fraction"` bounds an expectation to 0 to 1), what it
    means, whether a departure from the animal's past may flag it, and the metric holding its n."""

    unit: str
    description: str
    flaggable: bool = True
    count: str | None = None


@dataclasses.dataclass(frozen=True)
class Figure:
    """A figure a block drew: its file's name (under the name rule), title and alt text."""

    name: str
    title: str
    alt: str
    figure: matplotlib.figure.Figure


@dataclasses.dataclass(frozen=True)
class BlockResult:
    """What a block's `run` returns: exactly its declared metrics, and any tables, figures and notes."""

    metrics: Mapping[str, float | None]
    tables: Mapping[str, Table] = dataclasses.field(default_factory=dict)
    figures: tuple[Figure, ...] = ()
    notes: tuple[str, ...] = ()


class Skip(Exception):
    """Raised by a block, with the reason, when it cannot run on this file."""


class Block(Protocol):
    name: ClassVar[str]
    version: ClassVar[int]
    needs: ClassVar[frozenset[str]]
    Settings: ClassVar[type[BaseModel]]
    metrics: ClassVar[Mapping[str, Metric]]

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult: ...


def block_problems(block: type) -> list[str]:
    """One line per way `block` breaks the interface; none when it keeps it."""
    lines = []
    name = getattr(block, "name", None)
    if not is_name(name):
        lines.append(f"name: {name!r} breaks the name rule")
    version = getattr(block, "version", None)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        lines.append(f"version: {version!r} is not a whole number from 1")
    needs = getattr(block, "needs", None)
    if not isinstance(needs, frozenset):
        lines.append(f"needs: {needs!r} is not a frozenset")
    else:
        lines += [f"needs: {need!r} is not one of {', '.join(NEEDS)}" for need in sorted(map(str, needs))
                  if need not in NEEDS]
    settings = getattr(block, "Settings", None)
    if not (isinstance(settings, type) and issubclass(settings, BaseModel)):
        lines.append("Settings: not a pydantic model")
    elif settings.model_config.get("extra") != "forbid":
        lines.append("Settings: does not forbid unknown settings (extra='forbid')")
    metrics = getattr(block, "metrics", None)
    if not isinstance(metrics, Mapping) or not metrics:
        lines.append("metrics: none declared")
    else:
        for key, metric in metrics.items():
            if not is_name(key):
                lines.append(f"metrics: {key!r} breaks the name rule")
            if not isinstance(metric, Metric):
                lines.append(f"metrics.{key}: not a Metric")
            elif metric.count is not None and metric.count not in metrics:
                lines.append(f"metrics.{key}.count: names {metric.count!r}, which is no metric of this block")
    if not callable(getattr(block, "run", None)):
        lines.append("run: missing")
    if not isinstance(getattr(block, "runs_last", False), bool):
        lines.append(f"runs_last: {block.runs_last!r} is not true or false")
    if not callable(getattr(block, "use_problems", _no_problems)):
        lines.append("use_problems: not callable")
    return lines


def _no_problems(*_: object) -> list[str]:
    return []


def _number(value: Any) -> bool:
    """Whether `value` may stand as a metric: a real number (numpy's included) or None, not a bool."""
    if value is None:
        return True
    # numpy's scalars are `numbers.Real` and its bool and arrays are not; Python's bool is, so it is
    # refused by name.
    return not isinstance(value, bool) and isinstance(value, numbers.Real)


def result_problems(block: type[Block], result: object) -> list[str]:
    """One line per way `result` is not what `block` declares; none when it is."""
    if not isinstance(result, BlockResult):
        return [f"run returned {type(result).__name__}, not a BlockResult"]
    lines = [f"returned metric {key!r}, which it does not declare" for key in result.metrics
             if key not in block.metrics]
    lines += [f"did not return its metric {key!r}" for key in block.metrics if key not in result.metrics]
    lines += [f"metric {key!r} is {value!r}, not a number or None" for key, value in result.metrics.items()
              if not _number(value)]
    for name, table in result.tables.items():
        if not is_name(name):
            lines.append(f"table {name!r}: its name breaks the name rule")
        if not isinstance(table, Table):
            lines.append(f"table {name!r} is {type(table).__name__}, not a Table")
    seen: set[str] = set()
    for figure in result.figures:
        if not isinstance(figure, Figure):
            lines.append(f"a figure is {type(figure).__name__}, not a Figure")
            continue
        if not is_name(figure.name):
            lines.append(f"figure {figure.name!r}: its name breaks the name rule")
        if figure.name in seen:
            lines.append(f"figure {figure.name!r} is given twice")
        seen.add(figure.name)
    lines += [f"a note is {type(note).__name__}, not text" for note in result.notes if not isinstance(note, str)]
    return lines


def catalogue(registry: Mapping[str, type[Block]] | None = None) -> dict:
    """Every block in `registry` (`BLOCKS` when None), sorted by name: its version, needs, its
    settings' JSON Schema and each metric's unit, description, flaggability and count. Exported as
    `docs/schemas/blocks.json`."""
    registry = BLOCKS if registry is None else registry
    return {"schema": CATALOGUE_SCHEMA, "blocks": [
        {"name": name, "version": block.version, "needs": sorted(block.needs),
         "settings": block.Settings.model_json_schema(),
         "metrics": {key: dataclasses.asdict(metric) for key, metric in block.metrics.items()}}
        for name, block in sorted(registry.items())]}


# The registry, filled here, after every name a block module imports from this one is defined.
from wl_xeval.behavior_summary import BehaviorSummary  # noqa: E402
from wl_xeval.eye_dynamics import EyeDynamics  # noqa: E402
from wl_xeval.history import History  # noqa: E402
from wl_xeval.outcome_grid import OutcomeGrid  # noqa: E402
from wl_xeval.reaction_times import ReactionTimes  # noqa: E402
from wl_xeval.session_stats import SessionStats  # noqa: E402
from wl_xeval.staircase import Staircase  # noqa: E402

#: name -> block class. Adding a block is a module and one entry here.
BLOCKS: Mapping[str, type[Block]] = types.MappingProxyType(
    {block.name: block for block in (BehaviorSummary, EyeDynamics, History, OutcomeGrid, ReactionTimes,
                                     SessionStats, Staircase)})
