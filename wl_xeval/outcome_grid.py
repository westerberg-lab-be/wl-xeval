"""The block `outcome_grid`: how the trials ended in each cell of a grid, by default each condition
crossed with the array's target place (wl-xonline's ask XE3; the PI's pop-out example of
2026-12-06, "outcomes by target position and condition").

**One cell for each combination of the `by` columns' values the trials hold**, a missing value
(no array, or a catch trial's target place) a cell of its own, after the present ones. Each cell
counts its trials (`n`), each outcome the slice holds (`n_<outcome>`, 0 where the cell has none),
its answered trials and its percent correct.

**Correct means what it means in `behavior_summary`**: `correct` and `answered` default to its
own (`behavior_summary.CORRECT` and `ANSWERED`), so the two blocks never disagree, and either is a
setting. **Each is scored as the rig's bar scores it, and as the PI ruled** (`behavior_summary`'s
docstring, which states each rule): an abort is an answer and wrong (the PI, 2026-12-06, "Count it
as wrong"); so is no response, the go come and no saccade made before the window closed (the PI,
2026-12-07, as the rig counts it); and a break on a catch trial is a failure (the PI, 2026-12-07;
the rig ignores it today, his "mistake on the rig", which wl-xcon is to change to agree). A cell
counts each in its `n_<outcome>` and in `n_answered`, and none in its percent correct.

**It needs the trials alone**, so a declaration may run it `online` or `both` (XE1): wl-xonline
runs it live on the trials seen so far, through `runner.run_block`, and wl-xeval offline. A key
column of whole numbers with gaps (the target place, which a trial without one leaves missing) is
written in whole numbers, not as floats.

**The figure** is the grid itself: the last `by` column across (the target place), the others
down (the condition), each cell shaded by its fraction correct and holding it and its trials.
With one `by` column, its values go down a single column, so long names are never turned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

from wl_xeval.behavior_summary import (ANSWERED, CORRECT, counts, fraction, group_labels, outcome_order,
                                       present_columns)
from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.table import Table, natural, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["OutcomeGrid", "whole_numbers", "key_part", "object_column"]

#: A cell darker than this (relative luminance, 0 to 1) holds its text in paper, else in ink: a
#: reading choice, not a measurement.
_DARK = 0.4


def whole_numbers(column: np.ndarray) -> bool:
    """Whether `column` holds numbers that are all whole where present: a column of whole numbers
    that a missing value made floats."""
    if column.dtype.kind != "f":
        return False
    present = column[np.isfinite(column)]
    return bool(np.all(present == np.round(present)))


def key_part(value: object, whole: bool) -> object:
    """A key's part as written: plain, and whole when its column is of whole numbers (`whole`)."""
    value = plain(value)
    return int(value) if whole and isinstance(value, float) else value


class OutcomeGrid:
    """Each way the trials ended, and percent correct, in each cell of the `by` columns' values."""

    name = "outcome_grid"
    #: 2 since `no_response` is an answer, and wrong (the PI, 2026-12-07): each cell's `n_answered`
    #: and percent correct moved; 1 left it out.
    version = 2
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        #: The keys whose values make the cells (trial columns, or task settings by name); the last goes
        #: across the figure.
        by: tuple[str, ...] = ("condition", "target_place")
        #: The answered outcomes that are a right answer (`behavior_summary`'s default).
        correct: tuple[str, ...] = CORRECT
        #: The outcomes whose answer is scored, right or wrong (`behavior_summary`'s default).
        answered: tuple[str, ...] = ANSWERED

    metrics = {
        "n_trials": Metric("trials", "Every trial of the task's runs that were analyzed.", flaggable=False),
        "n_cells": Metric("cells", "The cells holding at least one trial.", flaggable=False),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        trials = task.trials
        trials, kept, notes = present_columns(trials, settings.by, task.session.conditions)
        whole = {name: whole_numbers(trials[name]) for name in kept}
        outcomes = np.asarray(trials["outcome"], dtype=object)
        order = outcome_order(outcomes)
        cells = []
        groups = trials.groups(kept)
        for (key, rows), text in zip(groups, group_labels([key for key, _ in groups]), strict=True):
            ended = np.asarray(rows["outcome"], dtype=object)
            answered, correct = counts(ended, settings.correct, settings.answered)
            cells.append({**{name: key_part(part, whole[name]) for name, part in zip(kept, key, strict=True)},
                          "group_label": text, "n": len(rows),
                          **{f"n_{outcome}": int((ended == outcome).sum()) for outcome in order},
                          "n_answered": answered, "percent_correct": fraction(correct, answered)})
        columns = (*kept, "group_label", "n", *(f"n_{outcome}" for outcome in order), "n_answered", "percent_correct")
        table = Table({name: object_column([cell[name] for cell in cells]) if name in kept else
                       [cell[name] for cell in cells] for name in columns})
        return BlockResult(metrics={"n_trials": len(trials), "n_cells": len(cells)}, tables={"cells": table},
                           figures=(_grid(cells, kept),), notes=notes)


def object_column(values: list) -> np.ndarray:
    """A key column as it is: whole numbers stay whole and a missing value None."""
    column = np.empty(len(values), dtype=object)
    for row, value in enumerate(values):
        column[row] = value
    return column


def _missing_last(value: object) -> tuple:
    return (1, "") if value is None else (0, natural(value))


def _luminance(color: tuple[float, float, float]) -> float:
    """A color's relative luminance (sRGB, WCAG's formula), 0 for black to 1 for white."""
    linear = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in color]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _grid(cells: list[dict], kept: tuple[str, ...]) -> Figure:
    """The cells as a grid: the last `by` column across, the others down, each cell shaded by its
    fraction correct and holding it and its trials."""
    import matplotlib.colors as mcolors

    from wl_xeval.figures import INK, NAVY, PAPER, SKY, TEAL_ON_PAPER, label, names, new_figure, no_data

    across = kept[-1] if len(kept) > 1 else None
    down = kept[:-1] if across else kept
    columns = sorted({cell[across] for cell in cells}, key=_missing_last) if across else [None]
    rows = list(dict.fromkeys(tuple(cell[name] for name in down) for cell in cells))
    column_labels = group_labels([(value,) for value in columns]) if across else []
    row_labels = group_labels(rows)
    turned = max((len(text) for text in column_labels), default=0) > 6
    label_in = 0.06 * max((len(text) for text in row_labels), default=0)
    width = max(3.4, 1.9 + label_in + 0.62 * len(columns))
    height = max(2.4, 1.3 + 0.42 * len(rows) + (0.06 * max(map(len, column_labels)) if turned else 0.0))
    named = names(kept)
    title = f"Correct by {named}" if kept else "Correct, all trials"
    # Wide enough for the title too, at about 0.075 inches a bold 8.5 pt character.
    fig = new_figure(max(width, 0.8 + 0.075 * len(title)), height)
    ax = fig.add_subplot()
    ax.set_title(title)
    if not cells:
        no_data(ax, "no trials")
        alt = "No trials, so no cells."
    else:
        shade = np.full((len(rows), len(columns)), np.nan)
        place = {(key, value): (rows.index(key), columns.index(value)) for key in rows for value in columns}
        colormap = mcolors.LinearSegmentedColormap.from_list(
            "wl_xeval_correct", [SKY, TEAL_ON_PAPER, NAVY]).with_extremes(bad=PAPER)
        written = []
        for cell in cells:
            row, column = place[(tuple(cell[name] for name in down), cell[across] if across else None)]
            if cell["percent_correct"] is not None:
                shade[row, column] = cell["percent_correct"]
            written.append((row, column, cell))
        image = ax.imshow(np.ma.masked_invalid(shade), cmap=colormap, vmin=0.0, vmax=1.0, aspect="auto",
                          interpolation="nearest")
        for row, column, cell in written:
            value = cell["percent_correct"]
            text = f"n = {cell['n']}" if value is None else f"{value:.2f}\nn = {cell['n']}"
            dark = value is not None and _luminance(mcolors.to_rgb(colormap(value))) < _DARK
            ax.text(column, row, text, ha="center", va="center", fontsize=6.0, color=PAPER if dark else INK)
        ax.set_xticks(range(len(columns)), column_labels, rotation=90 if turned else 0)
        ax.set_yticks(range(len(rows)), row_labels)
        ax.set_xlabel(label(across) if across else "", labelpad=6.0)
        ax.set_ylabel(names(down)[:1].upper() + names(down)[1:], labelpad=8.0)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # About 0.15 inches wide, whatever the grid's width (`fraction` is of the axes' width).
        cells_in = max(1.0, fig.get_figwidth() - label_in - 1.6)
        fig.colorbar(image, ax=ax, label="Fraction correct", fraction=min(0.08, 0.15 / cells_in), pad=0.03)
        shaded = int(np.isfinite(shade).sum())
        alt = (f"A grid of cells, {len(rows)} down by {len(columns)} across, by {named or 'all trials'}; each cell "
               f"holding trials is shaded by its fraction correct and holds it and its trial count ({shaded} of "
               f"{len(cells)} cells had an answered trial).")
    return Figure(name="grid", title=f"Outcomes by {named}" if kept else "Outcomes", alt=alt, figure=fig)
