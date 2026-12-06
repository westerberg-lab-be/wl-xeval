"""`Table`: equal-length, read-only numpy arrays by column name.

Every table in the session model is one of these: runs, blocks, trials, events, the rig record's
controls and changes, and each detector's eye events. It is deliberately small. A block reads a
column, keeps rows with `where`, splits them with `groups`, and writes `rows()` into its report.

**Read-only.** Each column is the table's own copy with numpy's `writeable` flag cleared, so a
block that assigns into a column raises `ValueError` instead of changing what the next block reads.

**Missing is NaN in a number column and None in any other.** `rows()` turns both into `None`, and
infinities too, and numpy scalars into Python values, so its output is plain JSON (the plan's
Review Focus 5: a report holds no `NaN`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


def _column(values: Any) -> np.ndarray:
    """One column as its own read-only, one-dimensional array.

    An array is copied as it is. A list is read by what it holds: whole numbers alone are int64;
    true and false alone are bool; numbers with or without None are float64, None read as NaN;
    nothing but None is float64 NaN; anything else is an object array, None kept."""
    if isinstance(values, np.ndarray):
        array = values.copy()
    else:
        values = list(values)
        present = [value for value in values if value is not None]
        numbers = all(isinstance(value, (int, float, np.integer, np.floating))
                      and not isinstance(value, (bool, np.bool_)) for value in present)
        if not present:
            array = np.full(len(values), np.nan)
        elif len(present) == len(values) and all(isinstance(value, (bool, np.bool_)) for value in values):
            array = np.array(values, dtype=bool)
        elif numbers and len(present) == len(values) and all(
                isinstance(value, (int, np.integer)) for value in values):
            array = np.array(values, dtype=np.int64)
        elif numbers:
            array = np.array([np.nan if value is None else value for value in values], dtype=np.float64)
        else:
            array = np.empty(len(values), dtype=object)
            for position, value in enumerate(values):
                array[position] = value
    if array.ndim != 1:
        raise ValueError(f"a column is one-dimensional; this one has shape {array.shape}")
    array.setflags(write=False)
    return array


def plain(value: Any) -> Any:
    """A value as JSON holds it: a numpy scalar as its Python value, NaN and infinity as None."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def natural(value: Any) -> Any:
    """A value's place in a natural order: text by its runs of digits as numbers and the rest as
    text, so "name 2" comes before "name 10"; any other value as itself."""
    if not isinstance(value, str):
        return value
    return tuple((0, int(run), "") if run.isdigit() else (1, 0, run) for run in re.split(r"(\d+)", value) if run)


def _order(key: tuple) -> tuple:
    """A group key's place: each part's value in its natural order, a missing part after every
    present one."""
    return tuple((1, 0) if part is None else (0, natural(part)) for part in key)


class Table:
    """Columns of equal length, each a read-only numpy array."""

    __slots__ = ("_columns", "_length")

    def __init__(self, columns: Mapping[str, Any] | None = None):
        self._columns = {str(name): _column(values) for name, values in (columns or {}).items()}
        lengths = {len(array) for array in self._columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"every column is one length; these have lengths {sorted(lengths)}")
        self._length = lengths.pop() if lengths else 0

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]], columns: Sequence[str] | None = None) -> Table:
        """A table from dicts, one a row. The columns are `columns` when given, else every key in
        the order first seen; a row without a column holds it as missing."""
        rows = list(rows)
        if columns is None:
            columns = list(dict.fromkeys(name for row in rows for name in row))
        return cls({name: [row.get(name) for row in rows] for name in columns})

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self._columns[name]
        except KeyError:
            raise KeyError(f"no column {name!r}; the table has {', '.join(self._columns) or 'none'}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._columns

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self._columns)

    def has(self, name: str) -> bool:
        return name in self._columns

    def where(self, mask: Any) -> Table:
        """The rows where `mask` is true, every column kept aligned."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self._length,):
            raise ValueError(f"a mask has one entry per row ({self._length}); this one has shape {mask.shape}")
        return Table({name: array[mask] for name, array in self._columns.items()})

    def groups(self, by: str | Sequence[str]) -> list[tuple[tuple, Table]]:
        """The rows split by the values of the columns `by`, as `(key, table)` with keys sorted
        naturally (`natural`) and
        a missing value (NaN or None, written None in the key) after every present one."""
        names = [by] if isinstance(by, str) else list(by)
        keys = [tuple(plain(self[name][row]) for name in names) for row in range(self._length)]
        found: dict[tuple, list[int]] = {}
        for row, key in enumerate(keys):
            found.setdefault(key, []).append(row)
        out = []
        for key in sorted(found, key=_order):
            mask = np.zeros(self._length, dtype=bool)
            mask[found[key]] = True
            out.append((key, self.where(mask)))
        return out

    def rows(self) -> list[dict[str, Any]]:
        """Each row as a dict of plain JSON values: NaN, infinity and None as None."""
        return [{name: plain(array[row]) for name, array in self._columns.items()} for row in range(self._length)]
