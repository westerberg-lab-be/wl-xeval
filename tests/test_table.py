"""`Table`: equal-length, read-only numpy columns, and rows that are plain JSON."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from wl_xeval.table import Table, natural


def test_rows_are_json_ready():
    table = Table({"x": np.array([1.5, np.nan]), "n": np.array([3, 4], dtype=np.int64), "s": ["a", "b"],
                   "inf": np.array([np.inf, 2.0])})
    rows = table.rows()
    assert rows == [{"x": 1.5, "n": 3, "s": "a", "inf": None}, {"x": None, "n": 4, "s": "b", "inf": 2.0}]
    assert type(rows[0]["n"]) is int
    assert type(rows[0]["s"]) is str
    assert type(rows[0]["x"]) is float
    json.dumps(rows, allow_nan=False)


def test_groups_sort_keys_and_put_missing_last():
    table = Table({"k": [2.0, None, 1.0, 2.0], "v": [10, 20, 30, 40]})
    groups = table.groups("k")
    assert [key for key, _ in groups] == [(1.0,), (2.0,), (None,)]
    assert [list(part["v"]) for _, part in groups] == [[30], [10, 40], [20]]

    text = Table.from_rows([{"a": "b", "b": 1}, {"a": None, "b": 1}, {"a": "a", "b": 2}, {"a": "a", "b": 1}])
    assert [key for key, _ in text.groups(["a", "b"])] == [("a", 1), ("a", 2), ("b", 1), (None, 1)]
    assert [len(part) for _, part in text.groups(("a", "b"))] == [1, 1, 1, 1]


def test_text_keys_sort_naturally():
    """The coordinator's ruling (2026-12-06): "name 2" before "name 10"."""
    table = Table({"k": ["name 10", "name 2", "b1", "name 1", None, "a"]})
    assert [key for key, _ in table.groups("k")] == [("a",), ("b1",), ("name 1",), ("name 2",), ("name 10",),
                                                     (None,)]
    assert sorted(["c10", "c9", "c", "10", "9"], key=natural) == ["9", "10", "c", "c9", "c10"]


def test_where_keeps_columns_aligned():
    table = Table({"id": [1, 2, 3, 4], "name": ["w", "x", "y", "z"], "t": [0.1, 0.2, 0.3, 0.4]})
    kept = table.where(table["id"] % 2 == 0)
    assert len(kept) == 2
    assert kept.rows() == [{"id": 2, "name": "x", "t": 0.2}, {"id": 4, "name": "z", "t": 0.4}]
    assert kept.columns == ("id", "name", "t")
    with pytest.raises(ValueError, match="mask"):
        table.where([True, False])


def test_columns_are_read_only():
    source = np.array([1.0, 2.0])
    table = Table({"x": source, "s": ["a", None]})
    with pytest.raises(ValueError):
        table["x"][0] = 9.0
    with pytest.raises(ValueError):
        table["s"][0] = "b"
    source[0] = 9.0  # the table holds its own copy
    assert table["x"][0] == 1.0


def test_columns_must_be_one_length():
    with pytest.raises(ValueError, match="length"):
        Table({"a": [1, 2], "b": [1]})
    assert len(Table({})) == 0
    assert len(Table({"a": [1, 2, 3]})) == 3


def test_from_rows_infers_each_column_and_marks_what_is_missing():
    table = Table.from_rows([{"i": 1, "f": 1, "b": True, "s": "x", "o": {"k": 1}},
                             {"i": 2, "f": None, "b": False, "o": [1]}],
                            columns=["i", "f", "b", "s", "o", "none"])
    assert table.columns == ("i", "f", "b", "s", "o", "none")
    assert table["i"].dtype == np.int64
    assert table["f"].dtype == np.float64 and math.isnan(table["f"][1])
    assert table["b"].dtype == bool
    assert list(table["s"]) == ["x", None]
    assert table["none"].dtype == np.float64 and np.isnan(table["none"]).all()
    assert table.has("o") and not table.has("p")
    assert "o" in table and "p" not in table
    assert table.rows()[0]["o"] == {"k": 1}
    assert Table.from_rows([], columns=["a"]).columns == ("a",)
    assert len(Table.from_rows([], columns=["a"])) == 0
    with pytest.raises(KeyError, match="p"):
        table["p"]
