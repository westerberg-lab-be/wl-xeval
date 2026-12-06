"""Flags: a robust z against the animal's recent sessions, and a note, never a flag, when the history
is too short or too flat to judge (the plan's Review Focus 3)."""

from __future__ import annotations

import pytest

from wl_xeval.declaration import BlockUse, Declaration, FlagSettings
from wl_xeval.flags import MAD_SCALE, NEURAL_NEEDS, flag, watched
from wl_xeval.report import FlagResult

SETTINGS = FlagSettings(window=10, threshold=3, min_sessions=5)
METRIC = "test_summary.percent_correct"


def _history(*values: float) -> list[tuple[str, float]]:
    return [(f"s{index:02d}", float(value)) for index, value in enumerate(values)]


def test_a_departure_is_flagged():
    result = flag(METRIC, 30, _history(10, 11, 9, 10, 12, 10), SETTINGS)
    assert isinstance(result, FlagResult)
    assert (result.metric, result.value, result.direction, result.median, result.n_past) == (METRIC, 30, "above", 10, 6)
    assert result.scale == pytest.approx(1.4826 * 0.5)
    assert result.z == pytest.approx(20 / (1.4826 * 0.5))
    assert (result.threshold, result.window) == (3, 10)
    assert result.compared == ["s00", "s01", "s02", "s03", "s04", "s05"]
    assert MAD_SCALE == 1.4826


def test_a_departure_below_is_flagged_below():
    result = flag(METRIC, 2, _history(10, 11, 9, 10, 12, 10), SETTINGS)
    assert (result.direction, result.z) == ("below", pytest.approx(-8 / (1.4826 * 0.5)))


def test_within_the_threshold_is_a_note_and_the_threshold_itself_is_within():
    # 1.4826 * MAD over [1, 2, 3, 4, 5] is 1.4826, and 3 + 3 * 1.4826 gives z exactly 3.0.
    at = flag(METRIC, 3 + 3 * 1.4826, _history(1, 2, 3, 4, 5), SETTINGS)
    assert at == "z = 3.00 against 5 past sessions, within the threshold 3"
    assert isinstance(flag(METRIC, 3 + 3.01 * 1.4826, _history(1, 2, 3, 4, 5), SETTINGS), FlagResult)
    assert isinstance(flag(METRIC, 3 - 3.01 * 1.4826, _history(1, 2, 3, 4, 5), SETTINGS), FlagResult)
    assert flag(METRIC, 3.5, _history(1, 2, 3, 4, 5), SETTINGS) == (
        "z = 0.34 against 5 past sessions, within the threshold 3")
    low = flag(METRIC, 2, _history(1, 2, 3, 4, 5), FlagSettings(threshold=0.5, min_sessions=5))
    assert low.model_dump() == {
        "metric": METRIC, "value": 2, "median": 3, "scale": 1.4826, "z": pytest.approx(-1 / 1.4826), "threshold": 0.5,
        "window": 10, "n_past": 5, "direction": "below", "compared": ["s00", "s01", "s02", "s03", "s04"]}


def test_no_flag_below_min_sessions():
    """Review Focus 3: too short a history raises no flag, and says why."""
    assert flag(METRIC, 100, _history(10, 11, 9, 10), SETTINGS) == "4 past sessions, needs 5"
    assert flag(METRIC, 100, _history(10), SETTINGS) == "1 past session, needs 5"
    assert flag(METRIC, 100, [], SETTINGS) == "0 past sessions, needs 5"
    assert isinstance(flag(METRIC, 100, _history(10, 11, 9, 10, 12), SETTINGS), FlagResult)
    # The window decides how many are compared: a long history in a short window is still short.
    assert flag(METRIC, 100, _history(*range(20)), FlagSettings(window=3, min_sessions=5)) == (
        "3 past sessions, needs 5")


def test_a_flat_history_flags_nothing_and_says_so():
    """Review Focus 3: a median absolute deviation of 0 raises no flag, and says why."""
    note = flag(METRIC, 8, _history(7, 7, 7, 7, 7), SETTINGS)
    assert note == "flat history: every past value was 7"
    mostly = flag(METRIC, 80, _history(7, 7, 7, 8, 9), SETTINGS)
    assert mostly == "flat history: the median absolute deviation of the 5 past values is 0 (their median is 7)"
    assert flag(METRIC, 0.25, _history(0.5, 0.5, 0.5, 0.5, 0.5), SETTINGS) == (
        "flat history: every past value was 0.5")


def test_only_the_last_window_is_compared():
    history = _history(*[10 + index % 3 for index in range(20)])
    result = flag(METRIC, 100, history, SETTINGS)
    assert result.compared == [identifier for identifier, _ in history[-10:]]
    assert (result.n_past, result.window) == (10, 10)
    # The median is the window's: twenty values of 0 before ten of 10 would put it at 0.
    old_then_new = [(f"old{index}", 0.0) for index in range(20)] + _history(9, 10, 11, 10, 9, 11, 10, 10, 11, 9)
    assert flag(METRIC, 100, old_then_new, SETTINGS).median == 10


def test_a_missing_value_is_a_note():
    assert flag(METRIC, None, _history(10, 11, 9, 10, 12, 10), SETTINGS) == (
        "no value this session, so nothing is compared")
    assert flag(METRIC, float("nan"), _history(10, 11, 9, 10, 12, 10), SETTINGS) == (
        "no value this session, so nothing is compared")
    assert flag(METRIC, None, [], SETTINGS) == "no value this session, so nothing is compared"


def _declaration(**fields) -> Declaration:
    return Declaration(format=1, task="sim_task", title="t", designed_by=(), **fields)


def test_watched_metrics_take_their_blocks_own_settings_over_the_declarations():
    declaration = _declaration(
        flags=FlagSettings(window=20, threshold=4, watch=("test_summary.percent_correct", "test_eye.n_saccades")),
        blocks=[BlockUse(name="test_summary", flags=FlagSettings(threshold=2.5)),
                BlockUse(name="test_eye", flags=FlagSettings(watch=("test_eye.n_saccades", "test_eye.rate"))),
                BlockUse(name="test_other")])
    got = watched(declaration)
    assert [metric for metric, _ in got] == ["test_summary.percent_correct", "test_eye.n_saccades", "test_eye.rate"]
    summary, eye, rate = (settings for _, settings in got)
    assert (summary.window, summary.threshold, summary.min_sessions) == (20, 2.5, 5)
    assert (eye.window, eye.threshold, eye.min_sessions) == (20, 4, 5)
    assert rate == eye
    assert watched(_declaration(blocks=[BlockUse(name="test_summary")])) == []


def test_neural_needs_are_the_units_and_the_receptive_field_map():
    """The PI's rule (2026-12-06): a neural metric is compared within one brain area."""
    assert NEURAL_NEEDS == frozenset({"units", "rf"})
