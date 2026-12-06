"""Expectations: met, not met, or not evaluable with the reason, never `met` without a basis to
see (the plan's Review Focus 4). Each result carries its expectation's basis whole."""

from __future__ import annotations

import datetime as dt

import pytest

from wl_xeval.blocks import Metric
from wl_xeval.declaration import Expectation
from wl_xeval.expectations import evaluate
from wl_xeval.report import BlockEntry, BlockNumbers

CATALOGUE = {"test_summary.n_trials": Metric("trials", "every trial", flaggable=False),
             "test_summary.percent_correct": Metric("fraction", "correct over every trial", count="n_trials"),
             "test_summary.rt_ms": Metric("ms", "a reaction time"),
             "test_eye.n_saccades": Metric("saccades", "offline saccades")}


def _numbers(**metrics) -> BlockNumbers:
    return BlockNumbers(block="test_summary", block_version=2, metrics=metrics, units={key: "u" for key in metrics})


def _ran(name: str = "test_summary") -> BlockEntry:
    return BlockEntry(name=name, version=2, status="ran", numbers=f"{name}/numbers.json")


def _expect(metric: str = "test_summary.percent_correct", basis: str = "engineering: a test", **bounds) -> Expectation:
    return Expectation(id="bar", metric=metric, basis=basis, **bounds)


def _one(expectation: Expectation, numbers=None, entries=None):
    numbers = {"test_summary": _numbers(n_trials=60, percent_correct=0.8, rt_ms=None)} if numbers is None else numbers
    entries = {"test_summary": _ran()} if entries is None else entries
    (result,) = evaluate([expectation], numbers, entries, CATALOGUE)
    return result


def test_met_and_not_met_are_inclusive_bounds():
    at_least = _expect(at_least=0.8)
    for value, result in ((0.8, "met"), (0.79, "not_met"), (0.95, "met")):
        judged = _one(at_least, {"test_summary": _numbers(n_trials=60, percent_correct=value)})
        assert (judged.result, judged.value, judged.n, judged.at_least, judged.at_most) == (result, value, 60, 0.8,
                                                                                              None)
    assert _one(at_least, {"test_summary": _numbers(n_trials=60, percent_correct=0.79)}).reason == (
        "0.79 is below at_least 0.8")
    at_most = _expect(at_most=0.3)
    for value, result in ((0.3, "met"), (0.31, "not_met"), (0.0, "met")):
        assert _one(at_most, {"test_summary": _numbers(n_trials=60, percent_correct=value)}).result == result
    above = _one(at_most, {"test_summary": _numbers(n_trials=60, percent_correct=0.31)})
    assert (above.reason, above.value, above.n, above.at_least, above.at_most) == (
        "0.31 is above at_most 0.3", 0.31, 60, None, 0.3)
    both = _expect(at_least=0.2, at_most=0.3)
    for value, result in ((0.2, "met"), (0.3, "met"), (0.25, "met"), (0.19, "not_met"), (0.31, "not_met")):
        assert _one(both, {"test_summary": _numbers(n_trials=60, percent_correct=value)}).result == result
    assert _one(both).reason == "0.8 is above at_most 0.3"
    assert _one(_expect(at_least=0.8)).reason == ""


def test_too_few_trials_is_not_evaluable():
    """Review Focus 4: a count below `min_n` is never met, whatever the value."""
    expectation = _expect(at_least=0.8, min_n=50)
    low = _one(expectation, {"test_summary": _numbers(n_trials=49, percent_correct=1.0)})
    assert (low.result, low.reason, low.value, low.n) == ("not_evaluable", "49 trials, needs 50", 1.0, 49)
    assert _one(expectation, {"test_summary": _numbers(n_trials=50, percent_correct=1.0)}).result == "met"
    assert _one(expectation, {"test_summary": _numbers(n_trials=0, percent_correct=None)}).reason == (
        "0 trials, needs 50")
    bare = {key: metric for key, metric in CATALOGUE.items() if key != "test_summary.n_trials"}
    (unlisted,) = evaluate([expectation], {"test_summary": _numbers(n_trials=49, percent_correct=1.0)},
                           {"test_summary": _ran()}, bare)
    assert unlisted.reason == "49 n_trials, needs 50"
    no_count = _one(expectation, {"test_summary": _numbers(n_trials=None, percent_correct=1.0)})
    assert (no_count.result, no_count.reason, no_count.value, no_count.n) == (
        "not_evaluable", "test_summary.n_trials, the count min_n holds to, has no value this session", 1.0, None)
    uncounted = _one(_expect("test_summary.rt_ms", at_most=300, min_n=10),
                     {"test_summary": _numbers(n_trials=60, rt_ms=250)})
    assert (uncounted.result, uncounted.reason, uncounted.value, uncounted.n) == (
        "not_evaluable", "min_n is 10, but test_summary.rt_ms names no count to hold to it", 250, None)


def test_a_missing_metric_or_a_block_that_did_not_run_is_not_evaluable():
    missing = _one(_expect("test_summary.rt_ms", at_most=300))
    assert (missing.result, missing.reason, missing.value) == (
        "not_evaluable", "test_summary.rt_ms has no value this session", None)
    absent = _one(_expect("test_summary.rt_ms", at_most=300), {"test_summary": _numbers(n_trials=3)})
    assert absent.reason == "test_summary.rt_ms has no value this session"
    counted = _one(_expect(at_least=0.5), {"test_summary": _numbers(n_trials=60, percent_correct=None)})
    assert (counted.result, counted.reason, counted.value, counted.n) == (
        "not_evaluable", "test_summary.percent_correct has no value this session", None, 60)
    (uncatalogued,) = evaluate([_expect(at_least=0.5)], {"test_summary": _numbers(n_trials=60, percent_correct=0.9)},
                               {"test_summary": _ran()}, {})
    assert (uncatalogued.result, uncatalogued.n) == ("met", None)
    skipped = BlockEntry(name="test_eye", version=1, status="skipped", reason="no eye data in this file")
    judged = _one(_expect("test_eye.n_saccades", at_least=1), entries={"test_summary": _ran(), "test_eye": skipped})
    assert (judged.result, judged.reason, judged.value, judged.n) == (
        "not_evaluable", "test_eye skipped: no eye data in this file", None, None)
    failed = BlockEntry(name="test_summary", version=2, status="failed", reason="ZeroDivisionError: division by zero",
                        numbers="test_summary/numbers.json")
    judged = _one(_expect(at_least=0.5), {"test_summary": _numbers(n_trials=None, percent_correct=None)},
                  {"test_summary": failed})
    assert (judged.result, judged.reason) == (
        "not_evaluable", "test_summary failed: ZeroDivisionError: division by zero")
    quiet = BlockEntry(name="test_eye", version=1, status="skipped")
    assert _one(_expect("test_eye.n_saccades", at_least=1), entries={"test_eye": quiet}).reason == "test_eye skipped"
    assert _one(_expect("test_eye.n_saccades", at_least=1), entries={}).reason == (
        "test_eye is not among this task's blocks")
    kept_none = _one(_expect("test_eye.n_saccades", at_least=1), numbers={}, entries={"test_eye": _ran("test_eye")})
    assert kept_none.reason == "test_eye ran, but its numbers were not kept"


def test_the_basis_is_carried_whole():
    cited = _one(_expect(at_least=0.8, basis="[@treisman1980; @wolfe1994]"))
    assert (cited.basis.kind, cited.basis.keys, cited.basis.date, cited.basis.text) == (
        "citation", ["treisman1980", "wolfe1994"], None, "")
    rule = _one(_expect(at_least=0.8, basis="pi 2026-12-06: 80% of the last 50 trials"))
    assert (rule.basis.kind, rule.basis.keys, rule.basis.date, rule.basis.text) == (
        "pi_rule", [], dt.date(2026, 12, 6), "80% of the last 50 trials")
    default = _one(Expectation(id="floor", metric="test_summary.percent_correct", at_least=0.5,
                               basis="engineering: above chance", note="a floor, not a goal"))
    assert (default.id, default.metric, default.basis.kind, default.basis.text, default.note) == (
        "floor", "test_summary.percent_correct", "engineering", "above chance", "a floor, not a goal")


def test_every_expectation_is_judged_in_order():
    expectations = [Expectation(id=f"e{index}", metric="test_summary.percent_correct", at_least=bound,
                                basis="engineering: a test") for index, bound in enumerate((0.9, 0.5, 0.8))]
    results = evaluate(expectations, {"test_summary": _numbers(n_trials=60, percent_correct=0.8)},
                       {"test_summary": _ran()}, CATALOGUE)
    assert [(result.id, result.result) for result in results] == [("e0", "not_met"), ("e1", "met"), ("e2", "met")]
    assert evaluate([], {}, {}, CATALOGUE) == []


@pytest.mark.parametrize("value, shown", [(0.123456789, "0.123456789"), (1234567.0, "1234567"), (3.0, "3")])
def test_numbers_in_a_reason_are_written_whole(value, shown):
    judged = _one(_expect(at_least=value * 2), {"test_summary": _numbers(n_trials=60, percent_correct=value)})
    assert judged.reason.startswith(f"{shown} is below at_least ")
