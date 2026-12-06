"""The block interface: the catalogue, what a block must be, and what its result must hold."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from _blocks import REGISTRY, Extra, Missing, Summary, reset
from pydantic import BaseModel

from wl_xeval import blocks, runner, sim
from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.past import Past
from wl_xeval.sim import SimTrial
from wl_xeval.table import Table


def _slice():
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("error"), SimTrial("correct")])
    return view.for_task("sim_task")


def test_the_catalogue_describes_each_block():
    catalogue = blocks.catalogue({"test_summary": Summary})
    assert catalogue["schema"] == "wl-xeval/blocks/1"
    (entry,) = catalogue["blocks"]
    assert entry["name"] == "test_summary"
    assert entry["version"] == 2
    assert entry["needs"] == ["trials"]
    assert entry["settings"] == Summary.Settings.model_json_schema()
    assert entry["settings"]["properties"]["last_n"]["default"] == 50
    assert entry["metrics"] == {
        "n_trials": {"unit": "trials", "description": "every trial of the task", "flaggable": False, "count": None},
        "percent_correct": {"unit": "fraction", "description": "correct over every trial", "flaggable": True,
                            "count": "n_trials"}}


def test_the_catalogue_is_sorted_and_reads_blocks_by_default(monkeypatch):
    assert [entry["name"] for entry in blocks.catalogue(REGISTRY)["blocks"]] == sorted(REGISTRY)
    assert [entry["name"] for entry in blocks.catalogue()["blocks"]] == sorted(blocks.BLOCKS)
    monkeypatch.setattr(blocks, "BLOCKS", {"test_summary": Summary})
    assert [entry["name"] for entry in blocks.catalogue()["blocks"]] == ["test_summary"]


def test_every_registered_block_keeps_the_interface():
    """Each block in `BLOCKS` is held to the interface here, under its own name."""
    assert "behavior_summary" in blocks.BLOCKS
    assert all(blocks.block_problems(block) == [] for block in blocks.BLOCKS.values())
    assert all(name == block.name for name, block in blocks.BLOCKS.items())
    assert [blocks.block_problems(block) for block in REGISTRY.values()] == [[]] * len(REGISTRY)


def test_a_block_breaking_the_interface_is_named():
    class Loose(BaseModel):
        x: int = 1

    class Bad:
        name = "Bad-Name"
        version = 0
        needs = frozenset({"trials", "spikes"})
        Settings = Loose
        metrics = {"Value": Metric("count", "v"), "count_of": "not a metric",
                   "rate": Metric("hz", "r", count="nowhere")}

    assert blocks.block_problems(Bad) == [
        "name: 'Bad-Name' breaks the name rule",
        "version: 0 is not a whole number from 1",
        "needs: 'spikes' is not one of trials, events, eye_events, pupil, units, rf",
        "Settings: does not forbid unknown settings (extra='forbid')",
        "metrics: 'Value' breaks the name rule",
        "metrics.count_of: not a Metric",
        "metrics.rate.count: names 'nowhere', which is no metric of this block",
        "run: missing"]

    class Worse:
        version = True
        needs = {"trials"}
        Settings = dict
        metrics = {}

    assert blocks.block_problems(Worse) == ["name: None breaks the name rule",
                                            "version: True is not a whole number from 1",
                                            "needs: {'trials'} is not a frozenset", "Settings: not a pydantic model",
                                            "metrics: none declared", "run: missing"]


def test_a_result_must_give_exactly_the_declared_metrics():
    reset()
    entry, numbers, figures = runner.run_block(Extra, _slice(), {}, Past.empty())
    assert (entry.status, numbers, figures) == ("failed", None, ())
    assert "'surplus'" in entry.reason and "does not declare" in entry.reason
    entry, numbers, _ = runner.run_block(Missing, _slice(), {}, Past.empty())
    assert (entry.status, numbers) == ("failed", None)
    assert entry.reason == "did not return its metric 'other'"
    assert blocks.result_problems(Extra, BlockResult({"value": 1.0, "surplus": 2.0})) == [
        "returned metric 'surplus', which it does not declare"]


@pytest.mark.parametrize("value", ["0.5", True, np.bool_(True), np.array([1.0, 2.0]), [1.0], {"a": 1}])
def test_a_metric_must_be_a_number_or_none(value):
    assert blocks.result_problems(Missing, BlockResult({"value": value, "other": None})) == [
        f"metric 'value' is {value!r}, not a number or None"]


@pytest.mark.parametrize("value", [None, 1, 0.5, float("nan"), np.int64(3), np.float32(0.25)])
def test_numbers_and_none_are_metrics(value):
    assert blocks.result_problems(Missing, BlockResult({"value": value, "other": 1})) == []


def test_tables_figures_and_notes_are_checked():
    result = BlockResult({"value": 1, "other": 2},
                         tables={"Bad Name": Table({"a": [1]}), "rows": [{"a": 1}]},
                         figures=(Figure("fine", "t", "a", None), Figure("fine", "t", "a", None),
                                  Figure("no good", "t", "a", None), "a picture"),
                         notes=("text", 3))
    assert blocks.result_problems(Missing, result) == [
        "table 'Bad Name': its name breaks the name rule",
        "table 'rows' is list, not a Table",
        "figure 'fine' is given twice",
        "figure 'no good': its name breaks the name rule",
        "a figure is str, not a Figure",
        "a note is int, not text"]
    assert blocks.result_problems(Missing, {"value": 1}) == ["run returned dict, not a BlockResult"]


def test_the_public_pieces_import_without_wl_preproc():
    """wl-xonline's ask XE4: the live PC holds no wl-preproc. With its import made impossible, the
    session model, the declaration, the blocks, the past, the report and the runner all import, and
    neither wl-preproc nor matplotlib is loaded."""
    code = ("import sys\nsys.modules['wl_preproc'] = None\n"
            "import wl_xeval.table, wl_xeval.session, wl_xeval.declaration, wl_xeval.blocks, wl_xeval.past, "
            "wl_xeval.report, wl_xeval.runner\n"
            "from wl_xeval.table import Table\nfrom wl_xeval.session import SessionView\n"
            "from wl_xeval.past import Past\nassert Past.empty().sessions() == []\n"
            "assert 'live_stream' in wl_xeval.session.SOURCES\n"
            "print(sorted(name for name, module in sys.modules.items()\n"
            "             if module is not None and name.split('.')[0] in ('wl_preproc', 'matplotlib')))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_settings_models_forbid_unknown_keys_in_the_test_blocks():
    """The registry's own Settings are what `runner.run_block` resolves over; an unknown key there
    fails the block, never passes silently."""
    entry, numbers, _ = runner.run_block(Summary, _slice(), {"last_m": 3}, Past.empty())
    assert (entry.status, numbers) == ("failed", None)
    assert entry.reason.startswith("its settings are refused: ") and "last_m" in entry.reason

