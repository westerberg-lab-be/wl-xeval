"""The block interface: the catalogue, what a block must be, and what its result must hold."""

from __future__ import annotations

import json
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
        runs_last = 1
        use_problems = "not a method"

    assert blocks.block_problems(Bad) == [
        "name: 'Bad-Name' breaks the name rule",
        "version: 0 is not a whole number from 1",
        "needs: 'spikes' is not one of trials, events, eye_events, pupil, units, rf",
        "Settings: does not forbid unknown settings (extra='forbid')",
        "metrics: 'Value' breaks the name rule",
        "metrics.count_of: not a Metric",
        "metrics.rate.count: names 'nowhere', which is no metric of this block",
        "run: missing",
        "runs_last: 1 is not true or false",
        "use_problems: not callable"]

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


def test_the_public_pieces_import_without_wl_xpreproc():
    """wl-xonline's ask XE4: the live PC holds no wl-preproc. With its import made impossible, the
    session model, the declaration, the blocks, the past, the report and the runner all import, and
    neither wl-preproc nor matplotlib is loaded."""
    code = ("import sys\nsys.modules['wl_xpreproc'] = sys.modules['wl_preproc'] = None\n"
            "import wl_xeval.table, wl_xeval.session, wl_xeval.declaration, wl_xeval.blocks, wl_xeval.past, "
            "wl_xeval.report, wl_xeval.runner\n"
            "from wl_xeval.table import Table\nfrom wl_xeval.session import SessionView\n"
            "from wl_xeval.past import Past\nassert Past.empty().sessions() == []\n"
            "assert 'live_stream' in wl_xeval.session.SOURCES\n"
            "print(sorted(name for name, module in sys.modules.items()\n"
            "             if module is not None and name.split('.')[0] in ('wl_xpreproc', 'wl_preproc', 'matplotlib')))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_settings_models_forbid_unknown_keys_in_the_test_blocks():
    """The registry's own Settings are what `runner.run_block` resolves over; an unknown key there
    fails the block, never passes silently."""
    entry, numbers, _ = runner.run_block(Summary, _slice(), {"last_m": 3}, Past.empty())
    assert (entry.status, numbers) == ("failed", None)
    assert entry.reason.startswith("its settings are refused: ") and "last_m" in entry.reason



#: The settings each grouping block needs beyond its defaults.
_BASE = {"reaction_times": {"go_code": sim.GO_CODE},
         "eye_dynamics": {"epochs": {"after_go": {"align_code": sim.GO_CODE, "start_s": 0.0, "stop_s": 0.5}}}}


def _keyed_slice(looks=None):
    """Six answered trials with a saccade each: `odd_color` varies, `ring` never does (it is the
    conditions' alone), and `items` is a number that varies. `looks` gives each color's value
    (each color's name where none does)."""
    colors, items = ("red", "green", "red", "green", "red", "green"), (4, 4, 8, 8, 12, 12)
    looks = looks or {}
    trials = [SimTrial("correct", target_place=0, set_size=6,
                       settings={"odd_color": looks.get(color, color), "ring": 8, "items": n})
              for color, n in zip(colors, items, strict=True)]
    truths = [sim.EyeTruth(k, 0.15 + 0.01 * k, (10.0, 0.0), (), 1.0) for k in range(1, 7)]
    view = sim.with_synthetic_eye(sim.synthetic_session(trials), truths)
    return view.for_task("sim_task")


def _grouping_blocks():
    return {name: block for name, block in blocks.BLOCKS.items() if "by" in block.Settings.model_fields}


def _keyed_run(block, by, looks=None):
    settings = block.Settings(**{**_BASE.get(block.name, {}), "by": by})
    return block().run(_keyed_slice(looks), settings, Past.empty())


def _tables(result):
    return {name: table.rows() for name, table in result.tables.items()}


def test_every_grouping_block_labels_a_structured_setting_briefly():
    """XE-008: grouped by the pop-out's `odd_color`, a Disc each trial, every grouping block names
    its groups "green" and "red" in its figures and in its tables' `group_label`, and keeps the
    Disc's whole value in the key column; the slope's `where` finds a Disc by that label too."""
    from matplotlib.text import Text

    from wl_xeval.figures import polish_problems
    from wl_xeval.reaction_times import ReactionTimes

    def disc(color):
        light = {"class": "ColorSetLight", "fields": {"color": color, "colorset": "isohue", "fraction": 1.0,
                                                      "luminance": {"class": "P", "fields": {"name": "lum"}},
                                                      "saturation": 1.0}}
        return {"class": "Disc", "fields": {"color": light, "contrast": None, "size": 1.0}}

    discs = {"red": disc("red"), "green": disc("green")}
    for name, block in _grouping_blocks().items():
        result = _keyed_run(block, ("odd_color",), discs)
        keyed = [rows for rows in _tables(result).values() if rows and "group_label" in rows[0]]
        assert keyed, name
        for rows in keyed:
            assert {row["group_label"] for row in rows} == {"red", "green"}, name
            assert all(json.loads(row["setting_odd_color"]) == discs[row["group_label"]] for row in rows), name
        shown = [text.get_text() for figure in result.figures for text in figure.figure.findobj(Text)]
        assert not any("{" in text or "Disc" in text for text in shown), name
        assert any(text.startswith(("Red", "red")) for text in shown), name
        assert all(polish_problems(figure.figure) == [] for figure in result.figures), name
    settings = ReactionTimes.Settings(go_code=sim.GO_CODE, slope_by="items", slope_where={"odd_color": "red"})
    found = ReactionTimes().run(_keyed_slice(discs), settings, Past.empty())
    assert found.metrics["slope_s_per_item"] == pytest.approx(0.005)


def test_every_grouping_block_takes_a_setting_by_its_own_name():
    """The coordinator's ruling (2026-12-06): a `by` key may be a task setting's own name, resolved
    to its `setting_<name>` column by the shared key helper, in every block that groups."""
    grouping = _grouping_blocks()
    assert {"behavior_summary", "eye_dynamics", "outcome_grid", "reaction_times"} <= set(grouping)
    for name, block in grouping.items():
        by_name, by_column = _keyed_run(block, ("odd_color",)), _keyed_run(block, ("setting_odd_color",))
        assert _tables(by_name) == _tables(by_column), name
        assert by_name.notes == by_column.notes and not any("odd_color'" in note for note in by_name.notes), name
        keyed = [rows for rows in _tables(by_name).values() if rows and "setting_odd_color" in rows[0]]
        assert keyed and all({row["setting_odd_color"] for row in rows} == {"red", "green"} for rows in keyed), name
        assert _tables(by_name) != _tables(_keyed_run(block, ())), name


def test_every_grouping_block_takes_a_setting_that_never_varied():
    """A setting held only as its conditions' constant groups as one value, under `setting_<name>`,
    rather than being left out as missing."""
    for name, block in _grouping_blocks().items():
        result = _keyed_run(block, ("ring",))
        assert not any("'ring'" in note for note in result.notes), name
        keyed = [rows for rows in _tables(result).values() if rows and "setting_ring" in rows[0]]
        assert keyed and all({row["setting_ring"] for row in rows} == {8} for rows in keyed), name
        missing = _keyed_run(block, ("nonesuch",))
        assert "by: the trials have no column or setting 'nonesuch', so it is left out of the groups" in \
            missing.notes, name


def test_the_slope_takes_a_setting_by_its_own_name():
    from wl_xeval.reaction_times import ReactionTimes

    def slope(**these):
        settings = ReactionTimes.Settings(go_code=sim.GO_CODE, **these)
        return ReactionTimes().run(_keyed_slice(), settings, Past.empty())

    by_name = slope(slope_by="items", slope_where={"odd_color": "red"})
    assert by_name.metrics["slope_s_per_item"] == pytest.approx(
        slope(slope_by="setting_items", slope_where={"setting_odd_color": "red"}).metrics["slope_s_per_item"])
    # Red trials 1, 3, 5 have 4, 8, 12 items and saccades 0.16, 0.18, 0.20 s after the go.
    assert by_name.metrics["slope_s_per_item"] == pytest.approx(0.005)
    assert [note for note in by_name.notes if note.startswith("slope")] == []
    assert [note for note in slope(slope_by="ring").notes if note.startswith("slope")] == [
        "slope: one level of 'ring' holds a reaction time, and a slope takes two or more"]
