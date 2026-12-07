"""The `outcome_grid` block (wl-xonline's ask XE3): each way the trials ended, by condition and by
the array's target place, and percent correct in each cell, with `behavior_summary`'s meaning of
correct. wl-xonline's first live block, so it needs the trials alone and may be declared `online`
or `both`."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.text import Text
from pydantic import ValidationError

from wl_xeval import behavior_summary, blocks, declaration, preproc, runner, sim
from wl_xeval.figures import INK, PAPER, polish_problems
from wl_xeval.outcome_grid import OutcomeGrid
from wl_xeval.past import Past
from wl_xeval.report import dump
from wl_xeval.sim import SimTrial

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


def _run(task, **settings):
    return OutcomeGrid().run(task, OutcomeGrid.Settings(**settings), Past.empty())


def _trial(outcome, condition="alone", place=None, **more):
    return SimTrial(outcome, condition=condition, target_place=place, set_size=None if place is None else 6, **more)


def _popout():
    """Two conditions, three places, with each way of ending somewhere."""
    trials = [_trial("correct", "alone", 0), _trial("correct", "alone", 0), _trial("wrong_target", "alone", 0),
              _trial("correct", "alone", 2), _trial("no_fixation", "alone", None),
              _trial("correct", "crowd", 0), _trial("abort", "crowd", 1), _trial("abort", "crowd", 1),
              _trial("correct_reject", "crowd", None)]
    return _slice(sim.synthetic_session(trials))


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["outcome_grid"] is OutcomeGrid
    assert blocks.block_problems(OutcomeGrid) == []
    assert (OutcomeGrid.name, OutcomeGrid.version, OutcomeGrid.needs) == ("outcome_grid", 2, frozenset({"trials"}))
    defaults = OutcomeGrid.Settings()
    assert defaults.by == ("condition", "target_place")
    assert defaults.correct == behavior_summary.BehaviorSummary.Settings().correct == behavior_summary.CORRECT
    assert defaults.answered == behavior_summary.BehaviorSummary.Settings().answered == behavior_summary.ANSWERED
    assert {key: (metric.unit, metric.flaggable) for key, metric in OutcomeGrid.metrics.items()} == {
        "n_trials": ("trials", False), "n_cells": ("cells", False)}
    with pytest.raises(ValidationError):
        OutcomeGrid.Settings(by_place=True)


def test_each_cell_counts_each_outcome_and_its_percent_correct():
    result = _run(_popout())
    assert result.metrics == {"n_trials": 9, "n_cells": 6}
    assert result.tables["cells"].rows() == [
        {"condition": "alone", "target_place": 0, "group_label": "alone, 0",
         "n": 3, "n_correct": 2, "n_wrong_target": 1, "n_correct_reject": 0,
         "n_no_fixation": 0, "n_abort": 0, "n_answered": 3, "percent_correct": pytest.approx(2 / 3)},
        {"condition": "alone", "target_place": 2, "group_label": "alone, 2",
         "n": 1, "n_correct": 1, "n_wrong_target": 0, "n_correct_reject": 0,
         "n_no_fixation": 0, "n_abort": 0, "n_answered": 1, "percent_correct": 1.0},
        {"condition": "alone", "target_place": None, "group_label": "alone, none",
         "n": 1, "n_correct": 0, "n_wrong_target": 0,
         "n_correct_reject": 0, "n_no_fixation": 1, "n_abort": 0, "n_answered": 0, "percent_correct": None},
        {"condition": "crowd", "target_place": 0, "group_label": "crowd, 0",
         "n": 1, "n_correct": 1, "n_wrong_target": 0, "n_correct_reject": 0,
         "n_no_fixation": 0, "n_abort": 0, "n_answered": 1, "percent_correct": 1.0},
        {"condition": "crowd", "target_place": 1, "group_label": "crowd, 1",
         "n": 2, "n_correct": 0, "n_wrong_target": 0, "n_correct_reject": 0,
         "n_no_fixation": 0, "n_abort": 2, "n_answered": 2, "percent_correct": 0.0},
        {"condition": "crowd", "target_place": None, "group_label": "crowd, none",
         "n": 1, "n_correct": 0, "n_wrong_target": 0,
         "n_correct_reject": 1, "n_no_fixation": 0, "n_abort": 0, "n_answered": 1, "percent_correct": 1.0}]
    assert list(result.tables["cells"].columns) == [
        "condition", "target_place", "group_label", "n", "n_correct", "n_wrong_target", "n_correct_reject", "n_no_fixation",
        "n_abort", "n_answered", "percent_correct"]


def test_a_whole_numbered_key_is_written_whole():
    rows = _run(_popout()).tables["cells"].rows()
    assert [type(row["target_place"]) for row in rows[:2]] == [int, int]
    text = dump(runner.run_block(OutcomeGrid, _popout(), {}, Past.empty())[1]).decode()
    assert '"target_place":0,' in text and '"target_place":0.0' not in text



def test_an_abort_is_counted_wrong_in_its_cell():
    """The PI's rule of 2026-12-06, "Count it as wrong", through behavior_summary's `ANSWERED`: an
    abort is in `n_abort` and `n_answered`, and not in the percent correct; a fixation break in neither."""
    trials = [_trial("correct", "crowd", 1), _trial("abort", "crowd", 1), _trial("abort", "crowd", 1),
              _trial("fixation_break", "crowd", 1)]
    (row,) = _run(_slice(sim.synthetic_session(trials))).tables["cells"].rows()
    assert (row["n"], row["n_abort"], row["n_answered"], row["percent_correct"]) == (4, 2, 3, pytest.approx(1 / 3))


def test_no_response_and_a_catch_break_are_counted_wrong_in_their_cells():
    """The PI's rules of 2026-12-07, through behavior_summary's `ANSWERED`: no response after the go
    is an answer and wrong, as the rig counts it, and so is a break on a catch trial, which the rig
    ignores until wl-xcon is changed to agree."""
    trials = [_trial("correct", "crowd", 1), _trial("no_response", "crowd", 1), _trial("no_response", "crowd", 1),
              _trial("correct_reject", "crowd", None), _trial("catch_break", "crowd", None),
              _trial("fixation_break", "crowd", None)]
    shown, catch = _run(_slice(sim.synthetic_session(trials))).tables["cells"].rows()
    assert (shown["n"], shown["n_no_response"], shown["n_answered"], shown["percent_correct"]) == (
        3, 2, 3, pytest.approx(1 / 3))
    assert (catch["n"], catch["n_catch_break"], catch["n_answered"], catch["percent_correct"]) == (3, 1, 2, 0.5)

def test_the_reference_session_by_condition_and_place(preproc_root):
    result = _run(_slice(_read(REFERENCE_MAC)))
    rows = result.tables["cells"].rows()
    places = sorted({row["target_place"] for row in rows if row["target_place"] is not None})
    assert places == [0]
    assert [(row["condition"], row["target_place"], row["n"], row["n_correct"], row["n_abort"], row["n_no_fixation"],
             row["percent_correct"]) for row in rows] == [
        ("alone", 0, 4, 1, 3, 0, 0.25), ("alone", None, 1, 0, 0, 1, None)]
    assert result.metrics == {"n_trials": 5, "n_cells": 2}


def test_correct_and_answered_are_behavior_summary_s():
    """The two blocks never disagree on what correct means: on every fixture, the cells' answered
    and correct trials add up to behavior_summary's."""
    for task in _fixture_slices():
        summary = behavior_summary.BehaviorSummary().run(task, behavior_summary.BehaviorSummary.Settings(),
                                                         Past.empty()).metrics
        rows = _run(task).tables["cells"].rows()
        assert sum(row["n"] for row in rows) == summary["n_trials"]
        assert sum(row["n_answered"] for row in rows) == summary["n_answered"]
        correct = sum(round(row["percent_correct"] * row["n_answered"]) for row in rows if row["n_answered"])
        assert correct == round((summary["percent_correct"] or 0) * summary["n_answered"])


def test_correct_and_answered_are_settings():
    rows = _run(_popout(), correct=("abort",), answered=("abort", "correct")).tables["cells"].rows()
    crowd_1 = next(row for row in rows if (row["condition"], row["target_place"]) == ("crowd", 1))
    assert (crowd_1["n_answered"], crowd_1["percent_correct"]) == (2, 1.0)
    alone_0 = next(row for row in rows if (row["condition"], row["target_place"]) == ("alone", 0))
    assert (alone_0["n_answered"], alone_0["percent_correct"]) == (2, 0.0)


def test_the_groups_are_a_setting_and_a_missing_column_is_named():
    result = _run(_popout(), by=("condition",))
    assert [(row["condition"], row["n"]) for row in result.tables["cells"].rows()] == [("alone", 5), ("crowd", 4)]
    assert result.metrics["n_cells"] == 2
    result = _run(_popout(), by=("condition", "nonesuch"))
    assert [row["condition"] for row in result.tables["cells"].rows()] == ["alone", "crowd"]
    assert result.notes == ("by: the trials have no column or setting 'nonesuch', so it is left out of the groups",)
    whole = _run(_popout(), by=()).tables["cells"].rows()
    assert len(whole) == 1 and whole[0]["n"] == 9 and whole[0]["percent_correct"] == 5 / 8


def test_numbers_build_up_trial_by_trial():
    """wl-xonline runs the block on a growing slice after every few lines: after line k, n_trials is
    k, through `runner.run_block`, the one place a block's failure is isolated."""
    outcomes = ["correct", "wrong_target", "abort", "no_fixation", "correct"]
    trials = [_trial(outcomes[k % 5], ("alone", "crowd")[k % 2], k % 3) for k in range(30)]
    task = _slice(sim.synthetic_session(trials))
    for k in range(1, 31):
        grown = dataclasses.replace(task, trials=task.trials.where(np.arange(30) < k))
        entry, numbers, figures = runner.run_block(OutcomeGrid, grown, {}, Past.empty())
        assert entry.status == "ran", entry.reason
        assert numbers.metrics["n_trials"] == k
        assert sum(row["n"] for row in numbers.tables["cells"]) == k
        assert [figure.name for figure in figures] == ["grid"]


def test_it_may_be_declared_online_or_both(tmp_path):
    """XE1's check, with the real registry: a block needing the trials alone may run live."""
    for when in ("online", "both", "offline"):
        text = (f'format = 1\ntask = "popout_search"\ntitle = "The pop-out search"\ndesigned_by = []\n\n'
                f'[[blocks]]\nname = "outcome_grid"\nwhen = "{when}"\n')
        path = tmp_path / when / "tasks" / "popout_search" / "analysis.toml"
        path.parent.mkdir(parents=True)
        path.write_text(text)
        loaded = declaration.load(path, library_keys=None)
        assert declaration.check(loaded.declaration, library_keys=None) == []
        assert loaded.declaration.blocks[0].when == when


def test_an_empty_slice_says_so():
    task = sim.synthetic_session([SimTrial("correct")]).for_task("sim_task", runs=[2])
    result = _run(task)
    assert result.metrics == {"n_trials": 0, "n_cells": 0}
    assert result.tables["cells"].rows() == []
    assert [polish_problems(figure.figure) for figure in result.figures] == [[]]


def _fixture_slices():
    yield _slice(_read(REFERENCE_MAC))
    yield _slice(_read(REFERENCE_WH))
    yield _slice(_read(POPOUT))
    for folder in FUZZ:
        yield _slice(_read(folder / "task" / "2027-01-14_01", "A"))
    yield _popout()
    yield _slice(sim.synthetic_session([_trial("correct", "alone", 3)]))


def test_every_figure_is_polished(preproc_root):
    many = [_trial(("correct", "abort", "wrong_target")[k % 3], f"condition {k % 7}", k % 12) for k in range(400)]
    long_names = [_trial("correct", f"a rather long condition name {k}", k % 4) for k in range(12)]
    cases = [*_fixture_slices(), _slice(sim.synthetic_session(many)), _slice(sim.synthetic_session(long_names))]
    settings = [{}, {"by": ()}, {"by": ("condition",)}, {"by": ("block_type", "condition", "target_place")},
                {"by": ("target_place", "condition")}]
    seen = 0
    for task in cases:
        for these in settings:
            result = _run(task, **these)
            (figure,) = result.figures
            assert figure.name == "grid" and figure.title and figure.alt
            assert polish_problems(figure.figure) == [], (task.session.identity.identifier, these)
            shown = [text.get_text() for text in figure.figure.findobj(Text) if text.get_visible()]
            assert [text for text in shown if "_" in text] == [], (task.session.identity.identifier, these)
            assert "_" not in figure.title
            seen += 1
    assert seen == 5 * (len(FUZZ) + 7)


def test_the_grid_puts_conditions_down_and_places_across():
    result = _run(_popout())
    ax = result.figures[0].figure.get_axes()[0]
    assert [label.get_text() for label in ax.get_yticklabels()] == ["alone", "crowd"]
    assert [label.get_text() for label in ax.get_xticklabels()] == ["0", "1", "2", "none"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Target position", "Condition")
    assert ax.get_title() == "Correct by condition and target position"
    assert _run(_popout()).figures[0].title == "Outcomes by condition and target position"
    (image,) = ax.images
    shown = np.ma.getdata(image.get_array())
    masked = np.ma.getmaskarray(image.get_array())
    assert shown.shape == (2, 4)
    assert shown[0, 0] == pytest.approx(2 / 3) and shown[1, 1] == 0.0
    assert masked.tolist() == [[False, True, False, True], [False, False, True, False]]
    texts = {text.get_text() for text in ax.texts}
    assert "0.67\nn = 3" in texts and "n = 1" in texts
    colors = {mcolors.to_hex(text.get_color()).upper() for text in ax.texts}
    assert colors <= {INK, PAPER}


def test_the_numbers_are_strict_json(preproc_root):
    _, numbers, _ = runner.run_block(OutcomeGrid, _slice(_read(REFERENCE_MAC)), {}, Past.empty())
    text = dump(numbers).decode()
    assert "NaN" not in text and json.loads(text)["tables"]["cells"][1]["target_place"] is None


def test_cells_sort_naturally():
    trials = [_trial("correct", f"name {k}", 0) for k in (10, 2, 1)]
    rows = _run(_slice(sim.synthetic_session(trials))).tables["cells"].rows()
    assert [row["condition"] for row in rows] == ["name 1", "name 2", "name 10"]
    ax = _run(_slice(sim.synthetic_session(trials)), by=("block_type", "condition")).figures[0].figure.get_axes()[0]
    assert [text.get_text() for text in ax.get_xticklabels()] == ["name 1", "name 2", "name 10"]


def test_a_key_of_fractions_stays_fractions():
    trials = [SimTrial("correct", settings={"contrast": value}) for value in (0.5, 1.0, 0.5)]
    rows = _run(_slice(sim.synthetic_session(trials)), by=("setting_contrast",)).tables["cells"].rows()
    assert [(row["setting_contrast"], row["n"]) for row in rows] == [(0.5, 2), (1.0, 1)]


def test_one_key_goes_down_a_single_column():
    ax = _run(_popout(), by=("condition",)).figures[0].figure.get_axes()[0]
    assert [label.get_text() for label in ax.get_yticklabels()] == ["alone", "crowd"]
    assert [label.get_text() for label in ax.get_xticklabels()] == [""]
    assert np.ma.getdata(ax.images[0].get_array()).shape == (2, 1)


def test_long_column_names_are_turned_upright():
    trials = [_trial("correct", f"a rather long condition name {k}", 0) for k in range(3)]
    ax = _run(_slice(sim.synthetic_session(trials)), by=("target_place", "condition")).figures[0].figure.get_axes()[0]
    assert {label.get_rotation() for label in ax.get_xticklabels()} == {90.0}
    ax = _run(_popout()).figures[0].figure.get_axes()[0]
    assert {label.get_rotation() for label in ax.get_xticklabels()} == {0.0}


def test_text_reads_on_its_cell_and_empty_cells_are_paper():
    figure = _run(_popout()).figures[0].figure
    ax, bar = figure.get_axes()
    assert bar.get_ylabel() == "Fraction correct"
    color = {text.get_text(): mcolors.to_hex(text.get_color()).upper() for text in ax.texts}
    assert color["1.00\nn = 1"] == PAPER and color["0.00\nn = 2"] == INK and color["n = 1"] == INK
    assert mcolors.to_hex(ax.images[0].get_cmap().get_bad()).upper() == PAPER
