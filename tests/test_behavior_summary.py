"""The `behavior_summary` block: how a task's trials ended, overall, by group and over the session.

The reference and fuzzed sessions are read through `preproc.read_rig_session`; the rest are synthetic.
Each figure the block draws is held to `figures.polish_problems`.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import pytest
from matplotlib.text import Text
from pydantic import ValidationError

from wl_xeval import blocks, preproc, runner, sim
from wl_xeval.behavior_summary import (ANSWERED, CATCH, CORRECT, FAMILIES, LABEL_BUDGET, BehaviorSummary,
                                       group_labels)
from wl_xeval.figures import MAGENTA, polish_problems
from wl_xeval.past import Past
from wl_xeval.report import dump
from wl_xeval.sim import SimTrial
from wl_xeval.table import Table

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())

#: wl-xcon's `Outcome` families (`wl_xcon/task.py`, `_FAMILY`, at `origin/main` `7b70ab8e` and
#: `paradigms` `f52868d9`), written out so a change there is a change here someone reads.
XCON_FAMILIES = {
    "correct": "target", "early_response": "target", "late_response": "target",
    "wrong_target": "distractor", "early_error": "distractor", "late_error": "distractor",
    "correct_reject": "withhold", "false_alarm": "withhold",
    "no_fixation": "no engagement", "no_response": "no engagement", "abort": "no engagement",
    "fixation_break": "breaks", "target_break": "breaks", "catch_break": "breaks", "motion_break": "breaks",
    "blink_break": "breaks",
    "tracker_lost": "rig", "fault": "rig",
}


def _read(folder: Path, subject: str = "REFERENCE"):
    return preproc.read_rig_session(folder, subject, identifier=folder.parent.parent.name)


def _slice(view):
    (task,) = view.tasks()
    return view.for_task(task)


def _run(task, **settings):
    return BehaviorSummary().run(task, BehaviorSummary.Settings(**settings), Past.empty())


def _synthetic(outcomes, **trial):
    return _slice(sim.synthetic_session([SimTrial(outcome, **trial) for outcome in outcomes]))


def _fuzz_folder(folder: Path) -> Path:
    return folder / "task" / "2027-01-14_01"


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["behavior_summary"] is BehaviorSummary
    assert blocks.block_problems(BehaviorSummary) == []
    assert (BehaviorSummary.name, BehaviorSummary.version, BehaviorSummary.needs) == (
        "behavior_summary", 2, frozenset({"trials"}))
    defaults = BehaviorSummary.Settings()
    assert defaults.correct == ("correct", "correct_reject") == CORRECT
    assert defaults.answered == ANSWERED
    assert (defaults.last_n, defaults.by, defaults.bin_trials) == (50, ("block_type",), 50)
    metrics = BehaviorSummary.metrics
    assert set(metrics) == {
        "percent_correct", "percent_correct_last_n", "n_answered", "n_last", "n_trials",
        "share_no_fixation", "share_fixation_break", "share_wrong_target", "share_abort", "share_no_response",
        "percent_correct_reject", "n_catch"}
    assert (metrics["percent_correct"].unit, metrics["percent_correct"].count) == ("fraction", "n_answered")
    assert (metrics["percent_correct_last_n"].unit, metrics["percent_correct_last_n"].count) == ("fraction", "n_last")
    assert (metrics["percent_correct_reject"].unit, metrics["percent_correct_reject"].count) == ("fraction", "n_catch")
    for key in ("share_no_fixation", "share_fixation_break", "share_wrong_target", "share_abort", "share_no_response"):
        assert (metrics[key].unit, metrics[key].count) == ("fraction", "n_trials")
    for key in ("n_answered", "n_last", "n_trials", "n_catch"):
        assert (metrics[key].unit, metrics[key].count) == ("trials", None)
    assert not metrics["n_last"].flaggable and not metrics["n_catch"].flaggable


#: The rig's bar's classes (wl-xcon `paradigms` at `62edee3b`, `wl_xcon/task.py`): `RIGHT`, and
#: `STAIRCASE_FAILURES` = `(ANSWERS - RIGHT) | {NO_RESPONSE, TARGET_BREAK, ABORT}`, where `ANSWERS` is
#: the target, distractor and withhold families' outcomes. Written out, so a change there is a change
#: here someone reads; `task.staircase_verdict` gives every other outcome neither.
RIG_RIGHT = {"correct", "correct_reject"}
RIG_FAILURES = {"early_response", "late_response", "wrong_target", "early_error", "late_error", "false_alarm",
                "no_response", "target_break", "abort"}


def test_answered_is_the_target_distractor_and_withhold_families_with_abort_no_response_and_two_breaks():
    """Read from wl-xcon's families: every outcome whose answer is scored, as the rig's bar scores
    it, and `catch_break`, the PI's failure of 2026-12-07."""
    assert FAMILIES == XCON_FAMILIES
    families = {"target", "distractor", "withhold"}
    expected = {outcome for outcome, family in XCON_FAMILIES.items() if family in families}
    assert set(ANSWERED) == expected | {"abort", "no_response", "target_break", "catch_break"}
    assert len(ANSWERED) == len(set(ANSWERED)) == 12
    assert CATCH == ("correct_reject", "false_alarm", "catch_break")


def test_answers_are_scored_as_the_rigs_bar_scores_them_but_a_catch_break():
    """The PI, 2026-12-07: scoring matches the rig's bar. Right is the rig's right, wrong its
    failures; the one difference is a break on a catch trial, a failure here, which the rig ignores
    until wl-xcon is changed to agree."""
    assert set(CORRECT) == RIG_RIGHT
    assert set(ANSWERED) - set(CORRECT) == RIG_FAILURES | {"catch_break"}
    assert set(ANSWERED) == RIG_RIGHT | RIG_FAILURES | {"catch_break"}


def test_no_response_counts_as_wrong():
    """The PI, 2026-12-07: the go comes and no saccade is made before the window closes -- wrong, as
    the rig counts it. It is an answer, not a right one, and its share is still reported."""
    assert "no_response" in ANSWERED and "no_response" not in CORRECT
    numbers = _run(_synthetic(["correct", "no_response", "no_response", "no_fixation"])).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (3, pytest.approx(1 / 3))
    assert numbers["share_no_response"] == 0.5
    # Among the last answers too.
    numbers = _run(_synthetic(["correct"] * 3 + ["no_response"]), last_n=2).metrics
    assert (numbers["n_last"], numbers["percent_correct_last_n"]) == (2, 0.5)


def test_a_break_on_a_catch_trial_counts_as_a_failure():
    """The PI, 2026-12-07: on a catch trial (no odd disc, where the right answer is to keep fixating)
    a break is a failure, in percent correct and among the catches."""
    assert "catch_break" in ANSWERED and "catch_break" not in CORRECT
    numbers = _run(_synthetic(["correct_reject", "catch_break", "correct", "fixation_break"])).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (3, pytest.approx(2 / 3))
    assert (numbers["n_catch"], numbers["percent_correct_reject"]) == (2, 0.5)


def test_the_reviews_fuzzed_session_agrees_with_the_rigs_bar(preproc_root):
    """The final review's case (I1): the fuzzed session `c3fuzzblfo8er8` ended 51 correct and 8 with
    no response, so the rig's bar over its answers reads 51/59, where version 1 read 1.0."""
    (folder,) = [folder for folder in FUZZ if folder.name == "c3fuzzblfo8er8"]
    lines = (_fuzz_folder(folder) / "xcon" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    outcomes = [json.loads(line)["outcome"] for line in lines]
    rig = [outcome for outcome in outcomes if outcome in RIG_RIGHT | RIG_FAILURES]
    right = sum(outcome in RIG_RIGHT for outcome in rig)
    assert (right, len(rig)) == (51, 59)
    numbers = _run(_slice(_read(_fuzz_folder(folder), "A"))).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (59, pytest.approx(51 / 59))
    assert numbers["percent_correct"] == pytest.approx(right / len(rig))


def test_an_abort_counts_as_wrong_and_a_fixation_break_is_no_answer():
    """The PI's rule of 2026-12-06, "Count it as wrong": a look after the go that lands on no disc is
    an answer and not a right one; leaving fixation before the go answers nothing."""
    assert "abort" in ANSWERED and "fixation_break" not in ANSWERED
    numbers = _run(_synthetic(["correct", "abort", "abort", "fixation_break"])).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (3, pytest.approx(1 / 3))
    assert (numbers["share_abort"], numbers["share_fixation_break"]) == (0.5, 0.25)

def test_the_reference_session_s_numbers(preproc_root):
    result = _run(_slice(_read(REFERENCE_MAC)))
    numbers = result.metrics
    assert numbers["n_trials"] == 5
    assert numbers["n_answered"] == 4
    assert numbers["percent_correct"] == 0.25
    assert numbers["share_no_fixation"] == 0.2
    assert numbers["share_abort"] == 0.6
    assert numbers["share_fixation_break"] == numbers["share_wrong_target"] == numbers["share_no_response"] == 0.0
    assert numbers["percent_correct_reject"] is None and numbers["n_catch"] == 0
    assert numbers["n_last"] == 4 and numbers["percent_correct_last_n"] == 0.25
    assert result.tables["by_outcome"].rows() == [
        {"outcome": "correct", "family": "target", "n": 1, "share": 0.2},
        {"outcome": "no_fixation", "family": "no engagement", "n": 1, "share": 0.2},
        {"outcome": "abort", "family": "no engagement", "n": 3, "share": 0.6}]


def test_all_correct(preproc_root):
    numbers = _run(_slice(_read(REFERENCE_WH))).metrics
    assert numbers["percent_correct"] == 1.0
    assert numbers["n_answered"] == 5
    assert numbers["share_abort"] == 0.0


def test_last_n_takes_the_last_answered():
    outcomes = ["wrong_target"] * 10 + ["correct"] * 50
    numbers = _run(_synthetic(outcomes)).metrics
    assert numbers["percent_correct_last_n"] == 1.0 and numbers["n_last"] == 50
    assert numbers["percent_correct"] == pytest.approx(50 / 60)
    # Trials not answered are not counted among the last: the last 50 answered skip them.
    interleaved = ["wrong_target"] * 10 + ["correct"] * 25 + ["no_fixation"] * 7 + ["correct"] * 25
    numbers = _run(_synthetic(interleaved)).metrics
    assert numbers["n_last"] == 50 and numbers["percent_correct_last_n"] == 1.0
    numbers = _run(_synthetic(["wrong_target"] * 10 + ["correct"] * 20)).metrics
    assert numbers["n_last"] == 30 and numbers["percent_correct_last_n"] == pytest.approx(20 / 30)
    numbers = _run(_synthetic(["wrong_target"] * 2 + ["correct"] * 3), last_n=3).metrics
    assert numbers["n_last"] == 3 and numbers["percent_correct_last_n"] == 1.0
    # The last are judged by the setting `correct`, as the whole session is.
    numbers = _run(_synthetic(["correct"] * 2 + ["wrong_target"] * 3), last_n=3, correct=("wrong_target",)).metrics
    assert numbers["percent_correct_last_n"] == 1.0 and numbers["percent_correct"] == 0.6


def test_the_last_are_the_last_by_trial_number_whatever_the_row_order():
    task = _synthetic(["correct"] * 3 + ["wrong_target"] * 3)
    order = list(range(5, -1, -1))
    flipped = Table({name: task.trials[name][order] for name in task.trials.columns})
    numbers = _run(dataclasses.replace(task, trials=flipped), last_n=3).metrics
    assert numbers["percent_correct_last_n"] == 0.0


def test_counts_add_up_on_every_fuzzed_session(preproc_root):
    assert len(FUZZ) == 3
    for folder in FUZZ:
        session = _fuzz_folder(folder)
        lines = (session / "xcon" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        result = _run(_slice(_read(session, "A")))
        rows = result.tables["by_outcome"].rows()
        assert sum(row["n"] for row in rows) == result.metrics["n_trials"] == len(lines), folder.name
        assert sum(row["share"] for row in rows) == pytest.approx(1.0)
        outcomes = [json.loads(line)["outcome"] for line in lines]
        assert {row["outcome"]: row["n"] for row in rows} == {o: outcomes.count(o) for o in set(outcomes)}
        assert sum(row["n"] for row in result.tables["by_group"].rows()) == len(lines)
        assert sum(row["n"] for row in result.tables["over_session"].rows()) == len(lines)


def test_groups_by_block_type():
    trials = ([SimTrial("correct", block_type="Easy")] * 3 + [SimTrial("wrong_target", block_type="Easy")]
              + [SimTrial("no_fixation", block_type="Hard")] + [SimTrial("wrong_target", block_type="Hard")] * 2
              + [SimTrial("correct", block_type="Hard")])
    result = _run(_slice(sim.synthetic_session(trials)))
    assert result.tables["by_group"].rows() == [
        {"block_type": "Easy", "group_label": "Easy", "n": 4, "n_answered": 4, "percent_correct": 0.75},
        {"block_type": "Hard", "group_label": "Hard", "n": 4, "n_answered": 3, "percent_correct": pytest.approx(1 / 3)}]
    by_two = _run(_slice(sim.synthetic_session(trials)), by=("block_type", "outcome")).tables["by_group"].rows()
    assert by_two[0] == {"block_type": "Easy", "outcome": "correct", "group_label": "Easy, correct", "n": 3,
                         "n_answered": 3, "percent_correct": 1.0}
    assert {"block_type": "Hard", "outcome": "no_fixation", "group_label": "Hard, no_fixation", "n": 1,
            "n_answered": 0, "percent_correct": None} in by_two
    whole = _run(_slice(sim.synthetic_session(trials)), by=()).tables["by_group"].rows()
    assert whole == [{"group_label": "all trials", "n": 8, "n_answered": 7, "percent_correct": pytest.approx(4 / 7)}]


def test_a_by_column_the_trials_lack_is_named_and_left_out():
    result = _run(_synthetic(["correct", "wrong_target"]), by=("block_type", "nonesuch"))
    assert result.tables["by_group"].rows() == [
        {"block_type": "Main", "group_label": "Main", "n": 2, "n_answered": 2, "percent_correct": 0.5}]
    assert result.notes == ("by: the trials have no column or setting 'nonesuch', so it is left out of the groups",)
    result = _run(_synthetic(["correct"]), by=("nonesuch", "other"))
    assert result.tables["by_group"].rows() == [{"group_label": "all trials", "n": 1, "n_answered": 1,
                                                  "percent_correct": 1.0}]
    assert len(result.notes) == 2


def test_correct_and_answered_are_settings():
    task = _synthetic(["correct", "wrong_target", "abort", "no_fixation"])
    assert _run(task).metrics["percent_correct"] == pytest.approx(1 / 3)
    numbers = _run(task, answered=("correct", "wrong_target")).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (2, 0.5)
    numbers = _run(task, correct=("correct", "abort")).metrics
    assert numbers["percent_correct"] == pytest.approx(2 / 3)
    # A correct outcome that is not answered is not counted correct.
    numbers = _run(task, correct=("correct", "no_fixation")).metrics
    assert (numbers["n_answered"], numbers["percent_correct"]) == (3, pytest.approx(1 / 3))


def test_a_catch_is_an_array_without_a_target():
    """A trial whose array names no target is a catch, however it ended: answered, it counts in
    `n_catch` (XE-004). A catch is known by its outcome too, where the trials carry no array."""
    catch = {"set_size": 6, "target_place": None}
    shown = {"set_size": 6, "target_place": 2}
    trials = [SimTrial("correct_reject", **catch), SimTrial("abort", **catch), SimTrial("wrong_target", **catch),
              SimTrial("no_fixation", **catch), SimTrial("correct", **shown), SimTrial("abort", **shown),
              SimTrial("false_alarm")]
    numbers = _run(_slice(sim.synthetic_session(trials))).metrics
    assert numbers["n_catch"] == 4 and numbers["percent_correct_reject"] == 0.25
    # Unresolved places (all four columns null) are not a catch.
    numbers = _run(_synthetic(["abort", "correct_reject"])).metrics
    assert numbers["n_catch"] == 1 and numbers["percent_correct_reject"] == 1.0
    # A view without the array columns knows a catch by its outcome alone.
    task = _synthetic(["correct_reject", "abort"])
    bare = Table({name: task.trials[name] for name in task.trials.columns
                  if name not in ("set_size", "target_place")})
    numbers = _run(dataclasses.replace(task, trials=bare)).metrics
    assert numbers["n_catch"] == 1


def test_catch_trials_give_the_correct_rejections():
    numbers = _run(_synthetic(["correct_reject"] * 3 + ["false_alarm", "catch_break", "correct", "no_fixation"])).metrics
    assert numbers["n_catch"] == 5 and numbers["percent_correct_reject"] == 0.6
    assert numbers["n_answered"] == 6 and numbers["percent_correct"] == pytest.approx(4 / 6)


def test_each_share_is_over_every_trial():
    outcomes = ["no_fixation", "fixation_break", "fixation_break", "wrong_target", "abort", "no_response",
                "correct", "tracker_lost"]
    numbers = _run(_synthetic(outcomes)).metrics
    assert (numbers["share_no_fixation"], numbers["share_fixation_break"], numbers["share_wrong_target"],
            numbers["share_abort"], numbers["share_no_response"]) == (0.125, 0.25, 0.125, 0.125, 0.125)
    rows = _run(_synthetic(outcomes)).tables["by_outcome"].rows()
    assert [row["outcome"] for row in rows] == ["correct", "wrong_target", "no_fixation", "no_response", "abort",
                                                "fixation_break", "tracker_lost"]
    assert rows[-1]["family"] == "rig"
    # An outcome wl-xcon does not name (an older record's `error`) is kept, in family "other", last.
    rows = _run(_synthetic(["error", "correct"])).tables["by_outcome"].rows()
    assert rows == [{"outcome": "correct", "family": "target", "n": 1, "share": 0.5},
                    {"outcome": "error", "family": "other", "n": 1, "share": 0.5}]


def test_over_the_session_in_bins_of_trials():
    outcomes = ["correct"] * 4 + ["wrong_target"] * 4 + ["no_fixation"] * 2
    result = _run(_synthetic(outcomes), bin_trials=4)
    assert result.tables["over_session"].rows() == [
        {"bin": 1, "start_trial": 1, "n": 4, "n_answered": 4, "percent_correct": 1.0},
        {"bin": 2, "start_trial": 5, "n": 4, "n_answered": 4, "percent_correct": 0.0},
        {"bin": 3, "start_trial": 9, "n": 2, "n_answered": 0, "percent_correct": None}]


def test_an_empty_slice_gives_missing_numbers_and_says_so_in_its_figures():
    view = sim.synthetic_session([SimTrial("correct")])
    task = view.for_task("sim_task", runs=[2])
    result = _run(task)
    assert result.metrics["n_trials"] == 0 and result.metrics["n_answered"] == 0
    assert all(result.metrics[key] is None for key in ("percent_correct", "percent_correct_last_n",
                                                       "share_abort", "percent_correct_reject"))
    assert [polish_problems(figure.figure) for figure in result.figures] == [[], []]


def test_settings_are_bounded():
    for bad in ({"last_n": 0}, {"bin_trials": 0}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            BehaviorSummary.Settings(**bad)


def test_it_runs_through_the_runner_and_writes_strict_json(preproc_root):
    entry, numbers, figures = runner.run_block(BehaviorSummary, _slice(_read(REFERENCE_MAC)), {}, Past.empty())
    assert entry.status == "ran", entry.reason
    assert [figure.name for figure in figures] == ["outcomes", "over_session"]
    text = dump(numbers).decode()
    assert "NaN" not in text and "Infinity" not in text
    assert numbers.units["percent_correct"] == "fraction"
    assert numbers.metrics["percent_correct_reject"] is None


def _fixture_slices():
    yield "reference-mac", _slice(_read(REFERENCE_MAC))
    yield "reference-wh-dws0", _slice(_read(REFERENCE_WH))
    yield "popout-standard", _slice(_read(POPOUT))
    for folder in FUZZ:
        yield folder.name, _slice(_read(_fuzz_folder(folder), "A"))
    yield "one trial", _synthetic(["correct"])
    yield "one unanswered trial", _synthetic(["no_fixation"])
    many = [SimTrial(outcome, block_type=f"Block number {index % 9}")
            for index, outcome in enumerate(list(XCON_FAMILIES) * 4)]
    yield "every outcome, nine groups", _slice(sim.synthetic_session(many))
    yield "every outcome, one group", _synthetic(list(XCON_FAMILIES))


def shown_text(fig) -> list[str]:
    """Every text a figure draws, once `polish_problems` has drawn it."""
    return [text.get_text() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]


def test_every_figure_is_polished(preproc_root):
    seen = 0
    for name, task in _fixture_slices():
        result = _run(task)
        assert [figure.name for figure in result.figures] == ["outcomes", "over_session"], name
        for figure in result.figures:
            assert figure.title and figure.alt, (name, figure.name)
            assert polish_problems(figure.figure) == [], (name, figure.name)
            # No column, setting or outcome name is shown as written (the coordinator, 2026-12-06).
            assert [text for text in shown_text(figure.figure) if "_" in text] == [], (name, figure.name)
            assert "_" not in figure.title, (name, figure.name)
            seen += 1
    assert seen == 2 * (3 + len(FUZZ) + 4)


def test_the_outcome_bars_stack_to_each_group_s_share():
    result = _run(_synthetic(["correct", "correct", "abort", "no_fixation"]))
    (ax,) = result.figures[0].figure.get_axes()
    widths = {}
    for patch in ax.patches:
        widths.setdefault(round(patch.get_y(), 6), []).append(patch.get_width())
    assert [math.fsum(values) for values in widths.values()] == [pytest.approx(1.0)]


def test_a_scalar_key_is_shown_as_it_is():
    assert group_labels([("Alone",)]) == ["Alone"]
    assert group_labels([("Hard", 3.0, None), ("Hard", 4.0, 0.5)]) == ["Hard, 3, none", "Hard, 4, 0.5"]
    assert group_labels([()]) == ["all trials"]
    assert group_labels([]) == []


def _p(name):
    return {"class": "P", "fields": {"name": name}}


def disc(color, *, size=None, fraction=None):
    """A pop-out target as wl-xcon's record writes it (`declarations.canonical`, held as a trial
    column holds a setting's object: its JSON text with sorted keys): a Disc with a color-set
    light, its size and fractions settings, as `popout_search`'s `ODD` declares them."""
    light = {"class": "ColorSetLight", "fields": {"color": color, "colorset": "isohue",
                                                  "fraction": _p("target_fraction") if fraction is None else fraction,
                                                  "luminance": _p("color_luminance"), "saturation": 1.0}}
    return json.dumps({"class": "Disc", "fields": {"color": light, "contrast": None,
                                                   "size": _p("disc_size") if size is None else size}},
                      sort_keys=True, default=str)


def test_a_disc_is_labeled_by_its_declared_color_name():
    """XE-008: the pop-out's `odd_color` groups as "blue" and "red", never as a Disc's JSON."""
    assert group_labels([("Alone", 1, disc("blue")), ("Alone", 1, disc("red")), ("Crowd", 6, disc("blue"))]) == [
        "Alone, 1, blue", "Alone, 1, red", "Crowd, 6, blue"]
    assert group_labels([(disc("green"),)]) == ["green"]


def test_a_structure_adds_only_the_fields_that_tell_its_groups_apart():
    assert group_labels([(disc("blue"),), (disc("blue", size=2.0),)]) == [
        "blue / size disc_size", "blue / size 2"]
    # A color-set light's name does not say its fraction, so a fraction that differs is shown too.
    assert group_labels([(disc("blue"),), (disc("red", fraction=0.25),)]) == [
        "blue / fraction target_fraction", "red / fraction 0.25"]
    assert group_labels([(json.dumps({"k": 1, "j": 3}),), (json.dumps({"k": 2, "j": 3}),)]) == ["k 1", "k 2"]
    looks = [json.dumps({"class": kind, "fields": {"inner": 1.0}}) for kind in ("Annulus", "Square")]
    assert group_labels([(look,) for look in looks]) == ["Ring", "Square"]
    # Nothing tells a lone one apart: its kind, else its every field.
    assert group_labels([(json.dumps({"class": "Square", "fields": {"size": 1.0}}),)]) == ["Square"]
    assert group_labels([(json.dumps({"k": 1, "j": 3}),)]) == ["j 3 / k 1"]


def test_a_color_with_no_name_is_its_srgb_swatch():
    """As wl-xcon's `photometry.srgb_hex` draws it (computed there, 2026-12-07): a gray at 15 and
    40 cd/m², an sRGB red primary at full, and a light of x 0.2, y 0.3 at 10 cd/m²."""
    def lit(color):
        return json.dumps({"class": "Disc", "fields": {"color": color, "size": 1.0}})

    grays = [lit({"class": "Gray", "fields": {"cd_m2": cd}}) for cd in (15.0, 40)]
    assert group_labels([(gray,) for gray in grays]) == ["#787878", "#bcbcbc"]
    lights = [lit({"class": "xyY", "fields": {"x": x, "y": y, "Y": big_y}})
              for x, y, big_y in ((0.64, 0.33, 0.2126 * 80.0), (0.2, 0.3, 10.0))]
    assert group_labels([(light,) for light in lights]) == ["#ff0000", "#00707b"]
    # No light by itself (a cone contrast) or one still a setting: by the fields that differ.
    cone = [lit({"class": "DKL", "fields": {"lum": 0.0, "l_m": l_m, "s_lm": 0.0}}) for l_m in (0.1, -0.1)]
    assert group_labels([(item,) for item in cone]) == ["l_m 0.1", "l_m -0.1"]
    named = [lit({"class": "Gray", "fields": {"cd_m2": _p(name)}}) for name in ("dim", "bright")]
    assert group_labels([(item,) for item in named]) == ["cd_m2 dim", "cd_m2 bright"]


def test_a_label_is_never_longer_than_the_budget_and_never_repeats():
    long = [("x" * 50,), ("x" * 50 + "y",), ("Short",)]
    assert group_labels(long) == ["x" * 27 + "… [1]", "x" * 27 + "… [2]", "Short"]
    assert group_labels([("a",), ("a",), ("b",)]) == ["a [1]", "a [2]", "b"]
    # A number that would meet another label: those it would meet are numbered by their place instead.
    assert group_labels([("a",), ("a",), ("a [1]",)]) == ["a [1]", "a [2]", "a [1] [3]"]
    # Parts each too short to cut are cut as a whole.
    assert group_labels([("abcdef",) * 8]) == ["abcdef, abcdef, abcdef, abcdef,…"]
    # The longest part is cut first, so a long stage name leaves the color in its label.
    stage = "A very long stage name that will not fit anywhere"
    assert group_labels([(stage, disc("blue")), (stage, disc("red")), (stage + " else", disc("blue"))]) == [
        "A very long stage nam…, blue [1]", "A very long stage name tha…, red", "A very long stage nam…, blue [2]"]
    many = [(disc(color, size=size), "stage " * 9, n) for color in ("blue", "red") for size in (1.0, 2.0)
            for n in (4, 4.0, "4")]
    labels = group_labels(many)
    assert max(map(len, labels)) <= LABEL_BUDGET == 32
    assert len(set(labels)) == len(labels)


def test_a_grouped_table_keeps_the_whole_value_beside_the_label():
    view = sim.synthetic_session([SimTrial("correct", settings={"odd_color": json.loads(disc(color))})
                                  for color in ("red", "blue", "red")])
    result = _run(_slice(view), by=("odd_color",))
    rows = result.tables["by_group"].rows()
    assert [(row["group_label"], json.loads(row["setting_odd_color"])) for row in rows] == [
        ("blue", json.loads(disc("blue"))), ("red", json.loads(disc("red")))]
    (ax,) = result.figures[0].figure.get_axes()
    assert [text.get_text() for text in ax.get_yticklabels()] == ["blue (n = 1)", "red (n = 2)"]


def test_the_popout_record_groups_by_its_target_s_color(preproc_root):
    """The pop-out reference record, read as a session is: its `odd_color` is a Disc each trial."""
    result = _run(_slice(_read(POPOUT)), by=("block_type", "odd_color"))
    labels = [row["group_label"] for row in result.tables["by_group"].rows()]
    assert labels == ["Alone, blue", "Alone, red"]
    assert all('"class": "Disc"' in row["setting_odd_color"] for row in result.tables["by_group"].rows())


def _bars(task, **settings):
    (ax,) = _run(task, **settings).figures[0].figure.get_axes()
    return ax


def test_the_outcome_bars_are_one_a_group_top_down_with_their_counts():
    trials = [SimTrial("correct", block_type="Easy")] * 2 + [SimTrial("abort", block_type="Hard")]
    ax = _bars(_slice(sim.synthetic_session(trials)))
    assert [label.get_text() for label in ax.get_yticklabels()] == ["Easy (n = 2)", "Hard (n = 1)"]
    assert ax.get_title() == "Outcomes by block type" and ax.get_xlabel() == "Share of trials"
    bottom, top = ax.get_ylim()
    assert bottom > top, "the first group is drawn at the top"
    assert [label.get_text() for label in _bars(_synthetic(["correct"]), by=()).get_yticklabels()] == [
        "all trials (n = 1)"]


def test_each_segment_starts_where_the_last_ended():
    ax = _bars(_synthetic(["correct", "correct", "abort", "no_fixation"]))
    segments = sorted((patch.get_x(), patch.get_width()) for patch in ax.patches)
    assert segments == [(0.0, 0.5), (0.5, 0.25), (0.75, 0.25)]


def test_correct_is_magenta_and_no_two_outcomes_look_alike():
    ax = _bars(_synthetic(list(XCON_FAMILIES)))
    legend = ax.get_legend()
    handles = dict(zip([text.get_text() for text in legend.get_texts()], legend.legend_handles, strict=True))
    assert list(handles) == [outcome[0].upper() + outcome[1:].replace("_", " ") for outcome in XCON_FAMILIES]
    assert "No fixation" in handles and "Correct reject" in handles
    assert mcolors.to_hex(handles["Correct"].get_facecolor()).upper() == MAGENTA
    looks = {(mcolors.to_hex(handle.get_facecolor()), handle.get_hatch()) for handle in handles.values()}
    assert len(looks) == len(handles)


def test_the_legend_sits_beside_the_bars_and_the_figure_grows_with_its_groups():
    small = _run(_synthetic(["correct", "abort"])).figures[0].figure
    many = [SimTrial("correct", block_type=f"b{index}") for index in range(12)]
    large = _run(_slice(sim.synthetic_session(many))).figures[0].figure
    assert large.get_figheight() > small.get_figheight()
    (ax,) = small.get_axes()
    renderer = small.canvas.get_renderer()
    small.draw(renderer)
    assert ax.get_legend().get_window_extent(renderer).x0 >= ax.get_window_extent(renderer).x1


def test_the_session_axis_spans_its_first_to_its_last_trial():
    result = _run(_synthetic(["correct"] * 8), bin_trials=3)
    (ax,) = result.figures[1].figure.get_axes()
    assert [line.get_xdata().tolist() for line in ax.lines] == [[1, 4, 7]]
    assert ax.get_xlim() == (0.0, 9.0)


def test_the_block_imports_first_without_wl_xpreproc_or_matplotlib():
    """A reader may import the block's module before `blocks` (wl-xonline imports blocks by name):
    the package reads `blocks` first, so the circle between them closes, and nothing loads
    wl-preproc or matplotlib until a figure is drawn."""
    code = ("import sys\nsys.modules['wl_xpreproc'] = sys.modules['wl_preproc'] = None\n"
            "import wl_xeval.behavior_summary as b\nimport wl_xeval.blocks as r\n"
            "assert r.BLOCKS['behavior_summary'] is b.BehaviorSummary\n"
            "print(sorted(name for name, module in sys.modules.items()\n"
            "             if module is not None and name.split('.')[0] in ('wl_xpreproc', 'wl_preproc', 'matplotlib')))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_a_key_named_twice_groups_once():
    from wl_xeval.behavior_summary import present_columns

    view = sim.synthetic_session([SimTrial("correct", settings={"odd_color": c}) for c in ("red", "green")])
    task = view.for_task("sim_task")
    trials, kept, notes = present_columns(task.trials, ("odd_color", "setting_odd_color", "condition"),
                                          view.conditions)
    assert (kept, notes) == (("setting_odd_color", "condition"), ())
    assert trials.columns == task.trials.columns


def test_counts_are_written_whole():
    """The final review's Minor 8: a count is written as a whole number in numbers.json, a fraction
    as a float, so a reader need not round what was never a fraction."""
    _, numbers, _ = runner.run_block(BehaviorSummary, _synthetic(["correct", "wrong_target", "no_fixation"]), {},
                                     Past.empty())
    text = dump(numbers).decode()
    assert '"n_trials":3,' in text and '"n_answered":2,' in text and '"n_catch":0' in text
    assert '"percent_correct":0.5,' in text
    assert all(isinstance(numbers.metrics[key], int) for key in ("n_trials", "n_answered", "n_last", "n_catch"))
