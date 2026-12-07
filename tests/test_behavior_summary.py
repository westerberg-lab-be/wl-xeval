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
from wl_xeval.behavior_summary import ANSWERED, CATCH, CORRECT, FAMILIES, BehaviorSummary, group_label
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
        "behavior_summary", 1, frozenset({"trials"}))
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


def test_answered_is_the_target_distractor_and_withhold_families_with_abort_and_two_breaks():
    """The brief's default, read from wl-xcon's families: every outcome in which the animal answered
    after the go."""
    assert FAMILIES == XCON_FAMILIES
    families = {"target", "distractor", "withhold"}
    expected = {outcome for outcome, family in XCON_FAMILIES.items() if family in families}
    assert set(ANSWERED) == expected | {"abort", "target_break", "catch_break"}
    assert len(ANSWERED) == len(set(ANSWERED)) == 11
    assert CATCH == ("correct_reject", "false_alarm", "catch_break")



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
        {"block_type": "Easy", "n": 4, "n_answered": 4, "percent_correct": 0.75},
        {"block_type": "Hard", "n": 4, "n_answered": 3, "percent_correct": pytest.approx(1 / 3)}]
    by_two = _run(_slice(sim.synthetic_session(trials)), by=("block_type", "outcome")).tables["by_group"].rows()
    assert by_two[0] == {"block_type": "Easy", "outcome": "correct", "n": 3, "n_answered": 3, "percent_correct": 1.0}
    assert {"block_type": "Hard", "outcome": "no_fixation", "n": 1, "n_answered": 0,
            "percent_correct": None} in by_two
    whole = _run(_slice(sim.synthetic_session(trials)), by=()).tables["by_group"].rows()
    assert whole == [{"n": 8, "n_answered": 7, "percent_correct": pytest.approx(4 / 7)}]


def test_a_by_column_the_trials_lack_is_named_and_left_out():
    result = _run(_synthetic(["correct", "wrong_target"]), by=("block_type", "nonesuch"))
    assert result.tables["by_group"].rows() == [
        {"block_type": "Main", "n": 2, "n_answered": 2, "percent_correct": 0.5}]
    assert result.notes == ("by: the trials have no column or setting 'nonesuch', so it is left out of the groups",)
    result = _run(_synthetic(["correct"]), by=("nonesuch", "other"))
    assert result.tables["by_group"].rows() == [{"n": 1, "n_answered": 1, "percent_correct": 1.0}]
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


def test_a_group_is_labeled_by_its_key():
    assert group_label(("Alone",)) == "Alone"
    assert group_label(("Hard", 3.0, None)) == "Hard, 3, none"
    assert group_label((0.5,)) == "0.5"
    assert group_label(()) == "all trials"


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
