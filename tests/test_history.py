"""The block `history`: the animal's sessions on the task since its first, with its training steps
marked (the plan's Task 12).

The main tests read a reports tree that `runner.run` itself wrote, session by session over 30 days,
with the real blocks `behavior_summary`, `staircase` and `history` (the path, not the piece): a stage
change on day 10, a config change on day 15 and a declaration change on day 20. The figure tests
build each history directly, to reach shapes a short tree does not (12 markers in 5 days, years).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import random
import re
import tomllib
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import numpy as np
import pytest
from matplotlib.text import Text
from pydantic import ValidationError

from wl_xeval import blocks, declaration, runner, sim
from wl_xeval.figures import HAIRLINE, MAGENTA, NAVY, polish_problems, render_png
from wl_xeval.history import KINDS, History, _Group, _groups
from wl_xeval.past import Past, PastSession, ThisSession
from wl_xeval.report import BlockNumbers, DeclarationRef, ReportManifest, TaskReport, WlXeval, dump
from wl_xeval.sim import SimTrial
from wl_xeval.table import Table

START = dt.datetime(2027, 1, 1, 12, tzinfo=dt.timezone.utc)
NOW = dt.datetime(2027, 3, 1, 12, tzinfo=dt.timezone.utc)
SERIES = ("behavior_summary.percent_correct", "staircase.stage_reached")
DAYS = range(30)


def _declaration(last_n: int = 50, series=SERIES, more: str = "") -> str:
    """History first, so it is declared before the blocks it reads: it runs after them anyway."""
    keys = ", ".join(f'"{key}"' for key in series)
    return (f'format = 1\ntask = "sim_task"\ntitle = "A test"\ndesigned_by = ["a builder"]\n'
            f'\n[[blocks]]\nname = "history"\n[blocks.settings]\nseries = [{keys}]\n{more}'
            f'\n[[blocks]]\nname = "behavior_summary"\n[blocks.settings]\nlast_n = {last_n}\n'
            f'\n[[blocks]]\nname = "staircase"\n[blocks.settings]\nstages = ["Alone", "Crowd"]\n')


def _declare(xtasks: Path, text: str) -> None:
    path = xtasks / "tasks" / "sim_task" / "analysis.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _session(day: int, *, demo: bool = False, config: str | None = None, stage: str | None = None,
             identifier: str | None = None):
    """Day `day`'s session: `day % 5 + 1` of 6 trials correct; Alone before day 10 and Crowd from
    it; config `standard` before day 15 and `harder` from it."""
    stage = stage or ("Alone" if day < 10 else "Crowd")
    trials = [SimTrial("correct" if k <= day % 5 else "wrong_target", block_type=stage) for k in range(6)]
    view = sim.synthetic_session(trials, session_datetime=START + dt.timedelta(days=day), demo=demo)
    rows = view.runs.rows()
    for row in rows:
        row.update(config=config or ("standard" if day < 15 else "harder"), config_version="sha256:c")
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    if identifier:
        view = dataclasses.replace(view, identity=dataclasses.replace(view.identity, identifier=identifier))
    return view


def _run(root: Path, view) -> Path:
    return runner.run(view, xtasks_root=root / "xtasks", reports_root=root / "reports", library=None,
                      provenance=runner.Provenance(), render=lambda figure: b"\x89PNG", now=NOW)


def _numbers(folder: Path, block: str = "history") -> BlockNumbers:
    return BlockNumbers.model_validate_json((folder / "sim_task" / block / "numbers.json").read_bytes())


#: The days whose history the tests read, each written again once every day is written.
READ = (0, 9, 10, 17, 29)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The 30 days, written in a shuffled order, each history as of what was written before it;
    then the days the tests read written again, so each holds every session dated before it and
    none after. The declaration changes on day 20. Each session's folder, by day."""
    root = tmp_path_factory.mktemp("history")
    days = list(DAYS)
    random.Random(7).shuffle(days)
    folders = {}
    for day in [*days, *READ]:
        _declare(root / "xtasks", _declaration(last_n=50 if day < 20 else 30))
        folders[day] = _run(root, _session(day))
    return root, folders


def test_it_is_registered_and_keeps_the_interface():
    assert blocks.BLOCKS["history"] is History
    assert blocks.block_problems(History) == []
    assert (History.name, History.version, History.needs) == ("history", 1, frozenset({"trials"}))
    assert History.runs_last is True
    assert {key: metric.flaggable for key, metric in History.metrics.items()} == {
        "n_sessions": False, "days_on_task": False, "first_session": False}
    assert KINDS == ("stage", "config", "task_version", "declaration_version", "full_task")


def test_series_holds_every_past_session_in_order(tree):
    _, folders = tree
    numbers = _numbers(folders[29])
    rows = numbers.tables["series"]
    identifiers = [folder.name for _, folder in sorted(folders.items())]
    assert [row["identifier"] for row in rows] == identifiers
    assert [row["session_datetime"] for row in rows] == [
        (START + dt.timedelta(days=day)).isoformat() for day in DAYS]
    assert [row["behavior_summary.percent_correct"] for row in rows] == [
        pytest.approx(_numbers(folders[day], "behavior_summary").metrics["percent_correct"]) for day in DAYS]
    assert [row["staircase.stage_reached"] for row in rows] == [0] * 10 + [1] * 20
    assert [row["stage"] for row in rows] == ["Alone"] * 10 + ["Crowd"] * 20
    assert [row["config"] for row in rows] == ["standard sha256:c"] * 15 + ["harder sha256:c"] * 15
    assert {row["task_hashes"] for row in rows} == {"sha256:sim"}
    assert [row["full_task"] for row in rows] == ["no"] * 30
    assert [row["demo"] for row in rows] == [False] * 30
    versions = [row["declaration_version"] for row in rows]
    assert len(set(versions[:20])) == 1 and len(set(versions[20:])) == 1 and versions[19] != versions[20]
    assert numbers.metrics["n_sessions"] == 30
    assert numbers.metrics["days_on_task"] == pytest.approx(29.0)
    assert numbers.metrics["first_session"] == pytest.approx(START.timestamp())
    assert numbers.units == {"n_sessions": "sessions", "days_on_task": "days",
                             "first_session": "s since 1970-01-01 UTC"}


def test_markers_at_each_change(tree):
    _, folders = tree
    markers = _numbers(folders[29]).tables["markers"]
    day = {folder.name: number for number, folder in folders.items()}
    version = {row["identifier"]: row["declaration_version"] for row in _numbers(folders[29]).tables["series"]}
    assert [(day[row["identifier"]], row["kind"], row["from"], row["to"]) for row in markers] == [
        (10, "stage", "Alone", "Crowd"),
        (15, "config", "standard sha256:c", "harder sha256:c"),
        (20, "declaration_version", version[folders[19].name], version[folders[20].name])]
    assert [row["session_datetime"] for row in markers] == [
        (START + dt.timedelta(days=number)).isoformat() for number in (10, 15, 20)]


def test_each_history_is_as_of_its_own_session(tree):
    """A session's history holds the sessions before it, never one dated after, whatever was
    written first; and its markers are those up to it."""
    _, folders = tree
    for number in (0, 9, 10, 17):
        numbers = _numbers(folders[number])
        assert [row["identifier"] for row in numbers.tables["series"]] == [
            folders[day].name for day in range(number + 1)]
        assert numbers.metrics["n_sessions"] == number + 1
        assert numbers.metrics["days_on_task"] == pytest.approx(number)
    assert [row["kind"] for row in _numbers(folders[17]).tables["markers"]] == ["stage", "config"]


def test_the_first_session_has_no_markers(tree):
    _, folders = tree
    numbers = _numbers(folders[0])
    assert numbers.metrics["n_sessions"] == 1 and numbers.metrics["days_on_task"] == 0
    assert numbers.metrics["first_session"] == pytest.approx(START.timestamp())
    assert numbers.tables["markers"] == []
    assert len(numbers.tables["series"]) == 1


def test_the_figure_is_written_and_listed(tree):
    _, folders = tree
    report = TaskReport.model_validate_json((folders[29] / "sim_task" / "report.json").read_bytes())
    entries = {entry.name: entry for entry in report.blocks}
    assert [entry.name for entry in report.blocks] == ["history", "behavior_summary", "staircase"]
    assert entries["history"].status == "ran"
    assert [(figure.name, figure.file) for figure in entries["history"].figures] == [("series", "history/series.png")]
    assert (folders[29] / "sim_task" / "history" / "series.png").read_bytes() == b"\x89PNG"


# ---------------------------------------------------------------------------
# Built directly: the pieces a tree reaches only slowly
# ---------------------------------------------------------------------------


def _numbers_of(block: str, version: int = 1, settings=None, tables=None, units=None, **metrics) -> BlockNumbers:
    return BlockNumbers(block=block, block_version=version, settings=settings or {}, metrics=metrics,
                        units=units or {key: "fraction" for key in metrics}, tables=tables or {})


def _staircase(stage: int | None, full: int = 0, stages=("Alone", "Fade-in", "Crowd")) -> BlockNumbers:
    return _numbers_of("staircase", settings={"stages": list(stages)}, stage_reached=stage, full_task=full,
                       units={"stage_reached": "stage", "full_task": "0 or 1"})


def _past_session(identifier: str, when: dt.datetime, *, numbers=(), hashes=("sha256:sim",), version="sha256:d",
                  demo: bool = False, config: str | None = None, session_id: str | None = None) -> PastSession:
    """An earlier report. Its session id names its UTC date as the lab day, numbered by the fifth
    of the day it began in, so sessions of one day are told apart, unless `session_id` is given."""
    found = {item.block: item for item in numbers}
    session_id = session_id or f"{when:%Y-%m-%d}_{1 + when.hour // 5:02d}"
    if config is not None:
        found["history"] = _numbers_of("history", tables={"series": [{"identifier": identifier, "config": config}]},
                                       units={})
    manifest = ReportManifest(identifier=identifier, subject="sim", session_id=session_id, session_datetime=when,
                              demo=demo,
                              source="sim", wl_xeval=WlXeval(version="0.0.1"), created_at=NOW)
    report = TaskReport(task="sim_task", task_hashes=list(hashes), runs=[1], blocks=[],
                        declaration=DeclarationRef(path="tasks/sim_task/analysis.toml", version=version))
    return PastSession(identifier, when, manifest, report, found)


def _slice(when: dt.datetime | None = None, *, demo: bool = False, config: str | None = "standard"):
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("error")], demo=demo,
                                 session_datetime=when or START + dt.timedelta(days=40))
    rows = view.runs.rows()
    for row in rows:
        row.update(config=config, config_version=None)
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    return view.for_task("sim_task")


def _history(sessions, *, this=None, task=None, series=("behavior_summary.percent_correct",), side=False,
             **settings):
    """`History` run on `task` (a session on day 40 by default) over `sessions`, with this
    session's numbers `this` (blocks by name) and declaration version `sha256:d`, in a side report
    when `side`."""
    present = ThisSession(declaration_version="sha256:d", numbers={item.block: item for item in this or ()},
                          side=side)
    past = dataclasses.replace(Past(tuple(sessions)), this_session=present)
    return History().run(task or _slice(), History.Settings(series=series, **settings), past)


def _correct(value) -> BlockNumbers:
    return _numbers_of("behavior_summary", percent_correct=value)


def test_this_sessions_values_are_its_own_blocks():
    result = _history([_past_session("a", START, numbers=[_correct(0.5)])], this=[_correct(0.75)])
    rows = result.tables["series"].rows()
    assert [(row["identifier"], row["behavior_summary.percent_correct"]) for row in rows] == [
        ("a", 0.5), (_slice().session.identity.identifier, 0.75)]


def test_a_value_of_another_block_version_is_left_out_and_said():
    sessions = [_past_session("a", START, numbers=[_numbers_of("behavior_summary", 1, percent_correct=0.5)]),
                _past_session("b", START + dt.timedelta(days=1),
                              numbers=[_numbers_of("behavior_summary", 2, percent_correct=0.6)])]
    result = _history(sessions, this=[_numbers_of("behavior_summary", 2, percent_correct=0.7)])
    assert [row["behavior_summary.percent_correct"] for row in result.tables["series"].rows()] == [None, 0.6, 0.7]
    assert ("behavior_summary.percent_correct: 1 earlier session gave it at another version of behavior_summary, "
            "so it shows no value there (wlxe rerun re-runs it)") in result.notes
    # Without this session's numbers, the latest version among the earlier ones is the one shown.
    alone = _history(sessions)
    assert [row["behavior_summary.percent_correct"] for row in alone.tables["series"].rows()] == [None, 0.6, None]
    assert "behavior_summary.percent_correct: this session's behavior_summary gave no numbers" in alone.notes


def test_markers_compare_with_the_last_session_that_said():
    """A session that cannot say a kind (no staircase numbers, no history row for its config)
    neither makes nor hides a change: the next that says is compared with the last that said."""
    day = dt.timedelta(days=1)
    sessions = [_past_session("a", START, numbers=[_staircase(0)], config="standard"),
                _past_session("b", START + day, config=None),
                _past_session("c", START + 2 * day, numbers=[_staircase(2, full=1)], config="harder",
                              hashes=("sha256:u", "sha256:t"), version="sha256:e")]
    result = _history(sessions, this=[_staircase(2, full=1)])
    markers = [(row["identifier"], row["kind"], row["from"], row["to"]) for row in result.tables["markers"].rows()]
    this = _slice().session.identity.identifier
    assert markers == [("c", "stage", "Alone", "Crowd"), ("c", "config", "standard", "harder"),
                       ("c", "task_version", "sha256:sim", "sha256:t, sha256:u"),
                       ("c", "declaration_version", "sha256:d", "sha256:e"), ("c", "full_task", "no", "yes"),
                       (this, "config", "harder", "standard"), (this, "task_version", "sha256:t, sha256:u",
                                                                "sha256:sim"),
                       (this, "declaration_version", "sha256:e", "sha256:d")]
    assert "1 earlier session shows no config: its report holds no history numbers, which record it" in result.notes


def test_a_session_without_the_staircase_makes_no_stage_marker_and_says_so():
    sessions = [_past_session("a", START, numbers=[_correct(0.5)])]
    result = _history(sessions, this=[_correct(0.6)])
    assert [row["kind"] for row in result.tables["markers"].rows()] == []
    assert ("no stage or full-task markers: no session here has the staircase block's numbers, which read "
            "them") in result.notes


def test_a_stage_past_the_declared_stages_is_named_by_its_index():
    sessions = [_past_session("a", START, numbers=[_staircase(5, stages=("Alone",))])]
    rows = _history(sessions, this=[_staircase(0, stages=("Alone",))]).tables["series"].rows()
    assert [row["stage"] for row in rows] == ["stage 5", "Alone"]


def test_demos_are_left_out_unless_asked_for():
    day = dt.timedelta(days=1)
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session("demo", START + day, numbers=[_correct(0.9)], demo=True),
                _past_session("b", START + 2 * day, numbers=[_correct(0.6)])]
    assert [row["identifier"] for row in _history(sessions).tables["series"].rows()][:-1] == ["a", "b"]
    shown = _history(sessions, include_demo=True).tables["series"].rows()
    assert [(row["identifier"], row["demo"]) for row in shown][:-1] == [("a", False), ("demo", True), ("b", False)]
    own = _history(sessions, task=_slice(demo=True))
    assert own.tables["series"].rows()[-1]["demo"] is True
    assert ("this session is a demo: it is shown here, and left out of later sessions' history unless "
            "include_demo") in own.notes


def test_sessions_dated_after_this_one_are_left_out_and_counted():
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session("later", START + dt.timedelta(days=60), numbers=[_correct(0.9)])]
    result = _history(sessions)
    assert [row["identifier"] for row in result.tables["series"].rows()][:-1] == ["a"]
    assert "1 session dated after this one is left out: a history is as of its session" in result.notes


def test_an_undated_session_is_shown_alone_and_not_placed():
    """An undated session is before nothing and after nothing (the final review's Minor 3): no
    earlier session, nor a later one, is shown with it, as the runner's flags compare it with none."""
    view = sim.synthetic_session([SimTrial("correct")])
    view = dataclasses.replace(view, identity=dataclasses.replace(view.identity, session_datetime=None))
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session("later", NOW + dt.timedelta(days=60), numbers=[_correct(0.9)])]
    result = _history(sessions, task=view.for_task("sim_task"))
    assert result.metrics == {"n_sessions": 1, "days_on_task": None, "first_session": None}
    assert [row["identifier"] for row in result.tables["series"].rows()] == [view.identity.identifier]
    assert result.tables["series"].rows()[-1]["session_datetime"] is None
    assert ("this session has no date, so no earlier session is shown with it, and it is not placed in time"
            in result.notes)
    assert polish_problems(result.figures[0].figure) == []


def test_configs_are_each_run_s_named_with_their_version():
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("correct", run=2), SimTrial("correct", run=3)])
    rows = view.runs.rows()
    for row, (config, version) in zip(rows, (("b", "sha256:2"), ("a", None), (None, None)), strict=True):
        row.update(config=config, config_version=version)
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    result = _history([], task=view.for_task("sim_task"))
    assert result.tables["series"].rows()[-1]["config"] == "a, b sha256:2, none"


def test_the_numbers_are_strict_json(tree):
    _, folders = tree
    text = (folders[29] / "sim_task" / "history" / "numbers.json").read_text()
    json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} in numbers.json"))
    result = _history([_past_session("a", START, numbers=[_correct(None)])])
    numbers = BlockNumbers(block="history", block_version=1, metrics=dict(result.metrics),
                           units={key: metric.unit for key, metric in History.metrics.items()},
                           tables={name: table.rows() for name, table in result.tables.items()})
    dump(numbers)


# ---------------------------------------------------------------------------
# Settings and the declaration's check
# ---------------------------------------------------------------------------


def test_series_is_required_and_held_to_its_form():
    with pytest.raises(ValidationError):
        History.Settings()
    for bad in ((), ("percent_correct",), ("behavior_summary.",), ("Behavior.percent",), ("a.b", "a.b"),
                tuple(f"behavior_summary.metric_{k}" for k in range(9))):
        with pytest.raises(ValidationError):
            History.Settings(series=bad)
    assert History.Settings(series=("behavior_summary.percent_correct",)).include_demo is False
    with pytest.raises(ValidationError, match="given more than once"):
        History.Settings(series=("behavior_summary.percent_correct",) * 2)


def _checked(series, more_blocks: str = "") -> list[str]:
    text = _declaration(series=series) + more_blocks
    return declaration.check(declaration.Declaration.model_validate(tomllib.loads(text)),
                             library_keys=None)


def test_the_check_holds_each_series_to_a_metric_of_a_block_used_offline():
    assert _checked(SERIES) == []
    assert _checked(("session_stats.total_trials", "behavior_summary.nonesuch", "history.n_sessions",
                     "outcome_grid.n_trials")) == [
        "blocks[0].settings.series[0]: 'session_stats.total_trials' names 'session_stats', a block this "
        "declaration does not use",
        "blocks[0].settings.series[1]: 'behavior_summary.nonesuch': 'behavior_summary' has no metric 'nonesuch'",
        "blocks[0].settings.series[2]: 'history.n_sessions' is history's own; it draws other blocks' metrics",
        "blocks[0].settings.series[3]: 'outcome_grid.n_trials' names 'outcome_grid', a block this declaration "
        "does not use"]
    online = '\n[[blocks]]\nname = "outcome_grid"\nwhen = "online"\n'
    assert _checked(("outcome_grid.n_trials",), online) == [
        "blocks[0].settings.series[0]: 'outcome_grid.n_trials': 'outcome_grid' runs online only, so no report "
        "holds its numbers"]
    assert _checked(("outcome_grid.n_trials",), online.replace("online", "both")) == []


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------


def _changing(start: dt.datetime, count: int, step: dt.timedelta, prefix: str) -> list[PastSession]:
    """`count` sessions `step` apart, each changing stage, config, task and declaration from the
    one before: four markers a session after the first."""
    return [_past_session(f"{prefix}{k}", start + k * step, numbers=[_correct(0.4 + 0.02 * k), _staircase(k % 3)],
                          config=f"config {k}", hashes=(f"sha256:{k}",), version=f"sha256:v{k}")
            for k in range(count)]


def _shapes():
    """Histories to draw: one session; a month; 12 markers in 5 days; that dense run inside two
    years; three series, one with no values; demos; a thousand sessions."""
    day = dt.timedelta(days=1)
    this = [_correct(0.7), _staircase(1)]
    month = [_past_session(f"m{k}", START + k * day, numbers=[_correct(0.3 + 0.01 * k), _staircase(min(k // 10, 2))],
                           config="standard" if k < 15 else "harder") for k in range(30)]
    dense = [_past_session(f"d{k}", START + k * 0.4 * day, numbers=[_correct(0.5), _staircase(k % 2)],
                           config=f"c{k % 4}") for k in range(13)]
    long_ago = [_past_session(f"y{k}", START - dt.timedelta(days=700) + k * 30 * day, numbers=[_correct(0.4)])
                for k in range(20)]
    demos = [_past_session(f"demo{k}", START + k * 3 * day, numbers=[_correct(0.2)], demo=bool(k % 2))
             for k in range(8)]
    many = [_past_session(f"n{k}", START - dt.timedelta(days=1100) + k * day, numbers=[_correct(0.5 + 0.3 * np.sin(k))],
                          config="standard" if k < 500 else "harder") for k in range(1000)]
    three = ("behavior_summary.percent_correct", "staircase.stage_reached", "session_stats.total_trials")
    stats = BlockNumbers(block="session_stats", block_version=1, metrics={"total_trials": 120},
                         units={"total_trials": "trials"})
    return [
        ("one", [], {}, this),
        ("month", month, {}, this),
        ("dense", dense, {}, this),
        ("changing", _changing(START, 12, 0.4 * day, "c"), {}, this),
        ("dense_in_years", long_ago + _changing(START, 12, 0.4 * day, "c"), {}, this),
        ("three_series", month, {"series": three}, [*this, stats]),
        ("no_values", [_past_session("a", START)], {"series": three}, []),
        ("demos", demos, {"include_demo": True}, this),
        ("many", many, {}, this),
        ("every_key", demos + _changing(START + 30 * day, 6, 0.3 * day, "e")
         + [_past_session("lone", START + 60 * day, numbers=[_correct(0.4), _staircase(2)], config="config 5")],
         {"include_demo": True}, this),
    ]


def test_every_figure_is_polished():
    seen = 0
    for name, sessions, settings, this in _shapes():
        result = _history(sessions, this=this, **settings)
        (figure,) = result.figures
        assert figure.name == "series" and figure.title == "History on the task" and figure.alt, name
        assert polish_problems(figure.figure) == [], name
        shown = [text.get_text() for text in figure.figure.findobj(Text) if text.get_visible()]
        assert [text for text in shown if "_" in text] == [], name
        seen += 1
    assert seen == len(_shapes())


def test_twelve_markers_in_five_days_inside_years_are_one_labeled_band():
    """Four sessions in five days, each changing stage, config, task and declaration, after two
    years without a change: twelve markers, drawn as one band labeled with their count."""
    day = dt.timedelta(days=1)
    long_ago = [_past_session(f"y{k}", START - dt.timedelta(days=700) + k * 30 * day, numbers=[_correct(0.4)],
                              hashes=("sha256:0",), version="sha256:v0") for k in range(20)]
    last = {"hashes": ("sha256:sim",), "version": "sha256:d"}
    changing = [_past_session(f"c{k}", START + k * 1.25 * day, numbers=[_correct(0.5), _staircase(k % 3)],
                              config=f"config {k}",
                              **(last if k == 3 else {"hashes": (f"sha256:{k}",), "version": f"sha256:v{k}"}))
                for k in range(4)]
    result = _history(long_ago + changing, this=[_correct(0.7), _staircase(0)],
                      task=_slice(START + 40 * day, config="config 3"))
    markers = result.tables["markers"].rows()
    assert len(markers) == 12
    assert {row["identifier"] for row in markers} == {"c1", "c2", "c3"}
    assert sorted({row["kind"] for row in markers}) == sorted(("stage", "config", "task_version", "declaration_version"))
    fig = result.figures[0].figure
    strip = fig.get_axes()[0]
    assert [text.get_text() for text in strip.texts] == ["12 changes"]
    assert len(fig.get_axes()[1].patches) == 1  # the band, across the panel
    assert polish_problems(fig) == []


def test_markers_far_apart_are_lines_labeled_by_kind():
    day = dt.timedelta(days=1)
    sessions = [_past_session("a", START, numbers=[_correct(0.5), _staircase(0)], config="standard"),
                _past_session("b", START + 10 * day, numbers=[_correct(0.5), _staircase(1)], config="standard"),
                _past_session("c", START + 20 * day, numbers=[_correct(0.5), _staircase(1)], config="harder")]
    result = _history(sessions, this=[_correct(0.6), _staircase(1)], task=_slice(START + 30 * day, config="harder"))
    fig = result.figures[0].figure
    strip = fig.get_axes()[0]
    assert [text.get_text() for text in strip.texts] == ["Stage", "Config"]
    assert all(line.get_color() == HAIRLINE for line in strip.lines)
    panel = fig.get_axes()[1]
    assert [round(float(line.get_xdata()[0])) for line in panel.lines if line.get_color() == HAIRLINE] == [
        round(float(x)) for x in (_x(START + 10 * day), _x(START + 20 * day))]


def _x(when: dt.datetime) -> float:
    """Where `_past_session` places a session begun at `when`: its day, a fifth of a day on for
    each fifth of the day before the one it began in."""
    return float(mdates.date2num(dt.datetime(when.year, when.month, when.day))) + 0.2 * (when.hour // 5)


def test_this_session_is_the_accent_and_earlier_ones_navy():
    result = _history([_past_session("a", START, numbers=[_correct(0.5)])], this=[_correct(0.6)])
    panel = result.figures[0].figure.get_axes()[-1]
    colors = [tuple(np.round(collection.get_facecolor()[0][:3], 3)) for collection in panel.collections]
    assert tuple(np.round(mcolors.to_rgb(NAVY), 3)) in colors
    assert tuple(np.round(mcolors.to_rgb(MAGENTA), 3)) in colors


def test_whole_number_series_tick_in_whole_numbers():
    sessions = [_past_session(f"s{k}", START + dt.timedelta(days=k), numbers=[_staircase(k % 3)]) for k in range(5)]
    result = _history(sessions, this=[_staircase(1)], series=("staircase.stage_reached",))
    panel = result.figures[0].figure.get_axes()[-1]
    result.figures[0].figure.canvas.draw()
    ticks = [tick for tick in panel.get_yticks() if panel.get_ylim()[0] <= tick <= panel.get_ylim()[1]]
    assert ticks and all(float(tick).is_integer() for tick in ticks)


def test_the_figure_renders_the_same_bytes_twice():
    result = _history(_shapes()[3][1], this=[_correct(0.7), _staircase(1)])
    fig = result.figures[0].figure
    assert render_png(fig) == render_png(fig)


def test_a_session_at_this_ones_time_is_later_unless_it_is_this_one_read_again():
    """A re-run reads this session's own earlier report: it is neither earlier nor later."""
    this = _slice()
    when = this.session.identity.session_datetime
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session(this.session.identity.identifier, when, numbers=[_correct(0.9)])]
    again = _history(sessions, task=this)
    assert [row["identifier"] for row in again.tables["series"].rows()] == ["a", this.session.identity.identifier]
    assert not [note for note in again.notes if "dated after" in note]
    other = _history([*sessions[:1], _past_session("other", when, numbers=[_correct(0.9)])], task=this)
    assert "1 session dated after this one is left out: a history is as of its session" in other.notes


def test_one_session_with_the_staircase_is_enough_for_stage_markers():
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session("b", START + dt.timedelta(days=1), numbers=[_staircase(0)])]
    result = _history(sessions, this=[_staircase(1)])
    assert not [note for note in result.notes if "no stage or full-task markers" in note]
    assert [row["kind"] for row in result.tables["markers"].rows() if row["kind"] == "stage"] == ["stage"]


def test_what_a_report_does_not_say_is_none_never_zero_or_no():
    """A metric written null, a staircase with no stage or no full-task value, and a report with
    no task hashes are each unknown, not a value."""
    sessions = [_past_session("a", START, numbers=[_correct(None), _numbers_of("staircase", stage_reached=None,
                                                                                full_task=None)], hashes=()),
                _past_session("b", START + dt.timedelta(days=1), numbers=[_numbers_of("behavior_summary", 2,
                                                                                       percent_correct=None)])]
    result = _history(sessions, this=[_correct(0.6)])
    first, second, _ = result.tables["series"].rows()
    assert first["behavior_summary.percent_correct"] is None
    assert (first["stage"], first["full_task"], first["task_hashes"]) == (None, None, None)
    # Another version's null is not a value left out.
    assert second["behavior_summary.percent_correct"] is None
    assert not [note for note in result.notes if "another version" in note]
    assert not [row for row in result.tables["markers"].rows() if row["kind"] in ("stage", "full_task", "task_version")]


def test_only_the_tasks_own_runs_and_their_hashes_say_its_config_and_version():
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("correct", run=2), SimTrial("correct", run=3)])
    rows = view.runs.rows()
    for row, (config, task_hash) in zip(rows, (("a", "sha256:1"), ("b", None), ("left out", "sha256:3")),
                                        strict=True):
        row.update(config=config, config_version=None, task_hash=task_hash)
    view = dataclasses.replace(view, runs=Table.from_rows(rows))
    last = _history([], task=view.for_task("sim_task", runs=[1, 2])).tables["series"].rows()[-1]
    assert (last["config"], last["task_hashes"]) == ("a, b", "sha256:1")


def _titles(result) -> list[str]:
    return [ax.get_title(loc="left") for ax in result.figures[0].figure.get_axes() if ax.get_title(loc="left")]


def test_panel_titles_name_the_metric_its_block_when_shared_and_its_unit_once():
    stats = BlockNumbers(block="session_stats", block_version=1, metrics={"total_trials": 120, "percent_correct": 0.5},
                         units={"total_trials": "trials", "percent_correct": "fraction"})
    series = ("behavior_summary.percent_correct", "session_stats.percent_correct", "session_stats.total_trials")
    result = _history([_past_session("a", START, numbers=[_correct(0.5), stats])], this=[_correct(0.6), stats],
                      series=series)
    assert _titles(result) == ["Fraction correct, behavior summary", "Fraction correct, session stats", "Total trials"]
    assert result.figures[0].figure._suptitle.get_text() == "History on the task"


def test_without_this_sessions_numbers_the_unit_is_the_latest_sessions():
    sessions = [_past_session("a", START, numbers=[_numbers_of("behavior_summary", units={"percent_correct": "old"},
                                                               percent_correct=0.5)]),
                _past_session("b", START + dt.timedelta(days=1),
                              numbers=[_numbers_of("behavior_summary", units={"percent_correct": "new"},
                                                   percent_correct=0.5)])]
    assert _titles(_history(sessions)) == ["Fraction correct (new)"]


def test_a_groups_label_names_one_sessions_kinds_and_counts_a_bands():
    assert _Group(0.0, 0.0, ["stage"], 1).text == "Stage"
    assert _Group(0.0, 0.0, ["stage", "config"], 1).text == "Stage and config"
    assert _Group(0.0, 0.0, ["stage", "declaration_version"], 1).text == "2 changes"
    assert _Group(0.0, 1.0, ["stage", "config"], 2).text == "2 changes"
    assert _Group(0.0, 1.0, ["stage"] * 2, 2).text == "2 changes"


def test_markers_each_closer_than_the_gap_to_the_last_are_one_group():
    markers = [{"identifier": name, "kind": "stage"} for name in "abcd"]
    groups = _groups(markers, {"a": 0.0, "b": 0.8, "c": 1.6, "d": 5.0}, 1.0)
    assert [(group.first, group.last, group.sessions) for group in groups] == [(0.0, 1.6, 3), (5.0, 5.0, 1)]


def test_one_session_is_drawn_with_two_days_either_side_and_a_lone_change_has_no_band():
    result = _history([], this=[_correct(0.6)])
    low, high = result.figures[0].figure.get_axes()[-1].get_xlim()
    assert high - low == pytest.approx(4.0)
    far = _history([_past_session("a", START, numbers=[_staircase(0)]),
                    _past_session("b", START + dt.timedelta(days=20), numbers=[_staircase(1)])],
                   this=[_staircase(1)], series=("staircase.stage_reached",))
    strip = far.figures[0].figure.get_axes()[0]
    assert [text.get_text() for text in strip.texts] == ["Stage"] and len(strip.patches) == 0
    assert "1 change marked as gray lines across the panels" in far.figures[0].alt
    assert "stage on 2027-01-21" in far.figures[0].alt


def test_past_150_sessions_the_earlier_ones_are_a_line_without_dots():
    sessions = [_past_session(f"n{k}", START + dt.timedelta(days=k), numbers=[_correct(0.5)]) for k in range(151)]
    panel = _history(sessions, this=[_correct(0.6)], task=_slice(START + dt.timedelta(days=200))).figures[0] \
        .figure.get_axes()[-1]
    colors = [tuple(np.round(collection.get_facecolor()[0][:3], 3)) for collection in panel.collections]
    assert colors == [tuple(np.round(mcolors.to_rgb(MAGENTA), 3))]


def test_the_dates_are_on_the_lowest_panel_with_values():
    stats = BlockNumbers(block="session_stats", block_version=1, metrics={"total_trials": None},
                         units={"total_trials": "trials"})
    result = _history([_past_session("a", START, numbers=[_correct(0.5), stats])], this=[_correct(0.6), stats],
                      series=("behavior_summary.percent_correct", "session_stats.total_trials"))
    fig = result.figures[0].figure
    render_png(fig)
    *_, drawn, empty = fig.get_axes()
    assert drawn.get_xlabel() == "Session date" and empty.get_xlabel() == ""
    shown = [label.get_text() for label in drawn.get_xticklabels() if label.get_visible() and label.get_text()]
    assert shown and all(re.fullmatch(r"[A-Z][a-z]{2}( \d{1,2})?(,? \d{4})?|\d{4}", text) for text in shown), shown
    assert polish_problems(fig) == []


def test_five_keys_take_two_rows():
    every_key = _shapes()[-1]
    fig = _history(every_key[1], this=every_key[3], **every_key[2]).figures[0].figure
    (legend,) = fig.legends
    assert len(legend.get_texts()) == 5 and legend._ncols == 3


def test_a_session_is_drawn_on_the_lab_day_its_id_names_not_its_utc_date():
    """A session the lab began late on Feb 9 (local), already Feb 10 in UTC: its id says Feb 9,
    and that is where it is drawn, and written."""
    late = dt.datetime(2027, 2, 10, 2, 30, tzinfo=dt.timezone.utc)
    view = sim.synthetic_session([SimTrial("correct")], session_datetime=late)
    view = dataclasses.replace(view, identity=dataclasses.replace(view.identity, session_id="2027-02-09_01"))
    earlier = _past_session("a", dt.datetime(2027, 2, 3, 1, tzinfo=dt.timezone.utc), numbers=[_correct(0.5)],
                            session_id="2027-02-02_02")
    result = _history([earlier], task=view.for_task("sim_task"), this=[_correct(0.6)])
    rows = result.tables["series"].rows()
    assert [row["session_date"] for row in rows] == ["2027-02-02", "2027-02-09"]
    panel = result.figures[0].figure.get_axes()[-1]
    (this,) = [collection for collection in panel.collections
               if tuple(np.round(collection.get_facecolor()[0][:3], 3)) == tuple(np.round(mcolors.to_rgb(MAGENTA), 3))]
    assert this.get_offsets()[0][0] == pytest.approx(mdates.date2num(dt.datetime(2027, 2, 9)))
    (navy,) = [collection for collection in panel.collections if collection is not this]
    assert navy.get_offsets()[0][0] == pytest.approx(mdates.date2num(dt.datetime(2027, 2, 2)) + 0.2)
    assert "on 2027-02-02 to 2027-02-09 (lab days)" in result.figures[0].alt.replace("from 2027", "on 2027")
    assert not [note for note in result.notes if "lab day" in note]
    unnamed = _history([_past_session("b", START, numbers=[_correct(0.5)], session_id="odd")])
    assert ("1 session has an id naming no lab day (YYYY-MM-DD_NN), so placed on the UTC date") in unnamed.notes


def test_change_labels_are_level_beside_their_lines_and_stacked_only_where_they_would_meet():
    day = dt.timedelta(days=1)
    far = [_past_session("a", START, numbers=[_staircase(0)], config="standard"),
           _past_session("b", START + 20 * day, numbers=[_staircase(1)], config="standard"),
           _past_session("c", START + 40 * day, numbers=[_staircase(1)], config="harder")]
    fig = _history(far, this=[_staircase(1)], task=_slice(START + 60 * day, config="harder"),
                   series=("staircase.stage_reached",)).figures[0].figure
    strip = fig.get_axes()[0]
    assert [(text.get_text(), text.get_rotation()) for text in strip.texts] == [("Stage", 0.0), ("Config", 0.0)]
    assert {text.xy[1] for text in strip.texts} == {0.5}  # one row
    # Two changes 4 days apart in 60: their lines stand apart, their labels would meet.
    near = [_past_session("a", START, numbers=[_staircase(0)], config="standard"),
            _past_session("b", START + 30 * day, numbers=[_staircase(1)], config="standard"),
            _past_session("c", START + 34 * day, numbers=[_staircase(1)], config="harder")]
    fig = _history(near, this=[_staircase(1)], task=_slice(START + 60 * day, config="harder"),
                   series=("staircase.stage_reached",)).figures[0].figure
    strip = fig.get_axes()[0]
    # The earlier label rises a row, so the later line stops below it.
    assert sorted((text.get_text(), text.xy[1]) for text in strip.texts) == [("Config", 0.5), ("Stage", 1.5)]
    assert polish_problems(fig) == []


def test_change_labels_climb_where_a_later_line_would_cross_an_earlier_label():
    """Three changes a quarter inch apart: placed right to left, each earlier label rises a row
    over the next, so no line crosses a label; one at the right edge sits on its line's left."""
    day = dt.timedelta(days=1)
    old = {"version": "sha256:c"}
    sessions = [_past_session("a", START, numbers=[_staircase(0)], config="standard", **old),
                _past_session("b", START + 30 * day, numbers=[_staircase(1)], config="standard", **old),
                _past_session("c", START + 33 * day, numbers=[_staircase(1)], config="harder", **old),
                _past_session("d", START + 36 * day, numbers=[_staircase(1)], config="harder")]
    fig = _history(sessions, this=[_staircase(1)], task=_slice(START + 60 * day, config="standard"),
                   series=("staircase.stage_reached",)).figures[0].figure
    strip = fig.get_axes()[0]
    assert [(text.get_text(), text.xy[1], text.get_ha()) for text in strip.texts] == [
        ("Stage", 2.5, "left"), ("Config", 1.5, "left"), ("Analysis version", 0.5, "left"), ("Config", 0.5, "right")]
    assert polish_problems(fig) == []


def _texts(figure) -> list[str]:
    return [text.get_text() for text in figure.findobj(Text) if text.get_text()]


def test_a_stage_is_drawn_by_its_name():
    """The final review's Minor 6: the stage reached ticks by the stages' names, not their index."""
    sessions = [_past_session(f"s{day}", START + dt.timedelta(days=day), numbers=[_staircase(day % 3)])
                for day in range(3)]
    result = _history(sessions, this=[_staircase(1)], series=("staircase.stage_reached",))
    (ax,) = [ax for ax in result.figures[0].figure.get_axes() if ax.get_title(loc="left") == "Stage reached"]
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["Alone", "Fade-in", "Crowd"]
    assert ax.get_ylim() == (-0.5, 2.5)
    assert polish_problems(result.figures[0].figure) == []


def _settled(value, *, units=None, stepped=("Fade-in",), setting="distractor_luminance") -> BlockNumbers:
    settings = {"stages": ["Alone", "Fade-in", "Crowd"], "variables": {"Fade-in": setting}}
    if units is not None:
        settings["units"] = units
    per_stage = [{"block_type": stage, "last_value": 0.5 if stage in stepped else None}
                 for stage in ("Alone", "Fade-in", "Crowd")]
    return _numbers_of("staircase", settings=settings, tables={"per_stage": per_stage}, settled_value=value,
                       units={"settled_value": "setting's unit"})


def test_a_value_in_its_settings_unit_names_the_setting_and_its_unit():
    """The final review's Minor 6: never the catalogue's placeholder "(setting's unit)"; the
    setting the last staircased stage steps, and its unit as the staircase declares it."""
    units = {"distractor_luminance": "cd/m2"}
    sessions = [_past_session("a", START, numbers=[_settled(0.4, units=units)])]
    result = _history(sessions, this=[_settled(0.6, units=units)], series=("staircase.settled_value",))
    texts = _texts(result.figures[0].figure)
    assert "Settled value, distractor luminance (cd/m2)" in texts
    assert not any("setting's unit" in text for text in texts)
    assert polish_problems(result.figures[0].figure) == []
    # A unit the setting's name already says is not said again (the pop-out's distractor fraction).
    fraction = _history([], this=[_settled(0.6, units={"distractor_fraction": "fraction"},
                                           setting="distractor_fraction")], series=("staircase.settled_value",))
    assert "Settled value, distractor fraction" in _texts(fraction.figures[0].figure)
    # With no unit declared, the setting alone.
    bare = _history([], this=[_settled(0.6)], series=("staircase.settled_value",))
    assert "Settled value, distractor luminance" in _texts(bare.figures[0].figure)
    # With no staircased stage this session, the one setting the staircase names.
    none = _history([], this=[_settled(None, stepped=())], series=("staircase.settled_value",))
    titles = _texts(none.figures[0].figure)
    assert "Settled value, distractor luminance" in titles
    assert not any("setting's unit" in text for text in titles)


def test_a_series_with_no_value_is_a_short_band():
    """The final review's Minor 6: a series with no value is a band saying so, not a full panel."""
    result = _history([_past_session("a", START, numbers=[_correct(0.5)])], this=[_correct(0.75)],
                      series=("behavior_summary.percent_correct", "reaction_times.median_rt_s"))
    full, empty = result.figures[0].figure.get_axes()
    assert empty.get_position().height < 0.5 * full.get_position().height
    assert polish_problems(result.figures[0].figure) == []


# ---------------------------------------------------------------------------
# A side report's history (`wlxe run --past-from`)
# ---------------------------------------------------------------------------

def test_a_side_reports_history_marks_this_session_partial():
    """The past, then this session marked partial: in the table, the figure, its key and alt text,
    and a note naming its runs and the runs left out."""
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("error", run=2), SimTrial("correct", run=3)],
                                 session_datetime=START + dt.timedelta(days=40))
    task = view.for_task("sim_task", runs=[1, 3])
    sessions = [_past_session("a", START, numbers=[_correct(0.5)]),
                _past_session("b", START + dt.timedelta(days=1), numbers=[_correct(0.6)])]
    result = _history(sessions, this=[_correct(0.7)], task=task, side=True)
    rows = result.tables["series"].rows()
    assert [(row["identifier"], row["partial"]) for row in rows] == [
        ("a", False), ("b", False), (view.identity.identifier, True)]
    assert result.metrics["n_sessions"] == 3
    assert ("this session is partial: a side report of the task's runs 1, 3, runs 2 left out, its past read from "
            "the live tree; it is shown here, and no later history shows it") in result.notes
    figure = result.figures[0]
    assert "as an open magenta ring, partial (a side report of some of its runs)" in figure.alt
    assert polish_problems(figure.figure) == []
    panel = figure.figure.get_axes()[-1]
    (ring,) = [item for item in panel.collections if len(item.get_offsets()) == 1
               and tuple(np.round(item.get_edgecolor()[0][:3], 3)) == tuple(np.round(mcolors.to_rgb(MAGENTA), 3))]
    assert len(ring.get_facecolor()) == 0 or ring.get_facecolor()[0][3] == 0
    keys = [text.get_text() for legend in figure.figure.legends for text in legend.get_texts()]
    assert "This session (partial)" in keys and "This session" not in keys
    # A live report's history marks nothing.
    live = _history(sessions, this=[_correct(0.7)], task=task)
    assert [row["partial"] for row in live.tables["series"].rows()] == [False, False, False]
    assert not any(note.startswith("this session is partial") for note in live.notes)
    assert "in magenta" in live.figures[0].alt
    keys = [text.get_text() for legend in live.figures[0].figure.legends for text in legend.get_texts()]
    assert "This session" in keys and "This session (partial)" not in keys


def test_a_side_runs_history_reads_the_live_tree_and_no_later_history_shows_it(tmp_path):
    """The path, not the piece: live reports, a side report reading them, then a later live
    report, whose history holds the live sessions alone."""
    root = tmp_path
    _declare(root / "xtasks", _declaration())
    live = [_session(day) for day in (0, 1, 2)]
    for view in live:
        _run(root, view)
    partial = _session(3)
    side = runner.run(partial, xtasks_root=root / "xtasks", reports_root=root / "side", library=None,
                      provenance=runner.Provenance(), render=lambda figure: b"\x89PNG", now=NOW,
                      past_from=root / "reports", runs=[1])
    rows = _numbers(side).tables["series"]
    assert [(row["identifier"], row["partial"]) for row in rows] == [
        *((view.identity.identifier, False) for view in live), (partial.identity.identifier, True)]
    later = _run(root, _session(4))
    assert [row["identifier"] for row in _numbers(later).tables["series"]] == [
        *(view.identity.identifier for view in live), _session(4).identity.identifier]
