"""The pop-out's own declaration, `tasks/popout_search/analysis.toml` in wl-xtasks (the plan's Task 13).

Read from the wl-xtasks checkout the conftest finds (`WLXE_XTASKS`), never from a copy here: the test
holds the file the lab will use. It loads with the library's citation check, names the blocks and
the live panels the PI chose (2026-12-06), gives each expectation the basis the PI approved, and
runs on the three reference sessions without a block failing. The sessions are a few trials long
with no eye events, so each expectation is not evaluable, with its reason.

**As the PI approved it on 2026-12-06** (the plan's Step 5): three expectations of the seven
proposed, the stage bar at 75% of the last 50 answers, and no staircase on Crowd's number of discs.
**And as he ruled on 2026-12-07** (the final review's I1): the stage bar counts only the current
stage's answers at its hardest step, as the rig's bar does.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from wl_xeval import preproc, runner
from wl_xeval.declaration import declaration_path, load, parse_basis
from wl_xeval.library import library_keys
from wl_xeval.report import TaskReport

FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
SESSIONS = {
    "popout-standard": FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01",
    "reference-mac": FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01",
    "reference-wh-dws0": FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01",
}
TASK = "popout_search"

#: Each block the pop-out uses, and when it runs. The live panels are the PI's (2026-12-06): the
#: outcome grid and the behavior summary live and after; reaction times cannot run live (they need
#: events, which no live source carries), so they run offline.
BLOCKS = {
    "outcome_grid": "both",
    "behavior_summary": "both",
    "reaction_times": "offline",
    "staircase": "offline",
    "session_stats": "offline",
    "eye_dynamics": "offline",
    "history": "offline",
}

#: Each expectation's basis kind, as the PI approved them (2026-12-06): he dropped staircase_tracks,
#: popout_flat, few_anticipations and fixation_holds.
BASES = {
    "stage_bar": "pi_rule",
    "catches_held": "pi_rule",
    "rig_agrees": "engineering",
}


def _loaded(xtasks_root: Path, library_path: Path):
    return load(declaration_path(xtasks_root, TASK), library_keys=library_keys(library_path))


def test_the_popouts_declaration_loads_and_checks(xtasks_root, library_path):
    declaration = _loaded(xtasks_root, library_path).declaration
    assert declaration.task == TASK
    assert {use.name: use.when for use in declaration.blocks} == BLOCKS
    assert {item.id: parse_basis(item.basis).kind for item in declaration.expectations} == BASES
    assert declaration.designed_by == ("Jake Westerberg",)
    expectations = {item.id: item for item in declaration.expectations}
    stage_bar = expectations["stage_bar"]
    # The PI, 2026-12-07: the stage bar counts the current stage's answers at its hardest step alone,
    # as the rig's bar does, so it reads the staircase block's stage bar, over its 50.
    assert (stage_bar.metric, stage_bar.at_least, stage_bar.at_most, stage_bar.min_n) == (
        "staircase.percent_correct_stage_bar", 0.75, None, 50)
    (staircase,) = [use for use in declaration.blocks if use.name == "staircase"]
    assert staircase.settings["hardest"] == {"Fade-in": {"value": 1.0, "harder": "higher"}}
    assert staircase.settings["bar_n"] == 50
    assert (parse_basis(stage_bar.basis).date, parse_basis(stage_bar.basis).text) == (
        dt.date(2026, 12, 6), "change to 75%")
    catches = expectations["catches_held"]
    assert (catches.metric, catches.at_least, catches.at_most, catches.min_n) == (
        "behavior_summary.percent_correct_reject", 0.70, None, 20)
    assert parse_basis(catches.basis).date == dt.date(2026, 12, 6)
    rig = expectations["rig_agrees"]
    assert (rig.metric, rig.at_least, rig.at_most, rig.min_n) == ("reaction_times.share_disagree", None, 0.10, 30)
    assert (declaration.flags.window, declaration.flags.threshold, declaration.flags.min_sessions) == (10, 3.0, 5)
    assert len(declaration.flags.watch) == 6


def test_no_staircase_steps_crowds_number_of_discs(xtasks_root, library_path):
    """The PI, 2026-12-06: "the staircase should not be used for crowding the array". The staircase
    block reads Fade-in's alone, and reaction times take no slope over the number of discs."""
    uses = {use.name: use for use in _loaded(xtasks_root, library_path).declaration.blocks}
    assert uses["staircase"].settings["variables"] == {"Fade-in": "distractor_fraction"}
    assert "slope_by" not in uses["reaction_times"].settings
    assert "floor_s" not in uses["reaction_times"].settings


def test_the_popouts_epochs_show_the_pupil_after_the_go(xtasks_root, library_path):
    """Task 11's finding: the pupil over time is drawn on the first epoch's code, so the first
    epoch is on the go (4139), and an epoch on the same code runs past it."""
    (use,) = [use for use in _loaded(xtasks_root, library_path).declaration.blocks if use.name == "eye_dynamics"]
    epochs = list(use.settings["epochs"].values())
    assert epochs[0]["align_code"] == 4139
    assert max(epoch["stop_s"] for epoch in epochs if epoch["align_code"] == 4139) > 0.5


@pytest.mark.parametrize("name", list(SESSIONS))
def test_the_popout_runs_on_its_reference_sessions(name, xtasks_root, library_path, tmp_path):
    view = preproc.read_rig_session(SESSIONS[name], "REFERENCE", identifier=name)
    folder = runner.run(view, xtasks_root=xtasks_root, reports_root=tmp_path / "reports", library=library_path,
                        provenance=runner.Provenance(), task=TASK)
    report = TaskReport.model_validate_json((folder / TASK / "report.json").read_bytes())
    assert [entry.name for entry in report.blocks] == list(BLOCKS)
    for entry in report.blocks:
        assert entry.status in ("ran", "skipped"), (entry.name, entry.status, entry.reason)
        if entry.status == "skipped":
            assert entry.reason, entry.name
    assert [item.id for item in report.expectations] == list(BASES)
    for item in report.expectations:
        assert item.result == "not_evaluable", (item.id, item.result, item.value, item.n)
        assert item.reason, item.id
