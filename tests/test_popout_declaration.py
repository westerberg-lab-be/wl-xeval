"""The pop-out's own declaration, `tasks/popout_search/analysis.toml` in wl-xtasks (the plan's Task 13).

Read from the wl-xtasks checkout the conftest finds (`WLXE_XTASKS`), never from a copy here: the test
holds the file the lab will use. It loads with the library's citation check, names the blocks and
the live panels the PI chose (2026-12-06), gives each expectation the basis it was proposed with,
and runs on the three reference sessions without a block failing. The sessions are a few trials
long with no eye events, so each expectation is not evaluable, with its reason.

The expectations' bases are the builder's proposal until the PI answers (the plan's Step 5): the
two "PI's rule" rows are written as engineering until he gives his words and their date.
"""

from __future__ import annotations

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

#: Each expectation's basis kind, as proposed (the plan's Task 13 table; the 80 ms floor is not
#: cited, since the paper does not give it).
BASES = {
    "stage_bar": "pi_rule",
    "staircase_tracks": "citation",
    "popout_flat": "citation",
    "few_anticipations": "engineering",
    "fixation_holds": "engineering",
    "catches_held": "engineering",
    "rig_agrees": "engineering",
}


def _loaded(xtasks_root: Path, library_path: Path):
    return load(declaration_path(xtasks_root, TASK), library_keys=library_keys(library_path))


def test_the_popouts_declaration_loads_and_checks(xtasks_root, library_path):
    declaration = _loaded(xtasks_root, library_path).declaration
    assert declaration.task == TASK
    assert {use.name: use.when for use in declaration.blocks} == BLOCKS
    assert {item.id: parse_basis(item.basis).kind for item in declaration.expectations} == BASES
    stage_bar = next(item for item in declaration.expectations if item.id == "stage_bar")
    assert (stage_bar.at_least, stage_bar.min_n) == (0.80, 50)
    assert parse_basis(stage_bar.basis).text == "80% correct, last 50 trials"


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
