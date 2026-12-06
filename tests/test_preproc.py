"""The single import point: wl-preproc is named in one module, and what it reads lands in the model."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from wl_xeval import preproc

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "sessions"
REFERENCE_MAC = FIXTURES / "reference-mac" / "sessions" / "2026-12-05_01"
REFERENCE_WH = FIXTURES / "reference-wh-dws0" / "sessions" / "2026-12-05_01"
FUZZ = sorted((FIXTURES / "fuzz").iterdir())


def _imports_of(tree: ast.AST) -> list[str]:
    """Every module an `import` or `from ... import` statement names."""
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    return names


def _import_module_calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                 or (isinstance(node.func, ast.Name) and node.func.id == "import_module"))]


def _starts_with_preproc(node: ast.AST) -> bool:
    """Whether a name is built as `PREPROC + ...`."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        node = node.left
    return isinstance(node, ast.Name) and node.id == "PREPROC"


def test_only_preproc_imports_wl_preproc():
    assert preproc.PREPROC == "wl_preproc"
    modules = sorted((ROOT / "wl_xeval").glob("*.py"))
    assert ROOT / "wl_xeval" / "preproc.py" in modules
    for path in modules:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        named = [name for name in _imports_of(tree) if name.split(".")[0] == "wl_preproc"]
        calls = _import_module_calls(tree)
        if path.name == "preproc.py":
            assert calls, "preproc.py imports wl-preproc's readers through importlib.import_module"
            assert all(call.args and _starts_with_preproc(call.args[0]) for call in calls), \
                "every import_module in preproc.py names PREPROC + ..."
            assert source.count('"wl_preproc"') == 1, "PREPROC is the one place the name is written"
        else:
            assert named == [], f"{path.name} imports {named}"
            assert calls == [], f"{path.name} calls import_module"
            assert "wl_preproc" not in source, f"{path.name} writes wl-preproc's import name"


def test_open_nwb_refuses_until_a_reader_is_published(tmp_path):
    with pytest.raises(preproc.ReaderUnpublished) as raised:
        preproc.open_nwb(tmp_path / "x.nwb")
    assert "P1" in str(raised.value)
    assert "docs/pending-wl-preproc-amendments.md" in str(raised.value)
    assert isinstance(raised.value, RuntimeError)


def test_the_reference_session_reads_as_its_rig_record_says(preproc_root):
    view = preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="reference-mac")
    rows = [json.loads(line) for line in (REFERENCE_MAC / "xcon" / "trials.jsonl").read_text().splitlines()]
    assert len(view.runs) == 1
    assert view.tasks() == ["popout_search"]
    assert len(view.trials) == 5
    counts = Counter(view.trials["rig_outcome"])
    assert counts == Counter(row["outcome"] for row in rows)
    assert counts == {"correct": 1, "abort": 3, "no_fixation": 1}
    assert list(view.trials["outcome"]) == list(view.trials["rig_outcome"])
    assert view.identity.source == "rig_record"
    assert view.identity.identifier == "reference-mac"
    assert view.identity.subject == "REFERENCE"
    assert view.identity.session_id == "2026-12-05_01"
    assert view.identity.demo is False
    assert view.identity.session_datetime.year == 2026


def test_the_reference_session_s_tables_hold_its_record(preproc_root):
    view = preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="reference-mac")
    run = view.runs.rows()[0]
    assert run["run_number"] == 1 and run["task_file"].endswith("popout_search.py")
    assert run["task_hash"].startswith("sha256:") and run["stop_kind"] == "operator"
    assert run["config"] == "standard" and run["marked_bad"] is False
    assert 0.0 <= run["start_s"] < run["stop_s"]
    assert list(view.trials["trial_id"]) == [1, 2, 3, 4, 5]
    assert set(view.trials["run_number"]) == {1}
    assert (np.diff(view.trials["start_s"]) > 0).all()
    assert (view.trials["stop_s"] > view.trials["start_s"]).all()
    assert view.blocks.rows() == [{"block_id": 1, "run_number": 1, "block_type": "Alone",
                                   "start_s": view.blocks["start_s"][0], "stop_s": view.blocks["stop_s"][0],
                                   "n_trials": 5}]
    assert set(view.trials["block_id"]) == {1} and set(view.trials["block_type"]) == {"Alone"}
    assert sorted(c[len("setting_"):] for c in view.trials.columns if c.startswith("setting_")) == [
        "array_rotation", "distractor_color", "fix_hold", "odd_color"]
    assert view.conditions["alone"]["fix_acquisition"] == 2.0
    assert "fix_hold" not in view.conditions["alone"]
    rows = [json.loads(line) for line in (REFERENCE_MAC / "xcon" / "trials.jsonl").read_text().splitlines()]
    assert list(view.trials["fluid_ml"]) == [row["fluid_ml"] for row in rows] == [0.05, 0.0, 0.0, 0.0, 0.0]
    assert set(view.trials["trial_kind"]) == {"normal"} and set(view.trials["stepped"]) == {-1}
    assert set(view.trials["shaping"]) == {"on"}
    assert view.controls is not None and len(view.controls) == len(
        (REFERENCE_MAC / "xcon" / "controls.jsonl").read_text().splitlines())
    assert [(row["kind"], row["timed_by"], row["event_code"]) for row in view.controls.rows()] == [
        ("stop", "rig_clock", -1), ("end", "code", 4129)]
    assert view.notes == ()


def test_every_fuzzed_session_reads(preproc_root):
    assert len(FUZZ) == 3
    for folder in FUZZ:
        session = folder / "task" / "2027-01-14_01"
        view = preproc.read_rig_session(session, "A", identifier=folder.name)
        lines = (session / "xcon" / "trials.jsonl").read_text().splitlines()
        assert len(view.trials) == len(lines), folder.name
        assert set(view.trials["run_number"]) <= set(view.runs["run_number"]), folder.name
        assert np.isfinite(view.trials["start_s"]).all(), folder.name
        changes = (session / "xcon" / "parameter_changes.jsonl").read_text().splitlines()
        assert len(view.parameter_changes) == len(changes), folder.name
        assert np.isfinite(view.parameter_changes["time_s"]).any(), folder.name


def test_the_go_and_onset_codes_land_in_their_trials(preproc_root):
    view = preproc.read_rig_session(REFERENCE_WH, "REFERENCE", identifier="reference-wh-dws0")
    correct = view.trials.where(view.trials["outcome"] == "correct")
    assert len(correct) == 5
    for trial in correct.rows():
        inside = view.events.where(view.events["trial_id"] == trial["trial_id"])
        go = inside.where(inside["code"] == 4139)["time_s"]
        onset = inside.where(inside["code"] == 4098)["time_s"]
        assert len(go) == 1 and len(onset) == 1, trial["trial_id"]
        assert onset[0] > go[0]
        assert trial["start_s"] <= go[0] <= trial["stop_s"]
        assert sorted(inside["code"]).count(32) == 1 and sorted(inside["code"]).count(33) == 1  # its start and end
    outside = view.events.where(view.events["trial_id"] == -1)
    # Before the first trial: two task codes; after the last: BLOCK_END, RUN_END and two task codes.
    assert list(outside["code"]) == [4128, 4135, 3, 4, 4136, 4129]
    part = view.for_task("popout_search")
    assert (part.event_time(4098) > part.event_time(4139)).all()


def test_a_folder_without_a_rig_record_is_refused(preproc_root, tmp_path):
    with pytest.raises(FileNotFoundError, match="runs.jsonl"):
        preproc.read_rig_session(tmp_path, "A", identifier="none")
