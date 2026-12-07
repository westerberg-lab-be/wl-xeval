"""The single import point: wl-preproc is named in one module, and what it reads lands in the model."""

from __future__ import annotations

import ast
import importlib
import json
import math
import shutil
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


#: wl-xpreproc's import name, and the old one its alias keeps for one release (wl-xpreproc's
#: `wl_preproc/__init__.py`, at the pin): neither is written outside `preproc.py`, and the old one
#: nowhere.
NAMES = ("wl_xpreproc", "wl_preproc")


def test_only_preproc_imports_wl_xpreproc():
    assert preproc.PREPROC == "wl_xpreproc"
    modules = sorted((ROOT / "wl_xeval").glob("*.py"))
    assert ROOT / "wl_xeval" / "preproc.py" in modules
    for path in modules:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        named = [name for name in _imports_of(tree) if name.split(".")[0] in NAMES]
        calls = _import_module_calls(tree)
        if path.name == "preproc.py":
            assert calls, "preproc.py imports wl-xpreproc's readers through importlib.import_module"
            assert all(call.args and _starts_with_preproc(call.args[0]) for call in calls), \
                "every import_module in preproc.py names PREPROC + ..."
            assert source.count('"wl_xpreproc"') == 1, "PREPROC is the one place the name is written"
            assert "wl_preproc" not in source, "preproc.py writes the old name, the alias's"
        else:
            assert named == [], f"{path.name} imports {named}"
            assert calls == [], f"{path.name} calls import_module"
            assert all(name not in source for name in NAMES), f"{path.name} writes wl-xpreproc's import name"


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


def test_the_training_records_name_their_run_and_each_change_its_kind_and_act(preproc_root):
    rigrecords = importlib.import_module(preproc.PREPROC + ".events.rigrecords")
    for folder in FUZZ:
        session = folder / "task" / "2027-01-14_01"
        view = preproc.read_rig_session(session, "A", identifier=folder.name)
        lines = (session / "xcon" / "parameter_changes.jsonl").read_text().splitlines()
        fields, _ = rigrecords.change_fields(lines)
        changes = view.parameter_changes.rows()
        assert [row["kind"] for row in changes] == [field.kind for field in fields] != [], folder.name
        assert [row["change"] for row in changes] == [json.loads(line)["change"] for line in lines], folder.name
        # wl-xcon's run index 0 is the session's run 1, as each trial's run is read.
        assert {row["run_number"] for row in changes} == set(view.trials["run_number"]) == {1}, folder.name
        assert {row["run_number"] for row in view.controls.rows()} == {1}, folder.name
    view = preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="reference-mac")
    assert [row["run_number"] for row in view.controls.rows()] == [1, 1]


def test_a_record_with_no_change_log_has_none_made(preproc_root, tmp_path):
    """wl-xcon appends `parameter_changes.jsonl` at its first row, so a session without the file
    made no change: an empty table, as wl-preproc reads it, never None (which says a source carries
    no record)."""
    view = preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="reference-mac")
    assert view.parameter_changes is not None and len(view.parameter_changes) == 0
    assert view.parameter_changes.columns == preproc.CHANGE_COLUMNS
    copy = tmp_path / "session"
    shutil.copytree(REFERENCE_MAC, copy)
    (copy / "xcon" / "controls.jsonl").unlink()
    bare = preproc.read_rig_session(copy, "REFERENCE", identifier="reference-mac")
    assert bare.controls is not None and len(bare.controls) == 0
    assert bare.controls.columns == preproc.CONTROL_COLUMNS


def test_a_record_outside_every_run_names_none(preproc_root, tmp_path):
    copy = tmp_path / "session"
    shutil.copytree(FUZZ[0] / "task" / "2027-01-14_01", copy)
    path = copy / "xcon" / "controls.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows += [{**rows[0], "run": None}, {**rows[0], "run": 7}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    changes = copy / "xcon" / "parameter_changes.jsonl"
    lines = changes.read_text().splitlines()
    changes.write_text("\n".join([*lines, json.dumps({**json.loads(lines[0]), "kind": "teleport", "run": None})]) + "\n")
    view = preproc.read_rig_session(copy, "A", identifier="fuzz")
    assert [row["run_number"] for row in view.controls.rows()] == [1, -1, -1]
    assert view.parameter_changes.rows()[-1]["run_number"] == -1
    assert view.parameter_changes.rows()[-1]["kind"] == "teleport"
    # What wl-preproc could not read of a change's line is in the view's notes.
    assert any("'teleport'" in note and "not counted as a person's act" in note for note in view.notes)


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


# ---------------------------------------------------------------------------
# The array columns (wl-xonline's ask XE2): the rig record and the NWB tables agree

ARRAY = ("target_place", "target_direction_deg", "target_eccentricity_deg", "set_size")
NULLS = dict.fromkeys(ARRAY)
POPOUT = FIXTURES / "popout-standard" / "sessions" / "2027-01-14_01"


def _nwb_rows(session_dir: Path, subject: str) -> list[dict]:
    """The four columns as the NWB path gives them: wl-preproc's own `stimuli` and
    `stimulus_objects` rows, built by its NWB writer's `stimulus_rows` from the same record, read
    by `preproc.nwb_array_columns`."""
    from wl_xpreproc.events.rigtrials import read_rig_trials
    from wl_xpreproc.nwb.stimuli import stimulus_rows

    matched = {trial.number: trial for trial in read_rig_trials(session_dir, subject).trials}
    entries, objects, _ = stimulus_rows([{"trial_id": number} for number in matched], matched)
    return preproc.nwb_array_columns(list(matched), entries, objects)


def _rig_rows(session_dir: Path, subject: str) -> list[dict]:
    view = preproc.read_rig_session(session_dir, subject, identifier="x")
    return [{name: row[name] for name in ARRAY} for row in view.trials.rows()]


def _place(direction: float, eccentricity: float = 8.0, drawn: object = True, **more) -> dict:
    """One object of an array as wl-xcon's record writes it, `drawn` left out when `...`."""
    entry = {"direction": direction, "eccentricity": eccentricity,
             "x": eccentricity * math.cos(math.radians(direction)),
             "y": eccentricity * math.sin(math.radians(direction)), "size_deg": 1.0, "window_deg": 1.5, **more}
    if drawn is not ...:
        entry["drawn"] = drawn
    return entry


def _array(objects, target=0, **more) -> dict:
    return {"name": "search", "kind": "show", "frame": 503, "off": None, "changed": None, "drawn": True,
            "unresolved": None, "x": 0.0, "y": 0.0, "eccentricity": 0.0, "direction": None, "found_by": "look",
            "odd_place": None, "target": target, "objects": objects, **more}


def _session_with(tmp_path: Path, stimuli: list) -> Path:
    """reference-mac, copied, its five trial lines' `stimuli` replaced by `stimuli`, one a line."""
    copy = tmp_path / "session"
    shutil.copytree(REFERENCE_MAC, copy)
    path = copy / "xcon" / "trials.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line, entries in zip(lines, stimuli, strict=True):
        line["stimuli"] = entries
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return copy


def test_the_trials_carry_the_array_columns(preproc_root):
    view = preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="reference-mac")
    lines = [json.loads(line) for line in (REFERENCE_MAC / "xcon" / "trials.jsonl").read_text().splitlines()]
    assert list(view.trials["trial_number"]) == [line["trial_number"] for line in lines] == [1, 2, 3, 4, 5]
    for row, line in zip(view.trials.rows(), lines, strict=True):
        arrays = [entry for entry in line["stimuli"] if entry["kind"] == "show" and entry.get("objects")]
        if not arrays:
            assert {name: row[name] for name in ARRAY} == NULLS
            continue
        (array,) = arrays
        target = array["objects"][array["target"]]
        assert (row["target_place"], row["target_direction_deg"], row["target_eccentricity_deg"],
                row["set_size"]) == (array["target"], target["direction"], target["eccentricity"], 1)
    assert [row["target_place"] for row in view.trials.rows()] == [0, None, 0, 0, 0]


def test_the_rig_record_and_the_nwb_tables_agree_on_every_fixture(preproc_root):
    sessions = [(REFERENCE_MAC, "REFERENCE"), (REFERENCE_WH, "REFERENCE"), (POPOUT, "REFERENCE"),
                *((folder / "task" / "2027-01-14_01", "A") for folder in FUZZ)]
    for session, subject in sessions:
        rig = _rig_rows(session, subject)
        assert rig == _nwb_rows(session, subject), session
        assert len(rig) == len((session / "xcon" / "trials.jsonl").read_text().splitlines())
    assert all(row == NULLS for row in _rig_rows(FUZZ[0] / "task" / "2027-01-14_01", "A"))


def test_empty_places_catch_trials_and_unresolved_positions(tmp_path, preproc_root):
    """Places left empty are not counted in `set_size`; a catch trial has no target; an array whose
    positions could not be resolved, or an object whose look is unknown, gives nulls, never a guess.
    Both paths say the same of each."""
    session = _session_with(tmp_path, [
        [_array([_place(10.0), _place(130.0, drawn=False), _place(250.0, eccentricity=6.0)], target=2)],
        [_array([{"direction": None, "eccentricity": 0.0, "x": 0.0, "y": 0.0, "drawn": True}], target=0)],
        [_array([_place(10.0), _place(130.0)], target=None, found_by="none", odd_place=1)],
        [_array(None, target=None, unresolved="its objects could not be placed (no ring_radius)")],
        [_array([_place(10.0), _place(130.0, drawn=None)], target=0)],
    ])
    rig = _rig_rows(session, "REFERENCE")
    assert rig == [
        {"target_place": 2, "target_direction_deg": 250.0, "target_eccentricity_deg": 6.0, "set_size": 2},
        {"target_place": 0, "target_direction_deg": None, "target_eccentricity_deg": 0.0, "set_size": 1},
        {"target_place": None, "target_direction_deg": None, "target_eccentricity_deg": None, "set_size": 2},
        NULLS,
        {"target_place": 0, "target_direction_deg": 10.0, "target_eccentricity_deg": 8.0, "set_size": None}]
    assert rig == _nwb_rows(session, "REFERENCE")


def test_two_arrays_a_per_eye_array_and_a_record_before_empty_places(tmp_path, preproc_root):
    """Two arrays in one trial name no one target, so the columns are null; a per-eye array has no
    places of its own, so they are null; an update is not an array put up; an entry with no places
    is no array; a record written before places could be left empty (no object says `drawn`)
    counts every place."""
    per_eye = _array(None, target=0, x=None, y=None, eccentricity=None,
                     left={"x": -0.1, "y": 0.0, "eccentricity": 0.1, "direction": 180.0,
                           "objects": [_place(10.0, drawn=...)]},
                     right={"x": 0.1, "y": 0.0, "eccentricity": 0.1, "direction": 0.0,
                            "objects": [_place(10.0, drawn=...)]})
    session = _session_with(tmp_path, [
        [_array([_place(10.0, drawn=...)]), _array([_place(40.0, drawn=...), _place(220.0, drawn=...)])],
        [per_eye],
        [_array([_place(10.0, drawn=...), _place(130.0, drawn=...), _place(250.0, drawn=...)], target=1)],
        [_array([_place(10.0, drawn=...)]) | {"kind": "update", "changed": ["looks"]}],
        [_array([]), _array([_place(300.0, drawn=...)])],
    ])
    rig = _rig_rows(session, "REFERENCE")
    assert rig == [
        NULLS, NULLS,
        {"target_place": 1, "target_direction_deg": 130.0, "target_eccentricity_deg": 8.0, "set_size": 3},
        NULLS,
        {"target_place": 0, "target_direction_deg": 300.0, "target_eccentricity_deg": 8.0, "set_size": 1}]
    assert rig == _nwb_rows(session, "REFERENCE")


def test_a_target_outside_its_array_is_null():
    entries = [{"trial_id": 1, "entry": 0, "kind": "show", "target": 3}]
    objects = [{"trial_id": 1, "entry": 0, "eye": "", "object": 0, "eccentricity_deg": 8.0, "polar_deg": 10.0}]
    assert preproc.nwb_array_columns([1, 2], entries, objects) == [
        {"target_place": None, "target_direction_deg": None, "target_eccentricity_deg": None, "set_size": 1},
        NULLS]


def test_a_target_index_the_array_does_not_hold_names_no_place():
    from wl_xeval.session import array_columns

    places = [(10.0, 8.0, True), (130.0, 8.0, True)]
    for target in (-1, 2, None):
        assert array_columns(target, places, True) == {
            "target_place": None, "target_direction_deg": None, "target_eccentricity_deg": None, "set_size": 2}
    assert array_columns(1, places, True)["target_direction_deg"] == 130.0


def test_a_trial_a_live_change_eased_is_marked(preproc_root):
    """`eased` is 1 where the trial's line names a setting a person's live change eased, else 0: the
    stage bar leaves such a trial out, as the rig's bar to move up does (wl-xcon's C3)."""
    (folder,) = [folder for folder in FUZZ if folder.name == "c3fuzzblfo8er8"]
    session = folder / "task" / "2027-01-14_01"
    rows = [json.loads(line) for line in (session / "xcon" / "trials.jsonl").read_text().splitlines()]
    view = preproc.read_rig_session(session, "A", identifier="fuzzed")
    assert list(view.trials["eased"]) == [int(bool(row.get("eased"))) for row in rows]
    assert Counter(view.trials["eased"]) == {0: 54, 1: 24}
    assert set(preproc.read_rig_session(REFERENCE_MAC, "REFERENCE", identifier="mac").trials["eased"]) == {0}
