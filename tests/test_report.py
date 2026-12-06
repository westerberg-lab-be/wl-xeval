"""The report tree: strict JSON, folders replaced whole (each task's alone), byte bounds, the manifest
merged, and the exported schemas."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from wl_xeval import report
from wl_xeval.report import BlockNumbers, ExcludedRun, Input, ReportManifest, TaskEntry, WlXeval

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2027, 1, 14, 12, tzinfo=dt.timezone.utc)


def _refuse(constant):
    raise ValueError(f"not strict JSON: {constant}")


def _numbers(**more) -> BlockNumbers:
    fields = {"block": "test_summary", "block_version": 1, "metrics": {"n": 3}, "units": {"n": "trials"}} | more
    return BlockNumbers(**fields)


def test_reports_are_strict_json():
    """Review Focus 5: NaN and infinity are null, numpy scalars are plain numbers, everywhere."""
    numbers = _numbers(metrics={"a": float("nan"), "b": float("inf"), "c": np.float32(0.5), "d": np.int64(3)},
                       units={key: "count" for key in "abcd"},
                       settings={"edge": np.float64(-np.inf), "steps": np.array([1, 2])},
                       tables={"rows": [{"x": np.nan, "y": np.int32(2), "z": "text"}]})
    data = report.dump(numbers)
    read = json.loads(data, parse_constant=_refuse)
    assert [read["metrics"][key] for key in "abcd"] == [None, None, 0.5, 3]
    assert read["settings"] == {"edge": None, "steps": [1, 2]}
    assert read["tables"] == {"rows": [{"x": None, "y": 2, "z": "text"}]}
    assert read["schema"] == "wl-xeval/block_numbers/1"
    assert data.endswith(b"\n") and data.count(b"\n") == 1
    # A value set after validation is caught by `dump` too.
    late = numbers.model_copy(update={"metrics": {"a": float("nan"), "b": 1.0, "c": 1.0, "d": 1.0}})
    assert json.loads(report.dump(late), parse_constant=_refuse)["metrics"]["a"] is None


def test_plain_json_reads_through_containers():
    assert report.plain_json({"a": (np.float32(1.5), [np.inf, {"b": np.int8(4)}]), 3: dt.date(2027, 1, 2)}) == {
        "a": [1.5, [None, {"b": 4}]], "3": "2027-01-02"}


def test_numbers_carry_a_unit_for_each_metric():
    """wl.works' ask 2: a metric's unit is in numbers.json, beside the block's version."""
    data = json.loads(report.dump(_numbers()))
    assert (data["block_version"], data["metrics"], data["units"]) == (1, {"n": 3.0}, {"n": "trials"})
    with pytest.raises(ValidationError, match="each metric has one unit"):
        _numbers(units={})
    with pytest.raises(ValidationError, match="each metric has one unit"):
        _numbers(units={"n": "trials", "m": "s"})


def _tree(root: Path, subject="sim", identifier="sim-1") -> Path:
    return root / subject / identifier


def _files_under(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*"))
            if path.is_file()}


def test_a_tree_is_replaced_whole(tmp_path):
    first = {"manifest.json": b"{}\n", "a/report.json": b"1\n", "a/b/numbers.json": b"2\n"}
    second = {"manifest.json": b"{\"x\":1}\n", "c/report.json": b"3\n"}
    assert report.write_tree(tmp_path, "sim", "sim-1", first) == _tree(tmp_path)
    assert _files_under(_tree(tmp_path)) == first
    report.write_tree(tmp_path, "sim", "sim-1", second)
    assert _files_under(_tree(tmp_path)) == second
    assert sorted(path.name for path in (tmp_path / "sim").iterdir()) == ["sim-1"]


def test_a_failed_write_leaves_the_old_tree(tmp_path, monkeypatch):
    old = {"manifest.json": b"old\n", "a/report.json": b"old\n"}
    report.write_tree(tmp_path, "sim", "sim-1", old)
    real, calls = os.replace, []

    def second_fails(source, target):
        calls.append((source, target))
        if len(calls) == 2:
            raise OSError("the disk is full")
        return real(source, target)

    monkeypatch.setattr(os, "replace", second_fails)
    with pytest.raises(OSError, match="the disk is full"):
        report.write_tree(tmp_path, "sim", "sim-1", {"manifest.json": b"new\n"})
    assert _files_under(_tree(tmp_path)) == old
    assert sorted(path.name for path in (tmp_path / "sim").iterdir()) == ["sim-1"]


def test_a_task_folder_is_replaced_alone(tmp_path):
    """wl.works' ask 1: a task's folder is replaced and every other is left as it was."""
    report.write_tree(tmp_path, "sim", "sim-1", {"report.json": b"a1\n"}, task="task_a")
    report.write_tree(tmp_path, "sim", "sim-1", {"report.json": b"b1\n", "blk/numbers.json": b"n\n"}, task="task_b")
    before = (_tree(tmp_path) / "task_b" / "report.json").stat()
    folder = report.write_tree(tmp_path, "sim", "sim-1", {"report.json": b"a2\n"}, task="task_a")
    assert folder == _tree(tmp_path) / "task_a"
    assert _files_under(_tree(tmp_path)) == {"task_a/report.json": b"a2\n", "task_b/report.json": b"b1\n",
                                             "task_b/blk/numbers.json": b"n\n"}
    after = (_tree(tmp_path) / "task_b" / "report.json").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    report.write_tree(tmp_path, "sim", "sim-1", None, task="task_b")
    assert sorted(path.name for path in _tree(tmp_path).iterdir()) == ["task_a"]
    report.write_tree(tmp_path, "sim", "sim-1", None, task="task_never")  # nothing there: nothing done
    assert sorted(path.name for path in _tree(tmp_path).iterdir()) == ["task_a"]


@pytest.mark.parametrize(("name", "label"), [("manifest.json", "MANIFEST_MAX_BYTES"),
                                             ("report.json", "REPORT_MAX_BYTES"),
                                             ("blk/numbers.json", "NUMBERS_MAX_BYTES"),
                                             ("blk/figure.png", "FIGURE_MAX_BYTES")])
def test_a_file_over_its_bound_is_refused_whole_naming_the_bound(tmp_path, name, label):
    """wl.works' ask 3: a file over its bound is refused whole, never cut, and nothing of the tree
    is written; the old tree stands. At its bound exactly it is written."""
    bound = getattr(report, label)
    report.write_tree(tmp_path, "sim", "sim-1", {"report.json": b"old\n"})
    with pytest.raises(report.ReportTooLarge) as refused:
        report.write_tree(tmp_path, "sim", "sim-1", {"report.json": b"new\n", name: b"x" * (bound + 1)})
    assert str(refused.value) == f"{name} is {bound + 1} bytes, over its bound {label} ({bound} bytes)"
    assert _files_under(_tree(tmp_path)) == {"report.json": b"old\n"}
    report.write_tree(tmp_path, "sim", "sim-1", {name: b"x" * bound})
    assert len(_files_under(_tree(tmp_path))[name]) == bound


def test_the_bounds_are_the_stated_engineering_defaults():
    """The values `docs/measurements/2026-12-06-report-sizes/` sets them from, with headroom."""
    assert (report.MANIFEST_MAX_BYTES, report.REPORT_MAX_BYTES, report.NUMBERS_MAX_BYTES,
            report.FIGURE_MAX_BYTES) == (256 * 1024, 256 * 1024, 8 * 1024 * 1024, 2 * 1024 * 1024)
    assert report.BOUNDS == {"manifest.json": ("MANIFEST_MAX_BYTES", report.MANIFEST_MAX_BYTES),
                             "report.json": ("REPORT_MAX_BYTES", report.REPORT_MAX_BYTES),
                             "numbers.json": ("NUMBERS_MAX_BYTES", report.NUMBERS_MAX_BYTES),
                             ".png": ("FIGURE_MAX_BYTES", report.FIGURE_MAX_BYTES)}


def test_the_schemas_state_the_bounds():
    for model, bound in ((report.ReportManifest, report.MANIFEST_MAX_BYTES),
                         (report.TaskReport, report.REPORT_MAX_BYTES),
                         (report.BlockNumbers, report.NUMBERS_MAX_BYTES)):
        schema = model.model_json_schema()
        assert schema["x-max-bytes"] == bound
        assert f"At most {bound} bytes" in schema["description"] and "engineering default" in schema["description"]
    figure = report.TaskReport.model_json_schema()["$defs"]["FigureEntry"]
    assert figure["x-max-bytes"] == report.FIGURE_MAX_BYTES


def test_a_file_the_tree_does_not_hold_is_refused(tmp_path):
    with pytest.raises(report.ReportTooLarge, match="notes.txt: the report tree holds no file of this kind"):
        report.write_tree(tmp_path, "sim", "sim-1", {"notes.txt": b"x"})
    assert not (tmp_path / "sim").exists() or not any((tmp_path / "sim").iterdir())


@pytest.mark.parametrize("name", ["../escape.png", "/abs/report.json", "a/../report.json", ""])
def test_a_path_outside_the_tree_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="is not a path inside the tree"):
        report.write_tree(tmp_path, "sim", "sim-1", {name: b"x"})


@pytest.mark.parametrize(("what", "args"), [("subject", ("..", "sim-1", None)), ("identifier", ("sim", "a/b", None)),
                                            ("identifier", ("sim", ".hidden", None)), ("task", ("sim", "sim-1", ""))])
def test_a_name_that_cannot_be_a_folder_is_refused(tmp_path, what, args):
    subject, identifier, task = args
    with pytest.raises(ValueError, match=f"{what} .* cannot name a folder"):
        report.write_tree(tmp_path, subject, identifier, {"report.json": b"x"}, task=task)


def _manifest(tasks: list[str], *, run_at=NOW, inputs=(), excluded=(), notes=()) -> ReportManifest:
    stamp = {"run_at": run_at, "wl_xeval": WlXeval(version="0.0.1")}
    return ReportManifest(identifier="sim-1", subject="sim", session_id="2027-01-14_01", demo=False, source="sim",
                          wl_xeval=WlXeval(version="0.0.1"), created_at=run_at, inputs=list(inputs),
                          excluded=list(excluded), notes=list(notes),
                          tasks=[TaskEntry(task=task, status="no_declaration", **stamp) for task in tasks])


def _input(task, path):
    return Input(role="declaration" if task else "nwb", task=task, path=path, size=1, mtime_utc=NOW)


def test_the_manifest_merges_other_tasks_rows():
    later = NOW + dt.timedelta(days=1)
    old = _manifest(["task_a", "task_b", "task_c"], inputs=[_input(None, "old.nwb"), _input("task_a", "a-old"),
                                                            _input("task_b", "b-old")],
                    excluded=[ExcludedRun(run_number=1, task="task_a", reason="marked_bad"),
                              ExcludedRun(run_number=2, task="task_b", reason="not_selected")], notes=["old"])
    new = _manifest(["task_b", "task_d"], run_at=later, inputs=[_input(None, "new.nwb"), _input("task_b", "b-new")],
                    notes=["new"])
    merged = report.merge_manifest(old, new, {"task_b", "task_d"})
    assert [(row.task, row.run_at) for row in merged.tasks] == [("task_a", NOW), ("task_b", later), ("task_c", NOW),
                                                                ("task_d", later)]
    assert [(item.task, item.path) for item in merged.inputs] == [(None, "new.nwb"), ("task_a", "a-old"),
                                                                  ("task_b", "b-new")]
    assert [(row.task, row.run_number) for row in merged.excluded] == [("task_a", 1)]
    assert (merged.notes, merged.created_at) == (["new"], later)
    assert report.merge_manifest(None, new, {"task_b"}) is new


def test_a_manifest_is_written_whole_and_read_back(tmp_path):
    assert report.read_manifest(tmp_path, "sim", "sim-1") is None
    manifest = _manifest(["task_a"])
    path = report.write_manifest(tmp_path, "sim", "sim-1", manifest)
    assert path == _tree(tmp_path) / "manifest.json"
    assert report.read_manifest(tmp_path, "sim", "sim-1") == manifest
    assert sorted(item.name for item in _tree(tmp_path).iterdir()) == ["manifest.json"]


def test_a_manifest_over_its_bound_is_refused(tmp_path, monkeypatch):
    report.write_manifest(tmp_path, "sim", "sim-1", _manifest(["task_a"]))
    monkeypatch.setitem(report.BOUNDS, "manifest.json", ("MANIFEST_MAX_BYTES", 100))
    with pytest.raises(report.ReportTooLarge, match=r"over its bound MANIFEST_MAX_BYTES \(100 bytes\)"):
        report.write_manifest(tmp_path, "sim", "sim-1", _manifest(["task_a", "task_b"]))
    assert [row.task for row in report.read_manifest(tmp_path, "sim", "sim-1").tasks] == ["task_a"]


def test_a_failed_manifest_write_leaves_the_old_one(tmp_path, monkeypatch):
    report.write_manifest(tmp_path, "sim", "sim-1", _manifest(["task_a"]))

    def fails(source, target):
        raise OSError("the disk is full")

    monkeypatch.setattr(os, "replace", fails)
    with pytest.raises(OSError):
        report.write_manifest(tmp_path, "sim", "sim-1", _manifest(["task_b"]))
    assert [row.task for row in report.read_manifest(tmp_path, "sim", "sim-1").tasks] == ["task_a"]
    assert sorted(item.name for item in _tree(tmp_path).iterdir()) == ["manifest.json"]


def test_the_lock_is_held_while_inside(tmp_path):
    with report.locked(tmp_path, "sim", "sim-1"):
        with open(tmp_path / "sim" / ".sim-1.lock", "a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(tmp_path / "sim" / ".sim-1.lock", "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_exported_schemas_match_the_models(tmp_path):
    paths = report.export_schemas(tmp_path)
    assert [path.name for path in paths] == ["report_manifest.json", "task_report.json", "block_numbers.json",
                                             "declaration.json", "blocks.json"]
    for path in paths:
        assert path.read_bytes() == (ROOT / "docs" / "schemas" / path.name).read_bytes(), path.name
    assert json.loads((tmp_path / "task_report.json").read_text())["properties"]["schema"]["const"] == \
        "wl-xeval/task_report/1"
