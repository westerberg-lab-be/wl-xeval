"""The sample report trees wl.works builds against (`docs/fixtures/reports/`, the plan's Task 14).

They are written by `tools/sample_reports.py`, never by hand. Each test here reads them: they are
current (the tool writes them again, the same), they are what the published schemas say, between
them they show every status a block, an expectation and a comparison can end in, and they carry
no host's folder and no one's name (wl-xeval is public).

**Current, file by file.** Every JSON and text file is compared byte for byte. A figure is compared
by its pixels, which is what wl.works shows: the PNG's compressed bytes are Pillow's and zlib's,
and move with their versions while the picture does not. The pixels are compared only under the
matplotlib that drew the samples (`RENDERED.json`); under another, a release may move a pixel, so
the figures' sizes are compared instead, and the test says so in its output.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest
from matplotlib import image
from test_fixtures import leaks, names

from wl_xeval.report import BlockNumbers, ReportManifest, TaskReport

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "docs" / "fixtures" / "reports"
TOOL = ROOT / "tools" / "sample_reports.py"
#: The files beside the trees, the tool's own.
BESIDE = ("README.md", "RENDERED.json")


def _files(root: Path) -> dict[str, Path]:
    return {path.relative_to(root).as_posix(): path for path in sorted(root.rglob("*")) if path.is_file()}


def _of(kind: str) -> list[Path]:
    return [path for path in _files(SAMPLES).values() if path.name == kind]


def _reports() -> list[TaskReport]:
    return [TaskReport.model_validate_json(path.read_bytes()) for path in _of("report.json")]


@pytest.fixture(scope="module")
def written(tmp_path_factory, preproc_root, library_path) -> Path:
    out = tmp_path_factory.mktemp("samples") / "reports"
    done = subprocess.run([sys.executable, str(TOOL), str(out), "--preproc", str(preproc_root),
                           "--library", str(library_path)], capture_output=True, text=True, check=False, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    return out


def test_samples_are_current(written, capsys):
    ours, theirs = _files(SAMPLES), _files(written)
    assert sorted(ours) == sorted(theirs), "regenerate: python tools/sample_reports.py (its docstring)"
    rendered = json.loads((SAMPLES / "RENDERED.json").read_text(encoding="utf-8"))
    same_renderer = rendered["matplotlib"] == matplotlib.__version__
    for name, path in ours.items():
        if path.suffix != ".png":
            assert path.read_bytes() == theirs[name].read_bytes(), f"{name} is stale; regenerate the samples"
            continue
        mine, now = image.imread(path), image.imread(theirs[name])
        assert mine.shape == now.shape, f"{name} changed size; regenerate the samples"
        if same_renderer:
            assert (mine == now).all(), f"{name} changed; regenerate the samples"
    if not same_renderer:
        with capsys.disabled():
            print(f"\nthe samples were drawn by matplotlib {rendered['matplotlib']}, this is "
                  f"{matplotlib.__version__}: their figures' sizes were compared, not their pixels")


def test_samples_validate_against_the_schemas():
    manifests, reports, numbers = _of("manifest.json"), _of("report.json"), _of("numbers.json")
    assert len(manifests) == 10 and len(reports) == 10 and len(numbers) >= 30
    for path in manifests:
        manifest = ReportManifest.model_validate_json(path.read_bytes())
        assert path.parent.name == manifest.identifier and path.parent.parent.name == manifest.subject
        for row in manifest.tasks:
            assert row.report is None or (path.parent / row.report).is_file(), row.report
    for path in reports:
        report = TaskReport.model_validate_json(path.read_bytes())
        for entry in report.blocks:
            assert entry.numbers is None or (path.parent / entry.numbers).is_file(), entry.numbers
            for figure in entry.figures:
                assert (path.parent / figure.file).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), figure.file
    for path in numbers:
        BlockNumbers.model_validate_json(path.read_bytes())


def test_the_samples_cover_each_status():
    reports = _reports()
    assert {entry.status for report in reports for entry in report.blocks} == {"ran", "skipped", "failed"}
    assert {item.result for report in reports for item in report.expectations} == {"met", "not_met",
                                                                                   "not_evaluable"}
    assert sum(len(report.flags) for report in reports) == 1
    assert any(report.flag_notes for report in reports)
    (failed,) = [entry for report in reports for entry in report.blocks if entry.status == "failed"]
    numbers = BlockNumbers.model_validate_json((SAMPLES / "A" / "fuzzed-c3fuzzblfo8er8" / "fuzzed"
                                                / failed.numbers).read_bytes())
    assert set(numbers.metrics.values()) == {None} and numbers.notes[0].startswith("Traceback")
    reasons = {entry.reason for report in reports for entry in report.blocks if entry.status == "skipped"}
    assert 'when = "online": wl-xonline runs it live, during the session' in reasons
    assert "no eye data in this file" in reasons


def test_each_manifest_says_what_it_was_read_from():
    sources = {}
    for path in _of("manifest.json"):
        manifest = ReportManifest.model_validate_json(path.read_bytes())
        sources[manifest.identifier] = manifest.source
        files = [item for item in manifest.inputs if item.task is None]
        if manifest.source == "rig_record":
            assert [item.role for item in files] == ["rig_record"]
            assert not Path(files[0].path).is_absolute()
        else:
            assert (manifest.source, files) == ("sim", [])
            assert "session" in manifest.synthetic
    assert sorted(identifier for identifier, source in sources.items() if source == "rig_record") == [
        "fuzzed-c3fuzzblfo8er8", "popout-standard", "reference-mac"]
    demos = [ReportManifest.model_validate_json(path.read_bytes()) for path in _of("manifest.json")]
    assert [manifest.identifier for manifest in demos if manifest.demo] == ["sim-sim-20270110T120000Z"]


def test_the_samples_carry_no_home_folder_and_no_name():
    people = names()
    texts = [path for path in _files(SAMPLES).values() if path.suffix in (".json", ".md")]
    assert len(texts) > 40
    found = {path.relative_to(SAMPLES).as_posix(): leaks(path, people) for path in texts}
    assert {name: lines for name, lines in found.items() if lines} == {}
    assert set(_files(SAMPLES)) >= set(BESIDE)
