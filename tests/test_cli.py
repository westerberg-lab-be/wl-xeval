"""`wlxe`: its commands and exit codes (0 written or passed, 1 nothing written, 2 usage, 3 no reader
published, 4 a declaration refused)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import pytest
from _blocks import REGISTRY, declare, reset

from wl_xeval import blocks, cli, preproc, report, runner, sim
from wl_xeval.session import SessionView
from wl_xeval.sim import SimTrial


@pytest.fixture(autouse=True)
def _clean_spies():
    reset()


def _arguments(tmp_path: Path, *more: str) -> list[str]:
    return ["run", "--nwb", str(tmp_path / "file.nwb"), "--xtasks", str(tmp_path / "xtasks"), "--reports",
            str(tmp_path / "reports"), *more]


def test_run_exits_3_while_no_reader_is_published(tmp_path, capsys):
    assert cli.main(_arguments(tmp_path)) == 3
    assert "wl-preproc publishes no NWB reader yet" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


@pytest.fixture
def opened(monkeypatch, tmp_path):
    """`open_nwb` as if wl-preproc published its reader: a synthetic file of two runs, read as a
    canonical NWB file, and the file's runs as each `for_task` call asked for them."""
    view = sim.synthetic_session([SimTrial("correct"), SimTrial("error", run=2), SimTrial("correct", run=3)])
    view = dataclasses.replace(view, identity=dataclasses.replace(view.identity, source="nwb"))
    (tmp_path / "file.nwb").write_bytes(b"nwb")
    asked = []
    real = SessionView.for_task

    def for_task(self, task, runs=None, include_marked_bad=False):
        asked.append(runs)
        return real(self, task, runs=runs, include_marked_bad=include_marked_bad)

    monkeypatch.setattr(preproc, "open_nwb", lambda path: view)
    monkeypatch.setattr(SessionView, "for_task", for_task)
    return view, asked


def test_runs_option_selects_runs(tmp_path, opened, capsys):
    view, asked = opened
    assert cli.main(_arguments(tmp_path, "--runs", "1,3", "--commit", "c" * 40, "--xtasks-commit", "d" * 40)) == 0
    assert asked == [[1, 3]]
    folder = tmp_path / "reports" / "sim" / view.identity.identifier
    assert capsys.readouterr().out.strip() == str(folder)
    manifest = report.ReportManifest.model_validate_json((folder / "manifest.json").read_bytes())
    assert [(row.run_number, row.reason) for row in manifest.excluded] == [(2, "not_selected")]
    assert (manifest.wl_xeval.commit, manifest.wl_xtasks_commit) == ("c" * 40, "d" * 40)
    assert (manifest.inputs[0].role, manifest.inputs[0].path) == ("nwb", str(tmp_path / "file.nwb"))


def test_task_option_runs_one_task(tmp_path, opened, monkeypatch):
    _, asked = opened
    assert cli.main(_arguments(tmp_path, "--task", "sim_task")) == 0
    assert asked == [None]
    assert cli.main(_arguments(tmp_path, "--task", "nonesuch")) == 1


def test_a_run_reads_the_animals_past_from_the_reports_tree(tmp_path, opened, monkeypatch):
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    declare(tmp_path / "xtasks", "sim_task", "test_summary",
            extra='\n[flags]\nmin_sessions = 1\nwatch = ["test_summary.percent_correct"]\n')
    view, _ = opened
    earlier = sim.synthetic_session([SimTrial("error")], session_datetime=view.identity.session_datetime.replace(day=1))
    earlier = dataclasses.replace(earlier, identity=dataclasses.replace(earlier.identity, source="nwb"))
    (tmp_path / "earlier.nwb").write_bytes(b"nwb")
    monkeypatch.setattr(preproc, "open_nwb", lambda path: earlier if Path(path).name == "earlier.nwb" else view)
    assert cli.main(["run", "--nwb", str(tmp_path / "earlier.nwb"), *_arguments(tmp_path)[3:]]) == 0
    assert cli.main(_arguments(tmp_path)) == 0
    folder = tmp_path / "reports" / "sim" / view.identity.identifier
    written = report.TaskReport.model_validate_json((folder / "sim_task" / "report.json").read_bytes())
    assert written.flag_notes == ["test_summary.percent_correct: flat history: every past value was 0"]


def test_past_from_reads_the_live_tree_and_writes_a_side_report(tmp_path, opened, monkeypatch, capsys):
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    declare(tmp_path / "xtasks", "sim_task", "test_summary",
            extra='\n[flags]\nmin_sessions = 1\nwatch = ["test_summary.percent_correct"]\n')
    view, asked = opened
    earlier = sim.synthetic_session([SimTrial("error")], session_datetime=view.identity.session_datetime.replace(day=1))
    earlier = dataclasses.replace(earlier, identity=dataclasses.replace(earlier.identity, source="nwb"))
    (tmp_path / "earlier.nwb").write_bytes(b"nwb")
    monkeypatch.setattr(preproc, "open_nwb", lambda path: earlier if Path(path).name == "earlier.nwb" else view)
    assert cli.main(["run", "--nwb", str(tmp_path / "earlier.nwb"), *_arguments(tmp_path)[3:]]) == 0
    live = sorted(path.relative_to(tmp_path) for path in (tmp_path / "reports").rglob("*"))
    capsys.readouterr()
    side = ["run", "--nwb", str(tmp_path / "file.nwb"), "--xtasks", str(tmp_path / "xtasks"), "--reports",
            str(tmp_path / "side"), "--past-from", str(tmp_path / "reports"), "--runs", "1,3"]
    assert cli.main(side) == 0
    folder = tmp_path / "side" / "sim" / view.identity.identifier
    assert capsys.readouterr().out.strip() == str(folder)
    assert asked[-1] == [1, 3]
    assert report.ReportManifest.model_validate_json((folder / "manifest.json").read_bytes()).side is True
    written = report.TaskReport.model_validate_json((folder / "sim_task" / "report.json").read_bytes())
    assert written.flag_notes == [runner.SIDE_NOTE, "test_summary.percent_correct: flat history: every past value was 0"]
    assert sorted(path.relative_to(tmp_path) for path in (tmp_path / "reports").rglob("*")) == live
    # A live tree that does not exist, or the side tree itself, writes nothing: exit 1.
    for past_from in (tmp_path / "nowhere", tmp_path / "side"):
        assert cli.main([*side[:-3], str(past_from)]) == 1
        assert "nothing could be written" in capsys.readouterr().err
    assert not (tmp_path / "nowhere").exists()
    # `rerun` takes no --past-from.
    assert cli.main(["rerun", "--nwb", str(tmp_path / "file.nwb"), *side[3:-2]]) == 2


def test_a_run_that_cannot_write_exits_1(tmp_path, opened, monkeypatch, capsys):
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    monkeypatch.setitem(report.BOUNDS, "report.json", ("REPORT_MAX_BYTES", 10))
    assert cli.main(_arguments(tmp_path)) == 1
    assert "nothing could be written" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def _rerun(tmp_path: Path, names, *more: str) -> list[str]:
    paths = [str(tmp_path / name) for name in names]
    return ["rerun", "--nwb", *paths, "--xtasks", str(tmp_path / "xtasks"), "--reports", str(tmp_path / "reports"),
            *more]


@pytest.fixture
def three(monkeypatch, tmp_path):
    """Three files, named out of their date order, as `open_nwb` reads them, and each `run` call."""
    days = {"b.nwb": 14, "c.nwb": 2, "a.nwb": 9}
    views = {}
    for name, day in days.items():
        view = sim.synthetic_session([SimTrial("correct")], session_datetime=dt.datetime(2027, 1, day, 12,
                                                                                         tzinfo=dt.timezone.utc))
        views[name] = dataclasses.replace(view, identity=dataclasses.replace(view.identity, source="nwb"))
        (tmp_path / name).write_bytes(b"nwb")
    opened, ran = [], []
    real = runner.run

    def open_nwb(path):
        opened.append(Path(path).name)
        return views[Path(path).name]

    def run(view, **options):
        when = view.identity.session_datetime
        ran.append((when and when.day, Path(options["source_path"]).name, options["task"]))
        return real(view, **options)

    monkeypatch.setattr(preproc, "open_nwb", open_nwb)
    monkeypatch.setattr(runner, "run", run)
    return opened, ran


def test_rerun_runs_oldest_first(tmp_path, three, capsys):
    """The spec's call 5, re-run under the current declaration: one run a file, oldest first, as
    flags and history read the reports before each (wl.works' W1)."""
    opened, ran = three
    assert cli.main(_rerun(tmp_path, ["b.nwb", "c.nwb", "a.nwb"], "--commit", "c" * 40)) == 0
    assert ran == [(2, "c.nwb", None), (9, "a.nwb", None), (14, "b.nwb", None)]
    # Each file is opened once for its date, then again for its run, so no two are held at once.
    assert opened == ["b.nwb", "c.nwb", "a.nwb", "c.nwb", "a.nwb", "b.nwb"]
    printed = capsys.readouterr().out.split()
    assert [Path(line).name for line in printed] == [f"sim-sim-202701{day:02d}T120000Z" for day in (2, 9, 14)]
    for line in printed:
        manifest = report.ReportManifest.model_validate_json((Path(line) / "manifest.json").read_bytes())
        assert manifest.wl_xeval.commit == "c" * 40


def test_rerun_goes_on_past_a_file_that_fails_and_exits_1(tmp_path, three, monkeypatch, capsys):
    _, ran = three
    real = runner.run

    def run(view, **options):
        if view.identity.session_datetime.day == 9:
            raise RuntimeError("a disk fell off")
        return real(view, **options)

    monkeypatch.setattr(runner, "run", run)
    assert cli.main(_rerun(tmp_path, ["b.nwb", "c.nwb", "a.nwb"])) == 1
    out = capsys.readouterr()
    assert len(out.out.split()) == 2
    assert f"wlxe rerun: {tmp_path / 'a.nwb'}: nothing could be written" in out.err and "a disk fell off" in out.err


def test_rerun_goes_on_past_a_file_that_cannot_be_read_and_exits_1(tmp_path, three, monkeypatch, capsys):
    opened, ran = three
    reads = preproc.open_nwb

    def open_nwb(path):
        if Path(path).name == "a.nwb":
            raise OSError("not an NWB file")
        return reads(path)

    monkeypatch.setattr(preproc, "open_nwb", open_nwb)
    assert cli.main(_rerun(tmp_path, ["b.nwb", "a.nwb", "c.nwb"])) == 1
    assert [name for _, name, _ in ran] == ["c.nwb", "b.nwb"]
    err = capsys.readouterr().err
    assert f"wlxe rerun: {tmp_path / 'a.nwb'} cannot be read" in err and "not an NWB file" in err


def test_rerun_with_a_task_passes_over_files_without_it(tmp_path, three, capsys):
    _, ran = three
    assert cli.main(_rerun(tmp_path, ["b.nwb", "a.nwb"], "--task", "sim_task")) == 0
    assert ran == [(9, "a.nwb", "sim_task"), (14, "b.nwb", "sim_task")]
    assert cli.main(_rerun(tmp_path, ["b.nwb"], "--task", "other_task")) == 0
    assert f"wlxe rerun: {tmp_path / 'b.nwb'} records no task 'other_task', so it is passed over" in \
        capsys.readouterr().err


def test_rerun_exits_3_while_no_reader_is_published(tmp_path, capsys):
    assert cli.main(_rerun(tmp_path, ["a.nwb", "b.nwb"])) == 3
    assert "wl-preproc publishes no NWB reader yet" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_rerun_runs_an_undated_file_last(tmp_path, three, monkeypatch):
    opened, ran = three
    undated = sim.synthetic_session([SimTrial("correct")])
    undated = dataclasses.replace(undated, identity=dataclasses.replace(undated.identity, source="nwb",
                                                                        session_datetime=None, identifier="undated"))
    real_open = preproc.open_nwb
    monkeypatch.setattr(preproc, "open_nwb", lambda path: undated if Path(path).name == "u.nwb" else real_open(path))
    real_run = runner.run
    order = []

    def run(view, **options):
        order.append(view.identity.identifier)
        return real_run(view, **options)

    monkeypatch.setattr(runner, "run", run)
    (tmp_path / "u.nwb").write_bytes(b"nwb")
    assert cli.main(_rerun(tmp_path, ["u.nwb", "b.nwb", "c.nwb"])) == 0
    assert order[-1] == "undated" and len(order) == 3


@pytest.mark.parametrize("argv", [[], ["run"], ["run", "--nwb", "x"], ["frobnicate"], ["schemas"], ["rerun"],
                                  ["rerun", "--nwb", "--xtasks", "y", "--reports", "z"],
                                  ["run", "--nwb", "x", "--xtasks", "y", "--reports", "z", "--runs", "a,b"],
                                  ["run", "--nwb", "x", "--xtasks", "y", "--reports", "z", "--runs", "0,1"],
                                  ["run", "--nwb", "x", "--xtasks", "y", "--reports", "z", "--past-from"]])
def test_usage_errors_exit_2(argv, capsys):
    assert cli.main(argv) == 2
    assert "usage: wlxe" in capsys.readouterr().err


def test_help_exits_0(capsys):
    assert cli.main(["--help"]) == 0
    assert "usage: wlxe" in capsys.readouterr().out


def test_check_exits_4_on_a_bad_declaration_and_0_on_a_good_one(tmp_path, monkeypatch, capsys, library_path):
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    good = declare(tmp_path, "good_task", "test_summary")
    bad = declare(tmp_path, "bad_task", "test_summary", "test_nonesuch")
    assert cli.main(["check", str(good)]) == 0
    out = capsys.readouterr()
    assert out.out.startswith(f"{good}: passes (sha256:")
    assert "no --library, so citation keys are not checked" in out.err
    assert cli.main(["check", str(good), str(bad), "--library", str(library_path)]) == 4
    out = capsys.readouterr()
    assert f"{bad} is refused:" in out.out and "no block is named 'test_nonesuch'" in out.out
    assert "no --library" not in out.err
    cited = declare(tmp_path, "cited_task", "test_summary", extra=(
        '\n[[expectations]]\nid = "bar"\nmetric = "test_summary.percent_correct"\nat_least = 0.8\n'
        'basis = "[@nobody2099none]"\n'))
    assert cli.main(["check", str(cited)]) == 0
    assert cli.main(["check", str(cited), "--library", str(library_path)]) == 4
    assert "no entry 'nobody2099none' in the library" in capsys.readouterr().out
    assert cli.main(["check", str(tmp_path / "missing.toml")]) == 1


def test_schemas_export_writes_five_files(tmp_path, capsys):
    assert cli.main(["schemas", "export", str(tmp_path / "out")]) == 0
    names = ["report_manifest.json", "task_report.json", "block_numbers.json", "declaration.json", "blocks.json"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(names)
    assert capsys.readouterr().out.split() == [str(tmp_path / "out" / name) for name in names]


def test_blocks_prints_the_catalogue(monkeypatch, capsys):
    assert cli.main(["blocks"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(blocks.catalogue()))
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    assert cli.main(["blocks"]) == 0
    assert [entry["name"] for entry in json.loads(capsys.readouterr().out)["blocks"]] == sorted(REGISTRY)


def test_the_command_is_installed():
    """`pyproject.toml`'s script names `wl_xeval.cli:main`."""
    import tomllib

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert project["scripts"] == {"wlxe": "wl_xeval.cli:main"}
