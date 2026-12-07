"""What wl-xpreproc's behaviour job relies on from `wlxe`, pinned so that a change fails here loudly.

The consumer is wl-xpreproc's P3, the behaviour job (accepted 2026-12-07; its design
`docs/superpowers/specs/2026-12-07-behaviour-job-design.md` on its branch `spec/behaviour-job`,
§5.3 to §6 and §10). It runs, per canonical file,

    wlxe run --nwb FILE --xtasks CHECKOUT --reports TREE [--task NAME --runs N,M]
             --commit SHA --xtasks-commit SHA --library BIB

and reads: exit 3 as `ReaderUnpublished`; the commits and the library it passes; each file's bound,
`x-max-bytes`, from the exported schemas; `manifest.json`'s per-task status rows; and the
identifier's lock, which it takes again after `wlxe` exits to copy the tree. **Changing any of these
is an ask of wl-xpreproc**, never a change made here alone: each test names P3 as its consumer.

Every run here goes through `cli.main`, the command they run, on a synthetic file read as if
wl-xpreproc published its NWB reader (`preproc.open_nwb` patched), and the files are read as the
raw JSON they read, not through this package's models.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import threading
from pathlib import Path

import pytest
from _blocks import REGISTRY, declare, reset

from wl_xeval import blocks, cli, preproc, report, runner
from wl_xeval.sim import SimTrial, synthetic_session
from wl_xeval.table import Table

SUBJECT = "sim"
COMMIT, XTASKS_COMMIT = "c" * 40, "d" * 40
#: The task statuses a manifest row can carry, as wl-xpreproc maps them (its design §5.4):
#: `analyzed` is its `ok`, the other three its `not_analysed`, carrying the row's status and reason.
STATUSES = {"analyzed", "no_declaration", "declaration_refused", "no_trials"}


@pytest.fixture(autouse=True)
def _clean_spies():
    reset()


@pytest.fixture
def file(monkeypatch, tmp_path):
    """A canonical file of four runs, each its own task, read as if wl-xpreproc published its reader,
    with the test blocks registered. The view."""
    view = synthetic_session([SimTrial("correct"), SimTrial("error", run=2), SimTrial("correct", run=3),
                              SimTrial("correct", run=4)])
    rows = view.runs.rows()
    for row, task in zip(rows, ("sim_task", "undeclared_task", "refused_task", "empty_task"), strict=True):
        row["task"] = task
    view = dataclasses.replace(view, runs=Table.from_rows(rows),
                               identity=dataclasses.replace(view.identity, source="nwb"))
    (tmp_path / "file.nwb").write_bytes(b"nwb")
    monkeypatch.setattr(preproc, "open_nwb", lambda path: view)
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    declare(tmp_path / "xtasks", "sim_task", "test_summary")
    declare(tmp_path / "xtasks", "refused_task", "test_nonesuch")
    declare(tmp_path / "xtasks", "empty_task", "test_summary")
    return view


def _argv(tmp_path: Path, *more: str, reports: str = "reports") -> list[str]:
    return ["run", "--nwb", str(tmp_path / "file.nwb"), "--xtasks", str(tmp_path / "xtasks"),
            "--reports", str(tmp_path / reports), *more]


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_bytes())


def _rows(folder: Path) -> dict[str, dict]:
    return {row["task"]: row for row in _manifest(folder)["tasks"]}


# Consumer: wl-xpreproc's P3. Its job maps exit 3 to an error naming P1 ("wl-xeval cannot read this
# file: wl-xpreproc publishes no NWB reader yet"), and any other non-zero exit to an error with
# stderr's tail. So 3 means ReaderUnpublished and nothing else, and nothing is written with it.
def test_exit_3_is_reader_unpublished_and_nothing_else(tmp_path, monkeypatch, capsys):
    def unpublished(path):
        raise preproc.ReaderUnpublished("no reader for this")

    monkeypatch.setattr(preproc, "open_nwb", unpublished)
    assert cli.main(_argv(tmp_path)) == 3
    assert cli.main(["rerun", *_argv(tmp_path)[1:]]) == 3
    assert "no reader for this" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()

    # A file read whose report cannot be written is 1, and a usage error 2: never 3.
    monkeypatch.setattr(preproc, "open_nwb", lambda path: synthetic_session([SimTrial("correct")]))

    def cannot(*args, **kwargs):
        raise RuntimeError("nothing could be written")

    monkeypatch.setattr(runner, "run", cannot)
    assert cli.main(_argv(tmp_path)) == 1
    assert cli.main(["rerun", *_argv(tmp_path)[1:]]) == 1
    assert cli.main(_argv(tmp_path, "--runs", "x")) == 2


# Consumer: wl-xpreproc's P3. It passes the commits it fetched (§5.2), so a result says which code made
# it, and wl-xcon's library.bib, so a report's citation keys are checked; it reads them back from the
# manifest it freezes.
def test_commit_xtasks_commit_and_library_are_taken_and_recorded(tmp_path, file, library_path):
    assert cli.main(_argv(tmp_path, "--task", "sim_task", "--commit", COMMIT, "--xtasks-commit", XTASKS_COMMIT,
                          "--library", str(library_path))) == 0
    folder = tmp_path / "reports" / SUBJECT / file.identity.identifier
    manifest = _manifest(folder)
    assert (manifest["wl_xeval"]["commit"], manifest["wl_xtasks_commit"]) == (COMMIT, XTASKS_COMMIT)
    row = _rows(folder)["sim_task"]
    assert (row["wl_xeval"]["commit"], row["wl_xtasks_commit"], row["notes"]) == (COMMIT, XTASKS_COMMIT, [])
    # The library is read: a key it lacks refuses the declaration, which without it passes, saying so.
    declare(tmp_path / "xtasks", "sim_task", "test_summary", extra=(
        '\n[[expectations]]\nid = "bar"\nmetric = "test_summary.percent_correct"\nat_least = 0.5\n'
        'basis = "[@nobody2099none]"\n'))
    assert cli.main(_argv(tmp_path, "--task", "sim_task", "--library", str(library_path))) == 0
    assert _rows(folder)["sim_task"]["status"] == "declaration_refused"
    assert cli.main(_argv(tmp_path, "--task", "sim_task")) == 0
    row = _rows(folder)["sim_task"]
    assert (row["status"], row["notes"]) == (
        "analyzed", ["no library was given, so the declaration's citation keys were not checked"])
    assert (row["wl_xeval"]["commit"], row["wl_xtasks_commit"]) == (None, None)


# Consumer: wl-xpreproc's P3. It refuses to copy a file over "the `x-max-bytes` of its schema in the
# wl-xeval commit that ran it" (§6), read from `wlxe schemas export`. Each bound is stated there, and
# is the one the writer holds the file to.
def test_the_exported_schemas_state_each_files_bound(tmp_path):
    assert cli.main(["schemas", "export", str(tmp_path / "schemas")]) == 0

    def schema(name: str) -> dict:
        return json.loads((tmp_path / "schemas" / name).read_text(encoding="utf-8"))

    stated = {"manifest.json": schema("report_manifest.json")["x-max-bytes"],
              "report.json": schema("task_report.json")["x-max-bytes"],
              "numbers.json": schema("block_numbers.json")["x-max-bytes"],
              ".png": schema("task_report.json")["$defs"]["FigureEntry"]["x-max-bytes"]}
    assert stated == {kind: bound for kind, (_, bound) in report.BOUNDS.items()}
    assert all(type(bound) is int and bound > 0 for bound in stated.values())
    for kind, bound in stated.items():
        name = f"sim_task/test_draw/a{kind}" if kind == ".png" else kind
        assert report.bound_problem(name, b"x" * bound) is None
        assert report.bound_problem(name, b"x" * (bound + 1)) is not None
    # The committed schemas, which wl.works and wl-xpreproc build against, say the same.
    committed = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    for name in ("report_manifest.json", "task_report.json", "block_numbers.json"):
        assert json.loads((committed / name).read_text(encoding="utf-8")) == schema(name), name


# Consumer: wl-xpreproc's P3. On exit 0 it gives one result per task the job covers, read from the
# manifest row for it (§5.4): `ok` where wl-xeval wrote the task's folder, `not_analysed` where it
# wrote none (no_declaration, declaration_refused, no_trials), carrying the row's status and reason.
def test_each_task_has_a_status_row_and_only_an_analyzed_one_a_folder(tmp_path, file):
    assert cli.main(_argv(tmp_path, "--runs", "1,2,3")) == 0
    folder = tmp_path / "reports" / SUBJECT / file.identity.identifier
    rows = _rows(folder)
    assert {task: row["status"] for task, row in rows.items()} == {
        "sim_task": "analyzed", "undeclared_task": "no_declaration", "refused_task": "declaration_refused",
        "empty_task": "no_trials"}
    assert rows["sim_task"]["report"] == "sim_task/report.json"
    assert (folder / "sim_task" / "report.json").is_file()
    for task in ("undeclared_task", "refused_task", "empty_task"):
        assert rows[task]["report"] is None and rows[task]["reason"], task
        assert not (folder / task).exists(), task
    assert rows["refused_task"]["lines"]
    # A job of one task replaces that task's row alone, and keeps the others.
    declare(tmp_path / "xtasks", "undeclared_task", "test_summary")
    assert cli.main(_argv(tmp_path, "--task", "undeclared_task")) == 0
    rows = _rows(folder)
    assert (rows["undeclared_task"]["status"], rows["refused_task"]["status"]) == ("analyzed", "declaration_refused")
    # No status but the four is written, as the schema says.
    assert cli.main(["schemas", "export", str(tmp_path / "schemas")]) == 0
    exported = json.loads((tmp_path / "schemas" / "report_manifest.json").read_text(encoding="utf-8"))
    assert set(exported["$defs"]["TaskEntry"]["properties"]["status"]["enum"]) == STATUSES


def _lock(root: Path, identifier: str) -> Path:
    return root / SUBJECT / f".{identifier}.lock"


def _free(path: Path, mode: int = fcntl.LOCK_EX) -> bool:
    """Whether the lock at `path` can be taken now in `mode`, from a file description of our own."""
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


# Consumer: wl-xpreproc's P3. It copies a run's tree under wl-xeval's identifier lock (`report.locked`,
# an exclusive flock on `<subject>/.<identifier>.lock`), taken after `wlxe` has exited and released it
# (§6), so no hand-run `wlxe` replaces the tree mid-copy. So: that file, exclusive while the tree is
# written, released when the run ends, and a run waits for it while another holds it.
def test_the_identifier_lock(tmp_path, file, monkeypatch):
    lock = _lock(tmp_path / "reports", file.identity.identifier)
    held_while_writing = []
    write_tree, write_manifest = report.write_tree, report.write_manifest

    def probe(write):
        def wrapped(*args, **kwargs):
            # Not even shared: the run holds it exclusive.
            held_while_writing.append(not _free(lock, fcntl.LOCK_SH))
            return write(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(runner, "write_tree", probe(write_tree))
    monkeypatch.setattr(runner, "write_manifest", probe(write_manifest))
    assert cli.main(_argv(tmp_path, "--task", "sim_task")) == 0
    assert held_while_writing == [True, True]
    assert lock.is_file() and _free(lock)

    # Held elsewhere, the run waits for it, and writes once it is let go.
    manifest = tmp_path / "reports" / SUBJECT / file.identity.identifier / "manifest.json"
    manifest.unlink()
    results = []
    with open(lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            worker = threading.Thread(target=lambda: results.append(cli.main(_argv(tmp_path, "--task", "sim_task"))))
            worker.start()
            worker.join(timeout=1.0)
            assert worker.is_alive() and not manifest.exists()
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    worker.join(timeout=60.0)
    assert results == [0] and manifest.is_file() and _free(lock)


# Consumer: wl-xpreproc's P3. A request covering only some of a task's runs is written to a side tree
# (§5.3, the PI's ruling) with `--past-from` the live tree. The lock is taken in the side tree alone:
# nothing is made in the live tree, and a run never waits on the live tree's lock, so wl-xpreproc
# holding it cannot deadlock with a side run.
def test_a_side_run_takes_the_lock_in_the_side_tree_alone(tmp_path, file):
    live = tmp_path / "reports"
    (live / SUBJECT).mkdir(parents=True)
    live_lock = _lock(live, file.identity.identifier)
    results = []
    with open(live_lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            worker = threading.Thread(target=lambda: results.append(cli.main(
                _argv(tmp_path, "--task", "sim_task", "--runs", "1", "--past-from", str(live), reports="side"))))
            worker.start()
            worker.join(timeout=60.0)
            assert not worker.is_alive() and results == [0]
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    assert sorted(path.relative_to(live).as_posix() for path in live.rglob("*")) == [
        SUBJECT, f"{SUBJECT}/.{file.identity.identifier}.lock"]
    side_lock = _lock(tmp_path / "side", file.identity.identifier)
    assert side_lock.is_file() and _free(side_lock)
    assert _manifest(tmp_path / "side" / SUBJECT / file.identity.identifier)["side"] is True
