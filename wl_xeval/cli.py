"""`wlxe`: run a file's analyses, check declarations, export the schemas, list the blocks.

    wlxe run --nwb PATH --xtasks DIR --reports DIR [--library BIB] [--runs 1,3] [--task NAME]
             [--commit SHA] [--xtasks-commit SHA] [--past-from DIR]
    wlxe rerun --nwb PATH... (the same options but --past-from)
    wlxe check DECLARATION... [--library BIB]
    wlxe schemas export DIR
    wlxe blocks

`--task` analyzes one task of the file and replaces only that task's folder (wl.works' ask 1).

**`--past-from DIR` writes a side report** (wl-xpreproc's ask, its P3 design 2026-12-07 §5.3): history
reads the animal's past from the live tree DIR, and the report is written under `--reports`, a side
tree. It raises no flags (the PI, 2026-12-07). Nothing is written into DIR and no lock is taken there;
the manifest says `side: true`, and a side report is never read as past (`runner`'s docstring says the
rest). wl-xpreproc runs one for
a request covering only some of a task's runs, which by the PI's ruling never enters history or flags.

**What wl-xpreproc's behaviour job relies on** (its P3; `tests/test_xpreproc_contract.py` pins
each): exit 3 for `ReaderUnpublished` and for nothing else; `--commit`, `--xtasks-commit` and
`--library`; `x-max-bytes` in the exported schemas; `manifest.json`'s per-task status rows; and the
identifier's lock (`report.locked`). Changing any of them is an ask of wl-xpreproc.

**`wlxe rerun` re-runs files under the current declarations** (the spec's call 5, the plan's Task
12): one `run` a file, **oldest first** by `session_datetime` (an undated file last, files of one
date in the order given), because flags and `history` read the reports dated before each (wl.works'
W1). Each file is opened once to read its date and again for its run, so no two files are held at
once. A file that cannot be written is said and the rest still run; with `--task`, a file not
recording the task is passed over, saying so.

Exit codes (the plan's "The run"): 0 a report was written, even with failed blocks (`rerun`: for
every file not passed over), or every declaration passed; 2 usage; 3 `ReaderUnpublished` (wl-preproc
publishes no NWB reader yet, ask P1); 4 a declaration was refused (`check`); 1 nothing could be
written (`rerun`: for one file or more).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from wl_xeval import preproc, report, runner
from wl_xeval.declaration import DeclarationError, load
from wl_xeval.library import library_keys

__all__ = ["main"]


def _runs(text: str) -> list[int]:
    """`--runs 1,3` as `[1, 3]`: whole run numbers from 1, comma-separated."""
    try:
        numbers = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not run numbers separated by commas, such as 1,3") from None
    if any(number < 1 for number in numbers):
        raise argparse.ArgumentTypeError(f"{text!r}: run numbers count from 1")
    return numbers


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wlxe", description="wl-xeval: each task's base analyses.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="analyze one canonical NWB file into the report tree")
    run.add_argument("--nwb", type=Path, required=True)
    rerun = commands.add_parser("rerun", help="re-run files under the current declarations, oldest first")
    rerun.add_argument("--nwb", type=Path, required=True, nargs="+")
    for command in (run, rerun):
        command.add_argument("--xtasks", type=Path, required=True, help="the wl-xtasks checkout")
        command.add_argument("--reports", type=Path, required=True, help="the reports root")
        command.add_argument("--library", type=Path,
                             help="wl-xcon's library.bib; without it no citation key is checked")
        command.add_argument("--runs", type=_runs, help="the run numbers to analyze, such as 1,3")
        command.add_argument("--task", help="analyze this task alone, replacing only its folder")
        command.add_argument("--commit", help="wl-xeval's commit, recorded in the manifest")
        command.add_argument("--xtasks-commit", help="wl-xtasks' commit, recorded in the manifest")
    run.add_argument("--past-from", type=Path, metavar="DIR",
                     help="read history's past from the live tree DIR, writing a side report, which raises no flags, "
                          "under --reports; nothing is written into DIR")

    check = commands.add_parser("check", help="check analysis declarations")
    check.add_argument("declarations", type=Path, nargs="+")
    check.add_argument("--library", type=Path, help="wl-xcon's library.bib; without it no citation key is checked")

    schemas = commands.add_parser("schemas", help="the report's JSON Schemas")
    schema_commands = schemas.add_subparsers(dest="schemas_command", required=True)
    export = schema_commands.add_parser("export", help="write the schemas and the block catalogue")
    export.add_argument("directory", type=Path)

    commands.add_parser("blocks", help="print the block catalogue")
    return parser


def _run(args: argparse.Namespace) -> int:
    try:
        view = preproc.open_nwb(args.nwb)
    except preproc.ReaderUnpublished as unpublished:
        print(f"wlxe run: {unpublished}", file=sys.stderr)
        return 3
    try:
        folder = runner.run(view, xtasks_root=args.xtasks, reports_root=args.reports, library=args.library,
                            runs=args.runs, task=args.task, source_path=args.nwb,
                            provenance=runner.Provenance(args.commit, args.xtasks_commit), past_from=args.past_from)
    except Exception:
        print("wlxe run: nothing could be written:\n" + traceback.format_exc(), file=sys.stderr)
        return 1
    print(folder)
    return 0


def _rerun(args: argparse.Namespace) -> int:
    dated: list[tuple[bool, datetime | None, int, Path]] = []
    failed = 0
    for order, path in enumerate(args.nwb):
        try:
            when = preproc.open_nwb(path).identity.session_datetime
        except preproc.ReaderUnpublished as unpublished:
            print(f"wlxe rerun: {unpublished}", file=sys.stderr)
            return 3
        except Exception:
            print(f"wlxe rerun: {path} cannot be read:\n" + traceback.format_exc(), file=sys.stderr)
            failed += 1
            continue
        dated.append((when is None, when, order, path))
    for _, _, _, path in sorted(dated, key=lambda item: (item[0], item[1] or datetime.min, item[2])):
        try:
            view = preproc.open_nwb(path)
            if args.task is not None and args.task not in view.tasks():
                print(f"wlxe rerun: {path} records no task {args.task!r}, so it is passed over", file=sys.stderr)
                continue
            folder = runner.run(view, xtasks_root=args.xtasks, reports_root=args.reports, library=args.library,
                                runs=args.runs, task=args.task, source_path=path,
                                provenance=runner.Provenance(args.commit, args.xtasks_commit))
        except Exception:
            print(f"wlxe rerun: {path}: nothing could be written:\n" + traceback.format_exc(), file=sys.stderr)
            failed += 1
            continue
        print(folder)
    return 1 if failed else 0


def _check(args: argparse.Namespace) -> int:
    keys = None if args.library is None else library_keys(args.library)
    if keys is None:
        print("wlxe check: no --library, so citation keys are not checked", file=sys.stderr)
    refused = unreadable = 0
    for path in args.declarations:
        try:
            loaded = load(path, library_keys=keys)
        except DeclarationError as error:
            print(error)
            refused += 1
        except OSError as error:
            print(f"{path} cannot be read: {error}")
            unreadable += 1
        else:
            print(f"{path}: passes ({loaded.version})")
    return 4 if refused else 1 if unreadable else 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    if args.command == "run":
        return _run(args)
    if args.command == "rerun":
        return _rerun(args)
    if args.command == "check":
        return _check(args)
    if args.command == "schemas":
        for path in report.export_schemas(args.directory):
            print(path)
        return 0
    from wl_xeval.blocks import catalogue

    print(json.dumps(catalogue(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
