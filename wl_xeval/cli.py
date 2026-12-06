"""`wlxe`: run a file's analyses, check declarations, export the schemas, list the blocks.

    wlxe run --nwb PATH --xtasks DIR --reports DIR [--library BIB] [--runs 1,3] [--task NAME]
             [--commit SHA] [--xtasks-commit SHA]
    wlxe check DECLARATION... [--library BIB]
    wlxe schemas export DIR
    wlxe blocks

`--task` analyzes one task of the file and replaces only that task's folder (wl.works' ask 1).
`wlxe rerun` is the plan's Task 12.

Exit codes (the plan's "The run"): 0 a report was written, even with failed blocks, or every
declaration passed; 2 usage; 3 `ReaderUnpublished` (wl-preproc publishes no NWB reader yet, ask P1);
4 a declaration was refused (`check`); 1 nothing could be written.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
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
    run.add_argument("--xtasks", type=Path, required=True, help="the wl-xtasks checkout")
    run.add_argument("--reports", type=Path, required=True, help="the reports root")
    run.add_argument("--library", type=Path, help="wl-xcon's library.bib; without it no citation key is checked")
    run.add_argument("--runs", type=_runs, help="the run numbers to analyze, such as 1,3")
    run.add_argument("--task", help="analyze this task alone, replacing only its folder")
    run.add_argument("--commit", help="wl-xeval's commit, recorded in the manifest")
    run.add_argument("--xtasks-commit", help="wl-xtasks' commit, recorded in the manifest")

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
                            provenance=runner.Provenance(args.commit, args.xtasks_commit))
    except Exception:
        print("wlxe run: nothing could be written:\n" + traceback.format_exc(), file=sys.stderr)
        return 1
    print(folder)
    return 0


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
