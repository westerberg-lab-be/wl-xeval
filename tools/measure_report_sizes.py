"""Measure the sizes the report tree's bounds are set from (`wl_xeval/report.py`'s `BOUNDS`).

    .venv/bin/python tools/measure_report_sizes.py --preproc ../wl-preproc-worktrees/main-aa743b5 OUT.json

No block exists yet (T4), so each file is measured in the shape the plan gives the largest of its
kind, filled from the fixture sessions where they have the values, and written by `report.dump`:

- **numbers.json**: per trial, `reaction_times`' `per_trial` table (the plan's Task 8: trial_id,
  its `by` keys set_size, block_type and odd_color, go_s, offline_rt_s, rig_rt_s, difference_s,
  disagreement), its block types and conditions read from each fixture session, its times full
  double precision; and, as a wider shape, every column of the session's own trials table. Each is
  reported as bytes per trial, so the bound is per trial times the trials of a long session.
- **report.json**: a task report with `BLOCKS_IN_REPORT` blocks of three figures each, every block
  failed with a reason at the runner's cut (`runner.REASON_CHARS`), `EXPECTATIONS` expectations
  with long bases and notes, and `FLAGS` flags each comparing `WINDOW` sessions.
- **manifest.json**: `TASKS` tasks, each refused with `LINES` lines and noted, `PAST_REPORTS`
  past reports as inputs (T6 lists those it reads), and `NOTES` reader notes.
- **figure PNG**: a figure the size of a page column with `TRIALS` points and a line per group,
  drawn by matplotlib's Agg at each of `DPIS` (T5's `render_png` is not written yet).

The counts below are the shapes' assumptions, not the lab's measured sessions: they are chosen
large, and the bounds add headroom over what they give.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "sessions"

TRIALS = 5_000
BLOCKS_IN_REPORT = 12
EXPECTATIONS = 30
FLAGS = 30
WINDOW = 10
TASKS = 6
LINES = 30
PAST_REPORTS = 60
NOTES = 20
DPIS = (150, 300)


def _sessions(preproc_root: Path):
    sys.path.insert(0, str(preproc_root))
    from wl_xeval import preproc

    found = []
    for folder in sorted(FIXTURES.rglob("xcon")):
        session = folder.parent
        subject = "A" if "fuzz" in session.parts else "REFERENCE"  # as tests/test_preproc.py reads them
        found.append((str(session.relative_to(FIXTURES)), preproc.read_rig_session(session, subject,
                                                                                   identifier="measure")))
    return found


def _numbers(rows: list[dict]):
    from wl_xeval.report import BlockNumbers, dump

    data = dump(BlockNumbers(block="reaction_times", block_version=1, settings={}, metrics={"median_rt_s": 0.2},
                             units={"median_rt_s": "s"}, tables={"per_trial": rows}))
    empty = dump(BlockNumbers(block="reaction_times", block_version=1, settings={}, metrics={"median_rt_s": 0.2},
                              units={"median_rt_s": "s"}, tables={"per_trial": []}))
    return (len(data) - len(empty)) / max(len(rows), 1)


def measure_numbers(sessions) -> dict:
    rng = random.Random(0)
    out = {}
    for name, view in sessions:
        trials = view.trials.rows()
        if not trials:
            continue
        per_trial = []
        for trial in trials:
            go = rng.uniform(0.3, 1.2)
            offline, rig = rng.uniform(0.12, 0.45), rng.uniform(0.12, 0.45)
            per_trial.append({"trial_id": trial["trial_id"], "set_size": rng.choice((4, 8, 12)),
                              "block_type": trial["block_type"], "odd_color": "#C9187B",
                              "go_s": trial["start_s"] if trial["start_s"] is not None else go,
                              "offline_rt_s": offline, "rig_rt_s": rig, "difference_s": offline - rig,
                              "disagreement": "offline_only"})
        out[name] = {"trials": len(trials), "per_trial_bytes_per_trial": round(_numbers(per_trial), 1),
                     "trials_table_bytes_per_trial": round(_numbers(trials), 1)}
    return out


def measure_report() -> int:
    from wl_xeval.report import (BasisModel, BlockEntry, DeclarationRef, ExpectationResult, FigureEntry,
                                 FlagResult, TaskReport, dump)
    from wl_xeval.runner import REASON_CHARS

    blocks = [BlockEntry(name=f"block_number_{index:02d}", version=1, status="failed", reason="x" * REASON_CHARS,
                         numbers=f"block_number_{index:02d}/numbers.json",
                         figures=[FigureEntry(name=f"figure_{k}", title="A figure's title, a line long " * 2,
                                              alt="What the figure shows, in a sentence or two. " * 4,
                                              file=f"block_number_{index:02d}/figure_{k}.png") for k in range(3)])
              for index in range(BLOCKS_IN_REPORT)]
    expectations = [ExpectationResult(id=f"expectation_{index:02d}", metric="behavior_summary.percent_correct_last_n",
                                      value=0.8123456789012345, n=50, at_least=0.8, at_most=None,
                                      result="not_evaluable", reason="49 trials, needs 50",
                                      basis=BasisModel(kind="pi_rule", date=dt.date(2026, 11, 7), text="w" * 300),
                                      note="n" * 300) for index in range(EXPECTATIONS)]
    flags = [FlagResult(metric="behavior_summary.percent_correct", value=0.31234567890123, median=0.81234567890123,
                        scale=0.0741300000000001, z=-6.745123456789, threshold=3.0, window=WINDOW, n_past=WINDOW,
                        direction="below",
                        compared=[f"sub-ABCDEFGH_ses-2027-01-{day:02d}T09-00-00_act-123456" for day in range(WINDOW)])
             for _ in range(FLAGS)]
    report = TaskReport(task="popout_search", task_hashes=["sha256:" + "a" * 64] * 3, runs=list(range(1, 21)),
                        declaration=DeclarationRef(path="tasks/popout_search/analysis.toml",
                                                   version="sha256:" + "b" * 64),
                        blocks=blocks, expectations=expectations, flags=flags,
                        flag_notes=["4 past sessions, needs 5"] * FLAGS)
    return len(dump(report))


def measure_manifest() -> int:
    from wl_xeval.report import ExcludedRun, Input, ReportManifest, TaskEntry, WlXeval, dump

    now = dt.datetime(2027, 1, 14, 12, tzinfo=dt.timezone.utc)
    stamp = {"run_at": now, "wl_xeval": WlXeval(version="0.0.1", commit="c" * 40), "wl_xtasks_commit": "d" * 40}
    tasks = [TaskEntry(task=f"task_number_{index}", status="declaration_refused", reason="r" * 120,
                       lines=["l" * 160] * LINES, notes=["no library was given, so the declaration's citation keys "
                                                         "were not checked"], **stamp) for index in range(TASKS)]
    inputs = [Input(role="nwb", path="/" + "p" * 200, size=10**11, mtime_utc=now)]
    inputs += [Input(role="declaration", task=f"task_number_{index}", path="tasks/task_number_x/analysis.toml",
                     size=4000, mtime_utc=now, sha256="e" * 64) for index in range(TASKS)]
    inputs += [Input(role="past_report", task="task_number_0",
                     path="ABCDEFGH/" + "i" * 60 + "/task_number_0/report.json",
                     size=40000, mtime_utc=now, sha256="f" * 64) for _ in range(PAST_REPORTS)]
    manifest = ReportManifest(identifier="i" * 60, subject="abcdefgh", session_id="2027-01-14_01",
                              session_datetime=now, demo=False, source="nwb", inputs=inputs,
                              wl_xeval=stamp["wl_xeval"], wl_xtasks_commit="d" * 40, created_at=now, tasks=tasks,
                              excluded=[ExcludedRun(run_number=k, task="task_number_0", reason="not_selected")
                                        for k in range(40)], notes=["n" * 200] * NOTES)
    return len(dump(manifest))


def measure_figure() -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    from matplotlib.figure import Figure

    rng = np.random.default_rng(0)
    out = {}
    for dpi in DPIS:
        figure = Figure(figsize=(6.5, 4.5), dpi=dpi)
        axes = figure.subplots(1, 2)
        x, y = rng.uniform(0.1, 0.5, TRIALS), rng.uniform(0.1, 0.5, TRIALS)
        axes[0].scatter(x, y, s=4, color="#030711")
        for group in range(6):
            values = np.sort(rng.normal(0.25 + 0.02 * group, 0.05, TRIALS // 6))
            axes[1].plot(values, np.linspace(0, 1, len(values)))
        for ax in axes:
            ax.set_xlabel("offline reaction time (s)")
            ax.set_ylabel("rig reaction time (s)")
            ax.set_title("A title of some length")
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        out[str(dpi)] = len(buffer.getvalue())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preproc", type=Path, required=True, help="a wl-preproc checkout at wl.yaml's pin")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    sessions = _sessions(args.preproc)
    numbers = measure_numbers(sessions)
    widest = max(max(item["per_trial_bytes_per_trial"], item["trials_table_bytes_per_trial"])
                 for item in numbers.values())
    result = {
        "assumptions": {"TRIALS": TRIALS, "BLOCKS_IN_REPORT": BLOCKS_IN_REPORT, "EXPECTATIONS": EXPECTATIONS,
                        "FLAGS": FLAGS, "WINDOW": WINDOW, "TASKS": TASKS, "LINES": LINES,
                        "PAST_REPORTS": PAST_REPORTS, "NOTES": NOTES},
        "numbers_json": {"by_session": numbers, "widest_bytes_per_trial": widest,
                         "widest_at_TRIALS_bytes": round(widest * TRIALS)},
        "report_json_bytes": measure_report(),
        "manifest_json_bytes": measure_manifest(),
        "figure_png_bytes_by_dpi": measure_figure(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
