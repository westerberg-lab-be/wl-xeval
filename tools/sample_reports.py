"""Write wl-xeval's sample report trees, the ones wl.works builds its readers against (the plan's Task 14).

    python tools/sample_reports.py OUT --preproc DIR --library BIB [--created-at ISO] [--commit SHA]
                                       [--xtasks-commit SHA]

`OUT` must be empty or absent. The committed samples are `docs/fixtures/reports/`, written by

    rm -rf docs/fixtures/reports
    python tools/sample_reports.py docs/fixtures/reports --preproc ../wl-xpreproc \\
        --library ../wl-xcon/docs/references/library.bib

with the stamps at their defaults; `tests/test_samples.py` writes them again and holds the two to
each other. `--preproc` is a wl-xpreproc checkout at the pin `wl.yaml` names, whose readers read
the rig records; `--library` is wl-xcon's `library.bib`, which the declarations' citations are
checked against (the samples do not change with it, only whether they can be written).

**What the samples are** (`SAMPLES`, in the order they are written, which matters: each run reads
the animal's past from the reports written before it):
- the pop-out (`popout_search`) on two of wl-xcon's reference sessions, `reference-mac` and
  `popout-standard` (animal `REFERENCE`, neither the other's past: `RIG_SAMPLES`), each with
  synthetic eye events (`sim.with_synthetic_eye`) and read through wl-xpreproc's readers as rig
  records, so each manifest's `source` and its input say `rig_record`, and its `synthetic` says
  `eye`;
- one of wl-xcon's fuzzed sessions (animal `A`) under a test declaration made to show each way a
  block and an expectation end: a block that ran, one skipped for its needs, one skipped as
  wl-xonline's, one made to fail (`SampleFails`, the samples' own block), and expectations met, not
  met and not evaluable, with a flag note;
- six synthetic sessions of one animal (`sim`) on one task, the sixth departing from the five
  before it, so its report holds a flag and a flag note (a flat history), and its history block
  draws six sessions. Only the sixth has synthetic eye events, so its eye blocks run and the
  others' are skipped for their needs: the reference records run at a simulator's speed (each
  trial a few milliseconds long, and `popout-standard`'s every event at one instant, its clock not
  fitted), so their eye blocks' numbers say only that the tree is laid out right, and the sixth
  session shows those blocks on trials of a realistic length;
- one demo of the same animal and task after them, compared with nothing.

**Every input is copied first** (`tests/fixtures/xtasks/` and the sessions) into a staging folder
whose files all carry the one time `--created-at` gives, and read from there by paths relative to
it, as every report written is stamped with it afterwards: a report records each input's path,
size and modification time, and the past reports it compared, so the samples are the same bytes on
every host and name no host's folders.

**The figures are drawn in DejaVu Serif**, the lab's fallback serif, which matplotlib bundles:
Newsreader, the lab's figure font, is hidden from this process, so a host with it draws what a
host without it (CI's) draws. `RENDERED.json` says which matplotlib drew them, since another
version may move a pixel; the test compares the pictures' pixels only under that version.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
XTASKS = FIXTURES / "xtasks"
SESSIONS = FIXTURES / "sessions"

#: The samples' stamp: when each report says it was made. A fixed time, so the samples are the same
#: bytes each time they are written.
CREATED_AT = "2027-01-15T12:00:00+00:00"

#: The fonts hidden from this process, so every figure falls back to DejaVu Serif:
#: `figures.FONTS` but its last. Checked against `figures` once it is imported.
HIDDEN_FONTS = ("Newsreader",)
SAMPLE_FONT = "DejaVu Serif"

#: Each rig-record sample: its identifier (and staging folder), its animal, the session folder in
#: `tests/fixtures/sessions`, and whether synthetic eye events are added. `reference-mac` is
#: written first, so neither pop-out sample is the other's past: `popout-standard` is dated
#: 2026-12-05 16:05 UTC, seven minutes before `reference-mac`, but its session id says 2027-01-14,
#: the day the history draws it on, so as `reference-mac`'s past it would be drawn as an earlier
#: session after this one.
RIG_SAMPLES = (
    ("reference-mac", "REFERENCE", "reference-mac/sessions/2026-12-05_01", True),
    ("popout-standard", "REFERENCE", "popout-standard/sessions/2027-01-14_01", True),
    ("fuzzed-c3fuzzblfo8er8", "A", "fuzz/c3fuzzblfo8er8/task/2027-01-14_01", False),
)

#: The synthetic animal's sessions: each one's day in January 2027 and its correct answers out of
#: `SIM_TRIALS`. The sixth falls far below the five before it, which flags it.
SIM_SUBJECT = "sim"
SIM_TASK = "sim_task"
SIM_TRIALS = 40
SIM_SESSIONS = ((4, 30), (5, 32), (6, 29), (7, 31), (8, 34), (9, 12))
SIM_DEMO = (10, 30)

#: What each sample shows, for the README written beside them.
SHOWS = {
    "popout-standard": "the pop-out's declaration on wl-xcon's `popout-standard` record (3 trials) with synthetic "
                       "eye events: every block runs, each expectation is not evaluable for too few trials, and "
                       "each watched metric has a flag note. The record ran at a simulator's speed with its clock "
                       "not fitted (every event at one instant), so its eye and reaction-time numbers show only "
                       "the layout",
    "reference-mac": "the same on the `reference-mac` record (5 trials, each a few milliseconds long); written "
                     "first, so neither pop-out sample is the other's past (the tool's `RIG_SAMPLES` says why)",
    "fuzzed-c3fuzzblfo8er8": "a fuzzed session (78 trials) under a test declaration: blocks that ran, were skipped "
                             "for their needs or as wl-xonline's, and failed (with every metric null and the "
                             "traceback in its notes); expectations met, not met and not evaluable",
    "sim": "six synthetic sessions and a demo of one animal on one task: the sixth's percent correct is flagged "
           "against the five before it, its trial count is a flat history (a flag note), and the demo is "
           "compared with nothing. Only the sixth has synthetic eye events, so it alone shows the eye blocks "
           "and reaction times on trials of a realistic length",
}


def _hide_lab_fonts() -> None:
    """Hide `HIDDEN_FONTS` from matplotlib before `figures` reads which fonts there are."""
    if "wl_xeval.figures" in sys.modules:
        raise RuntimeError("wl_xeval.figures was imported before the lab's fonts were hidden")
    from matplotlib import font_manager

    font_manager.fontManager.ttflist = [face for face in font_manager.fontManager.ttflist
                                        if face.name not in HIDDEN_FONTS]


def _sample_fails():
    """The samples' own block, made to fail in its run, so the samples show a failed block."""
    from pydantic import BaseModel, ConfigDict

    from wl_xeval.blocks import Metric

    class SampleFails:
        name = "sample_fails"
        version = 1
        needs = frozenset({"trials"})

        class Settings(BaseModel):
            model_config = ConfigDict(extra="forbid")

        metrics = {"value": Metric("trials", "A value the block never gets to: it fails before it.")}

        def run(self, task, settings, past):
            raise RuntimeError("a sample block, made to fail so the samples show a failed block")

    return SampleFails


def _eye_truth(view):
    """Synthetic eye events for a reference session: a saccade to the target on each trial with
    a go, quicker trial by trial; two microsaccades in the half second before the go; and a pupil
    that grows trial by trial. Labeled synthetic in the manifest."""
    from wl_xeval.sim import EyeTruth

    truth = []
    for k, row in enumerate(view.trials.rows()):
        direction, eccentricity = row["target_direction_deg"], row["target_eccentricity_deg"]
        known = all(value is not None and math.isfinite(value) for value in (direction, eccentricity))
        end = ((eccentricity * math.cos(math.radians(direction)), eccentricity * math.sin(math.radians(direction)))
               if known else (8.0, 0.0))
        saccade = None if row["outcome"] in ("no_fixation", "fixation_break") else 0.24 - 0.012 * k
        truth.append(EyeTruth(trial_id=int(row["trial_id"]), saccade_start_s=saccade, end_xy_deg=end,
                              microsaccades=(-0.42, -0.17), pupil=1.0 + 0.04 * k))
    return truth


def _sim_eye(view):
    """Synthetic eye events for the sixth synthetic session: a saccade 0.18 to 0.256 s after each
    go (the rig scores 0.2 s), to the right on a correct trial and up on a wrong one; a
    microsaccade before the go on two trials of three; and a pupil that swings trial by trial."""
    from wl_xeval.sim import EyeTruth

    truth = []
    for k, row in enumerate(view.trials.rows()):
        end = (8.0, 0.0) if row["outcome"] == "correct" else (0.0, 8.0)
        truth.append(EyeTruth(trial_id=int(row["trial_id"]), saccade_start_s=0.18 + 0.004 * ((7 * k) % 20),
                              end_xy_deg=end, microsaccades=() if k % 3 == 0 else (-0.25 - 0.01 * (k % 5),),
                              pupil=1.0 + 0.1 * ((5 * k) % 7) / 7))
    return truth


def _sim_trials(correct: int):
    """`SIM_TRIALS` trials, `correct` of them correct and the rest wrong, spread evenly."""
    from wl_xeval.sim import SimTrial

    wrong = SIM_TRIALS - correct
    trials = []
    for k in range(SIM_TRIALS):
        is_wrong = (k + 1) * wrong // SIM_TRIALS > k * wrong // SIM_TRIALS
        trials.append(SimTrial("wrong_target" if is_wrong else "correct", rig_rt_s=0.2,
                               fluid_ml=0.0 if is_wrong else 0.2))
    return trials


def _stamp(tree: Path, when: float) -> None:
    """Every file under `tree` modified at `when`, and the identifiers' locks removed: they are the
    writer's, not the report's."""
    for path in sorted(tree.rglob("*")):
        if path.is_file() and path.name.startswith(".") and path.name.endswith(".lock"):
            path.unlink()
        elif path.is_file():
            os.utime(path, (when, when))


def _stage(stage: Path, when: float) -> None:
    """The inputs, copied into `stage` and stamped: `xtasks/` and `sessions/<identifier>/<folder>`."""
    shutil.copytree(XTASKS, stage / "xtasks")
    for identifier, _, folder, _ in RIG_SAMPLES:
        source = SESSIONS / folder
        shutil.copytree(source, stage / "sessions" / identifier / source.name)
    _stamp(stage, when)


def _readme(created: dt.datetime) -> str:
    lines = ["# Sample report trees", "",
             "Written by `tools/sample_reports.py`, never by hand; `tests/test_samples.py` holds them to it.",
             "Each is `<subject>/<identifier>/` as the plan's \"The report tree\" describes, read by wl.works.",
             f"Every report is stamped {created.isoformat()}; no commit is recorded (a real run records both).",
             "The figures are drawn in DejaVu Serif, the lab's fallback serif (`RENDERED.json`).", ""]
    lines += [f"- `{name}`: {text}." for name, text in SHOWS.items()]
    return "\n".join(lines) + "\n"


def write_samples(out: Path, *, preproc: Path, library: Path, created: dt.datetime, commit: str | None,
                  xtasks_commit: str | None) -> list[Path]:
    """Write every sample into `out` and return the report folders written, in order."""
    _hide_lab_fonts()
    sys.path.insert(0, str(preproc))
    import matplotlib

    from wl_xeval import blocks, figures, preproc as reader, runner, sim

    assert figures.FONTS[:-1] == HIDDEN_FONTS and figures.FONTS[-1] == SAMPLE_FONT, figures.FONTS
    assert figures._RC["font.family"] == [SAMPLE_FONT], figures._RC["font.family"]

    out, library = out.resolve(), library.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; the samples are written into an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    when = created.timestamp()
    registry = {**blocks.BLOCKS, "sample_fails": _sample_fails()}
    provenance = runner.Provenance(wl_xeval_commit=commit, wl_xtasks_commit=xtasks_commit)
    written: list[Path] = []
    home = Path.cwd()
    with tempfile.TemporaryDirectory() as staging:
        stage = Path(staging)
        _stage(stage, when)
        os.chdir(stage)
        try:
            def run(view, source=None):
                folder = runner.run(view, xtasks_root=Path("xtasks"), reports_root=out, library=library,
                                    provenance=provenance, source_path=source, registry=registry, now=created)
                _stamp(out, when)
                written.append(folder)

            for identifier, subject, folder, eye in RIG_SAMPLES:
                source = Path("sessions") / identifier / Path(folder).name
                view = reader.read_rig_session(source, subject, identifier=identifier)
                if eye:
                    view = sim.with_synthetic_eye(view, _eye_truth(view))
                run(view, source)
            for day, correct in SIM_SESSIONS:
                view = sim.synthetic_session(_sim_trials(correct), subject=SIM_SUBJECT, task=SIM_TASK,
                                             session_datetime=dt.datetime(2027, 1, day, 12, tzinfo=dt.timezone.utc))
                run(sim.with_synthetic_eye(view, _sim_eye(view)) if (day, correct) == SIM_SESSIONS[-1] else view)
            day, correct = SIM_DEMO
            run(sim.synthetic_session(_sim_trials(correct), subject=SIM_SUBJECT, task=SIM_TASK, demo=True,
                                      session_datetime=dt.datetime(2027, 1, day, 12, tzinfo=dt.timezone.utc)))
        finally:
            os.chdir(home)
    (out / "RENDERED.json").write_text(json.dumps({"matplotlib": matplotlib.__version__, "font": SAMPLE_FONT},
                                                  indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(_readme(created), encoding="utf-8")
    _stamp(out, when)
    return written


@dataclasses.dataclass(frozen=True)
class _Args:
    out: Path
    preproc: Path
    library: Path
    created: dt.datetime
    commit: str | None
    xtasks_commit: str | None


def _parse(argv: list[str] | None) -> _Args:
    parser = argparse.ArgumentParser(description="Write wl-xeval's sample report trees.")
    parser.add_argument("out", type=Path, help="an empty or absent folder")
    parser.add_argument("--preproc", type=Path, required=True, help="a wl-xpreproc checkout at wl.yaml's pin")
    parser.add_argument("--library", type=Path, required=True, help="wl-xcon's docs/references/library.bib")
    parser.add_argument("--created-at", default=CREATED_AT, help=f"every report's stamp (default {CREATED_AT})")
    parser.add_argument("--commit", default=None, help="wl-xeval's commit, recorded (default none)")
    parser.add_argument("--xtasks-commit", default=None, help="wl-xtasks' commit, recorded (default none)")
    args = parser.parse_args(argv)
    created = dt.datetime.fromisoformat(args.created_at)
    if created.tzinfo is None:
        parser.error("--created-at needs its offset from UTC")
    return _Args(args.out, args.preproc, args.library, created.astimezone(dt.timezone.utc), args.commit,
                 args.xtasks_commit)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    for folder in write_samples(args.out, preproc=args.preproc, library=args.library, created=args.created,
                                commit=args.commit, xtasks_commit=args.xtasks_commit):
        print(folder.relative_to(args.out.resolve()).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
