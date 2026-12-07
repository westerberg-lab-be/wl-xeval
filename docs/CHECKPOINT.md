# CHECKPOINT — wl-xeval

Rewritten in place at the end of every session; what moved is in `git log`.

## Where the build is (2026-12-07)

**Build 1 is done on the branch `build-1`, unmerged: T0 to T14 of the plan, with wl-xonline's XE1
to XE6.** `main` holds T0 alone (the skeleton, registered in wl-orchestrator as `wl-xeval`).

- **The design** (the PI's, 2026-12-06): `docs/superpowers/specs/2026-12-06-base-analyses-design.md`.
  **The plan**: `docs/superpowers/plans/2026-12-06-wl-xeval.md`; each task's section says what it
  built, and the modules' docstrings say how. Phase 2 (the neural blocks) is gated: do not start it.
- **What runs**: `wlxe run | rerun | check | schemas export | blocks` (`wl_xeval/cli.py`). A
  task's declaration (`tasks/<task>/analysis.toml` in wl-xtasks) picks blocks from `blocks.BLOCKS`:
  `behavior_summary`, `outcome_grid`, `reaction_times`, `staircase`, `session_stats`,
  `eye_dynamics` and `history`. The runner judges the expectations, flags the watched metrics
  against the animal's past, and writes `<subject>/<identifier>/` (`wl_xeval/report.py`; the
  schemas in `docs/schemas/`). **Only rig-record sessions can be read** (`preproc.read_rig_session`):
  `open_nwb` raises `ReaderUnpublished` until wl-xpreproc publishes its NWB reader (P1).
- **The pop-out's declaration** is on wl-xtasks' `popout-analysis` branch, with the PI's answers of
  2026-12-06 (T13): its stage bar 75% of the last 50 answers, an abort counted wrong, a staircase
  settled by Levitt's estimate; and of 2026-12-07 (the final review's I1): answers scored as the
  rig's bar scores them (no response wrong; a catch-trial break a failure, which the rig is to be
  changed to agree with), the stage bar the current stage's answers at its hardest step alone
  (`staircase.percent_correct_stage_bar`).
- **The sample trees for wl.works (T14)**: `docs/fixtures/reports/`, written by
  `tools/sample_reports.py` and held to it by `tests/test_samples.py` (the tool's docstring says how
  to regenerate them). Published in `wl.yaml` as `analysis-report-samples`.
- **wl-preproc is now wl-xpreproc** (2026-12-07): the import `wl_xpreproc`, the checkout
  `../wl-xpreproc`, the pin in `wl.yaml` and CI. The prose still says wl-preproc (XE-007).
- **The rules a session needs** are in `CLAUDE.md` and `docs/pitfalls.md`: run the suite against a
  checkout of wl-xpreproc's pin (P5); every figure is held to `figures.polish_problems`; the
  fixtures and the samples carry no home folder and no name (`tests/test_fixtures.py`,
  `tests/test_samples.py`).

## What is next

1. The final review of `build-1` (2026-12-07) is answered: its I1 and its nine minor findings are
   fixed on the branch (`git log` names each). Its I2 stands: CI cannot pass
   until wl-xtasks' `popout-analysis` (now with the stage bar's declaration) is on its `main`, with
   wl-xcon's `popout-analysis` beside it.
2. CI on `build-1`, every job read to its end; then the merges, in that order, each the PI's by name.
3. After the merge: wl.works builds its readers against the sample trees (its 18a-2), wl-xtasks merges `popout-analysis` (XE-012), and the lifecycle moves (XE-015).

## Open with other repositories

- **wl-xpreproc**: P1 (the NWB reader), P2 (test files) and P4 (phase 2) wait on it; P5 is
  answered; P3 (the behaviour job) is accepted, and what it relies on is pinned by
  `tests/test_xpreproc_contract.py` (`docs/pending-wl-preproc-amendments.md`). Their ask,
  `wlxe run --past-from DIR` (a side report reading the live tree's past), is built on `build-1`.
  To tell them: it exists, `side` in the manifest, a side run's history marks it partial, and a
  side report raises no flags (the PI, 2026-12-07).
- **wl.works**: W1 to W6 accepted (`docs/pending-wl-works-amendments.md`). To tell it with the
  merge: since the final review a count is an integer in `numbers.json` and in an expectation's
  `value` and `n`, and `behavior_summary`, `outcome_grid` (2) and `staircase` (3) moved version;
  the manifest has a `side` field (a side report, `--past-from`), and `history`'s `series` table a
  `partial` column.
- **wl-xcon**: a break on a catch trial is to count as a failure on the rig too (the PI,
  2026-12-07); filed there separately. Until then the stage bar here and the rig's differ on it.
- **wl-xtasks**: X1 and X2 (`docs/pending-wl-xtasks-amendments.md`).
- Every deferred finding is a line in `docs/backlog.md`.

## Open with the PI

Nothing. The merge of `build-1` waits on him, after the review and clean CI.
