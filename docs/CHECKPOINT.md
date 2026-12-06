# CHECKPOINT — wl-xeval

Rewritten in place at the end of every session; what moved is in `git log`.

## Where the build is (2026-12-06)

**T0 of the plan is done: the repository exists and holds its skeleton.** The package `wl_xeval`
imports and holds only `__version__ = "0.0.1"`. Created public under westerberg-lab-be on the PI's
"Yes, create it" (2026-12-06) and registered in wl-orchestrator as `wl-xeval`, `scaffolded`.

- **The design** (approved by the PI, 2026-12-06):
  `docs/superpowers/specs/2026-12-06-base-analyses-design.md`.
- **The plan**: `docs/superpowers/plans/2026-12-06-wl-xeval.md`, executed subagent-driven, one
  builder a task and one review for the whole build. Both moved here from wl-xcon's
  `base-analyses` branch at T0.
- **The tests**: `tests/test_skeleton.py` (the package imports, the license is wl-xcon's, no
  retired navy or color word, the manifest names this package) and `tests/test_backlog.py`
  (wl-xcon's, with `XE-` IDs). `tests/conftest.py` finds the wl-preproc, wl-xtasks and wl-xcon
  checkouts and gives every later task `preproc_root`, `xtasks_root` and `library_path`.
- **CI** (`.github/workflows/ci.yml`): pytest on 3.11 and 3.13 with all three checkouts required,
  the mutation gate on changed modules each push, the full sweep nightly.
  `.github/workflows/manifest.yml` runs `wl-check` at wl-manifest's pinned commit.
- **`wl.yaml` publishes nothing yet**: `wl-check` fails a `publishes` entry whose `at` is missing,
  so each is added with the task that creates its file (T4, T14; the list is in `wl.yaml`).

## What is next

T1 (the asks of wl-preproc, wl.works and wl-xtasks), then T2 onward, all on the branch `build-1`.
`main` moves only on the PI's merge, by name, after the whole-build review and clean CI.

## Open with the PI

Nothing from T0. The plan's "STOP points for the PI" section lists where the build stops for him.
