# CHECKPOINT — wl-xeval

Rewritten in place at the end of every session; what moved is in `git log`.

## Where the build is (2026-12-06)

**T0 to T4 of the plan are done.** T0 (on `main`): the repository and its skeleton, created
public under westerberg-lab-be on the PI's "Yes, create it" (2026-12-06) and registered in
wl-orchestrator as `wl-xeval`, `scaffolded`. T1 (on `build-1`): the asks of the neighboring
repositories, and `wl_xeval/library.py`'s first function, `library_keys`. T2 (on `build-1`): the
session model and its one import point. T3 (on `build-1`): the fixtures scrubbed, then the
declaration. T4 (on `build-1`): the blocks, the report tree, the runner and `wlxe`.

- **The design** (approved by the PI, 2026-12-06):
  `docs/superpowers/specs/2026-12-06-base-analyses-design.md`.
- **The plan**: `docs/superpowers/plans/2026-12-06-wl-xeval.md`, executed subagent-driven, one
  builder a task and one review for the whole build. Both moved here from wl-xcon's
  `base-analyses` branch at T0.
- **The asks, sent 2026-12-06** (written here; the build's controller relays them to each
  repository's session, which reads the file):
  - `docs/pending-wl-preproc-amendments.md`: P1 a published NWB reader, P2 test files, P3 the
    behaviour job, P4 the neural data (phase 2), P5 three questions. Read against wl-preproc
    `aa743b5`.
  - `docs/pending-wl-works-amendments.md`: W1 the trigger, W2 a session report page, W3 a
    history page, W4 flags, W5 the evidence/conclusion seam, W6 the name (`wl-bhveval` is
    `wl-xeval`). Read against wl.works `0889a321`.
  - `docs/pending-wl-xtasks-amendments.md`: X1 `tasks/<task name>/analysis.toml` with a CI check,
    X2 the pop-out's declaration after the PI approves it (T13). Read against wl-xtasks `3de82c2`
    and its `paradigms` branch `3fb594e`.
  - wl-preproc answered P5 (its `d0c19d1`), recorded under P5. No other answer has come back.
    `ReaderUnpublished` (T2) names P1.
- **The tests**: `tests/test_skeleton.py`, `tests/test_backlog.py` (wl-xcon's, with `XE-` IDs),
  and `tests/test_docs.py` (every `[@key]` in the docs' prose resolves to wl-xcon's library, read
  by wl-xcon's prose-only scan; each ask file names its asks in order, each with **Why** and
  **Status**). `tests/conftest.py` finds the wl-preproc, wl-xtasks and wl-xcon checkouts and gives
  every later task `preproc_root`, `xtasks_root` and `library_path`.
- **The session model (T2)**: `wl_xeval/table.py` (`Table`, read-only columns, JSON-ready rows),
  `wl_xeval/session.py` (`Identity`, `SessionView`, `EyeView`, `TaskSlice`, `Exclusion`; tasks by
  declared name, an older record's path read as its stem and noted), `wl_xeval/preproc.py` (the
  only module importing wl-preproc, through `PREPROC`; `open_nwb` raises `ReaderUnpublished`
  naming P1; `read_rig_session` reads a wl-xcon session folder through wl-preproc's readers) and
  `wl_xeval/sim.py` (synthetic sessions and labeled synthetic eye events, P2). The fixtures are
  wl-xcon's fuzzed and reference sessions, in `tests/fixtures/sessions/` with `PROVENANCE.md`.
  `Identity.source` has a third value, `"sim"`, and `Identity.synthetic` names what `sim.py`
  made up, for T4's report models to carry (the plan names only `"nwb"` and `"rig_record"`).
- **The fixtures carry no home folder and no name (T3)**: wl-xeval is public, so the copied
  sessions' home folders read `/placeholder-root/` and the box actor is `"experimenter"`
  (`tests/fixtures/sessions/PROVENANCE.md`); `tests/test_fixtures.py` fails on a home folder, an
  actor that is not a role, or the LICENSE holder's name anywhere under `tests/fixtures`. **The
  T2 commit `67ab911` still holds the unscrubbed bytes**: `build-1` has never been pushed, and its
  history must be rewritten before it is.
- **The declaration (T3)**: `wl_xeval/declaration.py` reads `tasks/<task>/analysis.toml`
  (`declaration_path`, `load`, `check`, `version_of`, `parse_basis`; the models `Declaration`,
  `BlockUse`, `Expectation`, `FlagSettings`, `Loaded`, `Basis`; `DeclarationError` with one line a
  problem). wl-xonline's XE1 (`BlockUse.when`) and XE6 (`library_keys=None` skips the citation
  check alone) are built. The name rule is `session.NAME_RULE` / `session.is_name`.
- **The run (T4)**: `wl_xeval/blocks.py` (the interface; `BLOCKS` empty until T7; `catalogue`,
  `block_problems`, `result_problems`), `wl_xeval/report.py` (the models, `dump`, `write_tree`,
  the manifest's merge and lock, byte bounds, `export_schemas`), `wl_xeval/past.py` (`Past`,
  `Past.empty()`; `read_past` is T6's), `wl_xeval/runner.py` (`run`, `run_block`) and
  `wl_xeval/cli.py` (`wlxe run | check | schemas export | blocks`). wl.works' three asks are built
  (a task's folder replaced alone, `--task`; each metric's unit in `numbers.json`; bounds stated
  in the schemas, a file over one refused whole), and wl-xonline's XE4 and XE5. The bounds are
  engineering defaults from `tools/measure_report_sizes.py`
  (`docs/measurements/2026-12-06-report-sizes/`). The schemas are exported in `docs/schemas/`
  and published in `wl.yaml` (`analysis-report-tree`, `analysis-declaration`, `analysis-blocks`,
  provisional). **Until T6** a declaration with expectations or watched metrics raises
  `runner.Unwired`, and `read_past` must be passed in.
- **Figures (T5)**: `wl_xeval/figures.py`, the lab's colors by hex (pinned by a test, since
  wl-style is private), `new_figure` (paper, ink, hairline spines, Newsreader then DejaVu Serif; the style lives in
  the figure and its axes, never in matplotlib's global settings), `render_png` (the runner's
  default renderer), `polish_problems` (overlapping text, text off the canvas or cut by its axes,
  an empty axes that does not say `no_data`), `no_data` and `ecdf`. Every block's tests hold its
  figures to `polish_problems(fig) == []`; a test holds every module's colors to the lab's hex.
- **CI** (`.github/workflows/ci.yml`): pytest on 3.11 and 3.13 with all three checkouts required,
  the exported schemas diffed, the mutation gate on changed modules each push, the full sweep
  nightly. Every module but `__init__` is in `tools/mutation_gate.py`'s `RETURNS`. The mutation
  tools were re-copied at T4 from wl-xcon's `origin/main` `7b70ab8e` (the map, by-time shards, the
  memory cap); `--by-time` waits on wl-xeval's own weights (XE-001).
  `.github/workflows/manifest.yml` runs `wl-check` at wl-manifest's pinned commit.
- **`wl.yaml` publishes** the schemas and the block catalogue (T4); the sample trees join at T14.

## What is next

T6 onward, all on the branch `build-1`; T6 wires expectations, flags and `read_past`
into the runner (the plan's Task 6 says what T4 left it). Run the suite locally against a checkout
of wl-preproc's pin (`docs/pitfalls.md` P5). Before `build-1` is first pushed, its history is
rewritten so no commit holds the unscrubbed fixtures (the T2 commit `67ab911`). `main` moves only
on the PI's merge, by name, after the whole-build review and clean CI.

## Open with the PI

Nothing from T0 to T4. The plan's "STOP points for the PI" section lists where the build stops for
him.
