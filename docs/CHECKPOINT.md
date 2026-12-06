# CHECKPOINT — wl-xeval

Rewritten in place at the end of every session; what moved is in `git log`.

## Where the build is (2026-12-06)

**T0 to T12 of the plan are done, with wl-xonline's XE2 and XE3.** T0 (on `main`): the repository and its skeleton, created
public under westerberg-lab-be on the PI's "Yes, create it" (2026-12-06) and registered in
wl-orchestrator as `wl-xeval`, `scaffolded`. T1 (on `build-1`): the asks of the neighboring
repositories, and `wl_xeval/library.py`'s first function, `library_keys`. T2 (on `build-1`): the
session model and its one import point. T3 (on `build-1`): the fixtures scrubbed, then the
declaration. T4 (on `build-1`): the blocks, the report tree, the runner and `wlxe`. T5: figures.
T6: expectations, flags and the animal's past, wired into the run. T7: the first block,
`behavior_summary`; then XE2 (the trials' array columns) and XE3 (the block `outcome_grid`). T8:
the block `reaction_times`. Then the coordinator's ruling that a grouping key may name a task setting,
and T9: the block `staircase`. T10: the block `session_stats`. T11: the block `eye_dynamics`. T12:
the block `history`, `wlxe rerun`, and figures that render the same bytes every time (wl-xonline's XO-008).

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
  actor that is not a role, or the LICENSE holder's name anywhere under `tests/fixtures`.
  `build-1`'s history was rewritten before its first push so that no commit holds the unscrubbed
  fixtures (the scrub folded into T2's commit, `28b5770`).
- **The declaration (T3)**: `wl_xeval/declaration.py` reads `tasks/<task>/analysis.toml`
  (`declaration_path`, `load`, `check`, `version_of`, `parse_basis`; the models `Declaration`,
  `BlockUse`, `Expectation`, `FlagSettings`, `Loaded`, `Basis`; `DeclarationError` with one line a
  problem). wl-xonline's XE1 (`BlockUse.when`) and XE6 (`library_keys=None` skips the citation
  check alone) are built. The name rule is `session.NAME_RULE` / `session.is_name`.
- **The run (T4)**: `wl_xeval/blocks.py` (the interface; `BLOCKS`, filled at its end; `catalogue`,
  `block_problems`, `result_problems`), `wl_xeval/report.py` (the models, `dump`, `write_tree`,
  the manifest's merge and lock, byte bounds, `export_schemas`), `wl_xeval/past.py` (`Past`,
  `Past.empty()`), `wl_xeval/runner.py` (`run`, `run_block`) and
  `wl_xeval/cli.py` (`wlxe run | check | schemas export | blocks`). wl.works' three asks are built
  (a task's folder replaced alone, `--task`; each metric's unit in `numbers.json`; bounds stated
  in the schemas, a file over one refused whole), and wl-xonline's XE4 and XE5. The bounds are
  engineering defaults from `tools/measure_report_sizes.py`
  (`docs/measurements/2026-12-06-report-sizes/`). The schemas are exported in `docs/schemas/`
  and published in `wl.yaml` (`analysis-report-tree`, `analysis-declaration`, `analysis-blocks`,
  provisional).
- **Figures (T5)**: `wl_xeval/figures.py`, the lab's colors by hex (pinned by a test, since
  wl-style is private), `new_figure` (paper, ink, hairline spines, Newsreader then DejaVu Serif; the style lives in
  the figure and its axes, never in matplotlib's global settings), `render_png` (the runner's
  default renderer), `polish_problems` (overlapping text, text off the canvas or cut by its axes,
  an empty axes that does not say `no_data`), `no_data` and `ecdf`. Every block's tests hold its
  figures to `polish_problems(fig) == []`; a test holds every module's colors to the lab's hex.
- **Expectations, flags and the past (T6)**: `wl_xeval/expectations.py` (`evaluate`: `met`,
  `not_met` or `not_evaluable` with the reason, the basis carried whole), `wl_xeval/flags.py`
  (`flag`: a robust z, 1.4826 x MAD, over the last `window` sessions of the same block version, or
  a note: too few, flat, missing, within the threshold; `watched` lays a block's own flag settings
  over the declaration's), and `past.read_past` / `Past.values` (the same animal on the same task;
  a replaced canonical counted once; demos left out; `.partial-`/`.old-` folders and the lock never
  read; an unreadable report left out with a note). The runner judges and flags each task before
  writing, lists each past report compared as `past_report` inputs, and holds the manifest to its
  bound before replacing any folder; each past report compared is listed with the `numbers.json`
  its value came from. **A watched neural metric is refused by `declaration.check`**, for its task
  alone: the PI's rule compares it within one brain area (per insertion, wl-preproc's P5), which
  the past carries only from phase 2. wl.works re-runs a file's history oldest first because flags read earlier
  reports (its W1).
- **The blocks (T7, XE3, T8, T9, T10 and T11)**: `wl_xeval/behavior_summary.py` (percent correct over the answered
  trials and the last 50 answered, the share of each way of not answering, correct rejections, by
  group and over the session; `answered` and `correct` defaults from wl-xcon's outcome families, `abort` an answer
  and wrong by the PI's rule of 2026-12-06) and
  `wl_xeval/outcome_grid.py` (outcomes and percent correct in each cell of condition by target place,
  `needs = {"trials"}`, so it may be declared `online` or `both`: wl-xonline's first live block), and
  `wl_xeval/reaction_times.py` (each answered trial's reaction time from wl-preproc's offline
  detections, never recomputed, beside the rig's; a trial without one is counted with its reason, no
  go, the eye lost at the go, or no saccade; percentiles by group, the share under the floor, the
  slope over a setting, and where the offline and the rig's times disagree; skipped, naming the
  detections the file has, when the declared detector's are absent), and `wl_xeval/staircase.py`
  (the furthest training stage reached and its change from the last report; each staircased stage's
  path over its stepped trials, its reversals and Levitt's estimate, the mean of reversal-pair midpoints, "not
  enough reversals" under `min_reversals` [@levitt1971transformed]; correct over the stepped trials; whether the full
  task ran), and
  `wl_xeval/session_stats.py` (trials, runs, run time and span, the rewarded trials and the fluid
  commanded, not delivered, the PI's rule of 2026-10-18, totalled as wl-xcon totals it, manual
  rewards included, with the trials' and the manual split beside it; the rate; a person's acts on a setting and
  pauses, as wl-preproc counts them; trials and rewards in bins over time), and `wl_xeval/eye_dynamics.py`
  (wl-preproc's microsaccade detections counted, never recomputed, in a task's declared epochs, a trial without
  the epoch's code or with the eye not seen through it left out and counted; their rate and median size by group
  and epoch; the pupil in each epoch, its baseline and each eye's own change from it, from samples the validity
  mask left alone; blinks per second of the task's runs; the main sequence and the pupil over time. The pupil is
  not one of its `needs`: a file without one leaves only the pupil's numbers missing, with a note). For it, the rig record's
  controls and changes now name their session `run_number`, and each change its `kind` and act id
  `change`; a record without the file is an empty table, and None says a source has no such record.
  **A grouping key may be a task setting's own name** (the coordinator's ruling, built before T9):
  every `by`, and `slope_by`/`slope_where`, resolves through `behavior_summary.present_columns` over
  `session.key_column`: the trials' own column, else `setting_<name>`, else the conditions' constant.
  The package's `__init__` imports `blocks` first so the block modules and `blocks` can import each
  other (`docs/pitfalls.md` P9). Each figure is held to `polish_problems` on every fixture.
- **The history (T12)**: `wl_xeval/history.py`, the animal's sessions on the task since its first,
  each declared series (`<block>.<metric>` of a block the declaration uses) by session, oldest first and
  as of its own session, with a marker wherever consecutive sessions differ in stage, config, task
  version, declaration version or the full task; a dense run of markers is one labeled band. It
  `runs_last`: the runner runs it after the task's other blocks and hands it their numbers
  (`past.this_session`). A block's optional `use_problems` is asked by `declaration.check`. The runner
  reads the past with its demos, which `Past.sessions`/`values` leave out unless asked. `wlxe rerun`
  re-runs files oldest first. `figures.settle` keeps one layout a figure, so a figure renders the same
  bytes every time (XO-008; `docs/pitfalls.md` P10).
- **The array columns (XE2)**: the trials table carries `trial_number`, `target_place`,
  `target_direction_deg`, `target_eccentricity_deg` and `set_size` (drawn objects only;
  `session.ARRAY_COLUMNS`), from the rig record and, through `preproc.nwb_array_columns`, from
  wl-preproc's NWB `stimuli` and `stimulus_objects` rows; a test holds the two paths to one answer.
- **CI** (`.github/workflows/ci.yml`): pytest on 3.11 and 3.13 with all three checkouts required,
  the exported schemas diffed, the mutation gate on changed modules each push, the full sweep
  nightly. Every module but `__init__` is in `tools/mutation_gate.py`'s `RETURNS`. The mutation
  tools were re-copied at T4 from wl-xcon's `origin/main` `7b70ab8e` (the map, by-time shards, the
  memory cap); `--by-time` waits on wl-xeval's own weights (XE-001).
  `.github/workflows/manifest.yml` runs `wl-check` at wl-manifest's pinned commit.
- **`wl.yaml` publishes** the schemas and the block catalogue (T4); the sample trees join at T14.

## What is next

T13 onward, all on the branch `build-1`: the pop-out's declaration, its expectations proposed to the PI
(they wait on his answer), then T14's sample trees. wl-xonline's T5 waited on
XE2 and XE3, now built here (`build-1`, unpushed until the controller pushes it). Figures show
plain labels (`figures.label`), and groups sort naturally (`table.natural`). Run the suite locally against a checkout of
wl-preproc's pin (`docs/pitfalls.md` P5). `main` moves only on the PI's merge, by name, after the
whole-build review and clean CI.

## Open with the PI

Nothing from T0 to T12. The plan's "STOP points for the PI" section lists where the build stops for
him.
