# Backlog

Every open idea and to-do for wl-xeval (the Python package `wl_xeval`), one line each. It holds only what is open: git history is the record of what closed. **The reasoning stays where it arose** (a spec, a plan, a review) and is linked, never restated here.

**Rules.**
1. **An item goes in at the moment it is deferred**, by whoever defers it: a session, a review ruling, a PI request to discuss something later.
2. **When a plan finishes, its ledger's open deferred findings move here before the ledger is deleted** (`.superpowers/sdd/<plan>/progress.md` is git-ignored and dies with the plan).
3. **Closing an item removes its line**, in the commit that does the work, whose message names the ID ("closes XE-007"). IDs are never reused.
4. **Not for decisions.** A question that is the PI's to decide is asked when it arises (CLAUDE.md, "Ask, do not file"), never queued here.
5. **Session start reads it**, after `docs/CHECKPOINT.md`, which points here.

**Adding one.** Take the next free ID below and raise it by one in the same commit. Write one line in the section of its kind:
`- **XE-NNN** <title, one sentence> — <date it arose, YYYY-MM-DD>, <link to where> — waits on: <what must happen first, or nothing>`
No ` — ` inside a field. Link a section, not a file, where one exists. `tests/test_backlog.py` enforces the shape.

**Finding one.** Grep the ID, a block, a repository (`wl-preproc`) or a file. The sections: brainstorms the PI asked to have later; features no plan covers yet; defects and review findings deliberately not fixed; debt; anything that needs the rig or other hardware; and asks of, or waits on, other repositories.

**Next free ID: XE-020.**

## Brainstorms queued for the PI

## Features not yet planned


## Deferred defects

- **XE-003** `declaration.check` does not refuse an expectation's `min_n` on a metric with no count; the run judges it `not_evaluable`, saying so, every session. — 2026-12-06, [the plan's Task 6](superpowers/plans/2026-12-06-wl-xeval.md#task-6-expectations-flags-and-the-animals-past) — waits on: nothing
- **XE-006** A history's numbers rest on every earlier report, which the manifest's inputs do not list (a long history would outgrow its bound), so a history made stale by a re-run earlier report cannot be told from its inputs; wl.works' oldest-first re-run is the remedy. — 2026-12-06, [the plan's Task 12](superpowers/plans/2026-12-06-wl-xeval.md#task-12-block-history-and-wlxe-rerun) — waits on: nothing

## Debt

- **XE-001** `mutation_gate.py --by-time` reads wl-xcon's sweep weights path, which wl-xeval does not hold, so it refuses until wl-xeval measures its own (wl-xcon's `tools/sweep_weights.py`, not copied). — 2026-12-06, [the gate's provenance](../tools/mutation_gate.py) — waits on: a nightly sweep long enough to need shards
- **XE-007** The package's prose (docstrings, the docs, `ReaderUnpublished`'s message and the asks file's name `pending-wl-preproc-amendments.md`) still names wl-preproc, renamed wl-xpreproc; only the import name, the checkout, the pin and CI moved. — 2026-12-07, [the rename's commit, "Read wl-xpreproc by its new name"](../CLAUDE.md#rules) — waits on: nothing
- **XE-002** The report-tree bounds are set from shapes, not blocks or real sessions; re-measure with `tools/measure_report_sizes.py` now that T5's figures and T7 to T12's blocks exist. — 2026-12-06, [the measurement](measurements/2026-12-06-report-sizes/README.md) — waits on: nothing
- **XE-009** The sample trees' figures are compared by their pixels only under the matplotlib that drew them (`RENDERED.json`), and by their sizes alone under any other, so CI on another matplotlib checks less than a host on the same one. — 2026-12-07, [the plan's Task 14](superpowers/plans/2026-12-06-wl-xeval.md#task-14-sample-report-trees-for-wlworks-and-the-build-closed) — waits on: nothing
- **XE-010** The fixtures test bans the PI's short first name as a literal; match a person by the role rule alone, as the ledger of build 1 suggested. — 2026-12-06, [the fixtures test](../tests/test_fixtures.py) — waits on: nothing
- **XE-011** The pupil baseline's basis is an engineering default; Mathôt et al. 2018 (Behavior Research Methods) is the usual source, UNVERIFIED and not in `library.bib`: verify it and add it to the lab's library. — 2026-12-06, [the plan's Task 11](superpowers/plans/2026-12-06-wl-xeval.md#task-11-block-eye_dynamics) — waits on: nothing

## Needs the rig

## Waiting on another repository

- **XE-012** The pop-out's declaration in the samples' fixtures (`tests/fixtures/xtasks/tasks/popout_search/`) is a scrubbed copy of wl-xtasks' unmerged `popout-analysis` branch (42ad8c4), and the suite's pop-out declaration test reads that branch; refresh the copy, and point CI's checkout, at wl-xtasks' main once the branch merges. — 2026-12-07, [the plan's Task 14](superpowers/plans/2026-12-06-wl-xeval.md#task-14-sample-report-trees-for-wlworks-and-the-build-closed) — waits on: wl-xtasks merging `popout-analysis`
- **XE-013** The sample trees' rig records are wl-xcon's reference sessions, run at a simulator's speed (each trial milliseconds long, `popout-standard`'s every event at one instant), so their eye and reaction-time numbers show only the tree's layout; regenerate them from wl-xpreproc's test files with real timing. — 2026-12-07, [the plan's Task 14](superpowers/plans/2026-12-06-wl-xeval.md#task-14-sample-report-trees-for-wlworks-and-the-build-closed) — waits on: wl-xpreproc's P2
- **XE-014** The staircase counts a stage's reversals across every visit to it as one path, since wl-xcon's TSK-57 resumes a stage where its staircase was, but the rig record cannot tell a resumed staircase from one restarted at the floor, so a restart would count as the staircase's own move. — 2026-12-06, [the plan's Task 9](superpowers/plans/2026-12-06-wl-xeval.md#task-9-block-staircase) — waits on: wl-xcon recording a staircase restart in the rig record
- **XE-005** `wlxe rerun` opens each file twice, once for its date and once for its run, since no reader gives a file's date alone; read the date alone once wl-preproc publishes its reader. — 2026-12-06, [the plan's Task 12](superpowers/plans/2026-12-06-wl-xeval.md#task-12-block-history-and-wlxe-rerun) — waits on: wl-preproc's P1
- **XE-015** Set `lifecycle: active` in `wl.yaml` and in wl-orchestrator's registry together, once build 1 merges; both say `scaffolded` until then, as `main` holds the skeleton alone. — 2026-12-07, [the final review's Minor 7](superpowers/plans/2026-12-06-wl-xeval.md#task-14-sample-report-trees-for-wlworks-and-the-build-closed) — waits on: the PI's merge of build 1
- **XE-016** The stage bar cannot see a person's hold or decline, a run that does not go on from the last, a trial at a chosen target position or the "first answers" setting, each of which starts or narrows the rig's window (`staircase` docstring); have wl-xcon write what the trial line needs, or the bar's numbers, so `percent_correct_stage_bar` reads them. — 2026-12-07, [the plan's Task 9](superpowers/plans/2026-12-06-wl-xeval.md#task-9-block-staircase) — waits on: wl-xcon
- **XE-017** Give `wlxe run` a public `--now` (`run()` already takes `now`), so wl-xpreproc can confirm a manifest is its own run's and not a manual `wlxe` on the same file; its daemon's host lock covers its own runs today. — 2026-12-08, [wl-xpreproc f1f5a62](https://github.com/westerberg-lab-be/wl-xpreproc/commit/f1f5a62), its suggestion, not an ask — waits on: nothing
- **XE-018** When `open_nwb` calls wl-xpreproc's P1 reader, `wlxe run` (and `rerun`, per file) exits **5** on its `ReadRefused`, printing `wlxe run: the reader refused <file>: <the error's own message>` to stderr, and exit 3 is retired with `ReaderUnpublished`; update the docstring's exit codes and `tests/test_xpreproc_contract.py` together. Decided 2026-12-08 as an engineering default and told to wl-xpreproc, whose behaviour job records wlxe's message. — 2026-12-08, [wl-xpreproc's question, its feat/nwb-reader](https://github.com/westerberg-lab-be/wl-xpreproc/tree/feat/nwb-reader) — waits on: wl-xpreproc's P1
- **XE-019** Wire `open_nwb` to wl-xpreproc's P1 reader (`wl_xpreproc/nwb/read.py`, main f2cec1a, arrived 2026-12-09) and read P2's frozen files (`docs/fixtures/nwb/v1/`, 4fd7715) in the contract tests with CI requiring them, retiring `ReaderUnpublished` and carrying XE-018's exit 5. — 2026-12-09, [wl-xpreproc docs/fixtures/nwb/README.md](https://github.com/westerberg-lab-be/wl-xpreproc/blob/main/docs/fixtures/nwb/README.md) — waits on: the PI's merge of build 1
