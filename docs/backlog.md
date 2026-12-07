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

**Next free ID: XE-008.**

## Brainstorms queued for the PI

## Features not yet planned


## Deferred defects

- **XE-003** `declaration.check` does not refuse an expectation's `min_n` on a metric with no count; the run judges it `not_evaluable`, saying so, every session. — 2026-12-06, [the plan's Task 6](superpowers/plans/2026-12-06-wl-xeval.md#task-6-expectations-flags-and-the-animals-past) — waits on: nothing
- **XE-006** A history's numbers rest on every earlier report, which the manifest's inputs do not list (a long history would outgrow its bound), so a history made stale by a re-run earlier report cannot be told from its inputs; wl.works' oldest-first re-run is the remedy. — 2026-12-06, [the plan's Task 12](superpowers/plans/2026-12-06-wl-xeval.md#task-12-block-history-and-wlxe-rerun) — waits on: nothing

## Debt

- **XE-001** `mutation_gate.py --by-time` reads wl-xcon's sweep weights path, which wl-xeval does not hold, so it refuses until wl-xeval measures its own (wl-xcon's `tools/sweep_weights.py`, not copied). — 2026-12-06, [the gate's provenance](../tools/mutation_gate.py) — waits on: a nightly sweep long enough to need shards
- **XE-007** The package's prose (docstrings, the docs, `ReaderUnpublished`'s message and the asks file's name `pending-wl-preproc-amendments.md`) still names wl-preproc, renamed wl-xpreproc; only the import name, the checkout, the pin and CI moved. — 2026-12-07, [the rename's commit, "Read wl-xpreproc by its new name"](../CLAUDE.md#rules) — waits on: nothing
- **XE-002** The report-tree bounds are set from shapes, not blocks or real sessions; re-measure with `tools/measure_report_sizes.py` once T5's figures and T7 to T12's blocks exist. — 2026-12-06, [the measurement](measurements/2026-12-06-report-sizes/README.md) — waits on: T5 and T7 to T12

## Needs the rig

## Waiting on another repository

- **XE-005** `wlxe rerun` opens each file twice, once for its date and once for its run, since no reader gives a file's date alone; read the date alone once wl-preproc publishes its reader. — 2026-12-06, [the plan's Task 12](superpowers/plans/2026-12-06-wl-xeval.md#task-12-block-history-and-wlxe-rerun) — waits on: wl-preproc's P1
