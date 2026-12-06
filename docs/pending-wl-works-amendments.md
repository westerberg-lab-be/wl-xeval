# Asks of wl.works

wl-xeval's asks of wl.works, written here in the requesting repository for wl.works to accept, amend or refuse,
following the lab's `pending-wl-*-amendments.md` convention. They come from wl-xeval's design
([`superpowers/specs/2026-12-06-base-analyses-design.md`](superpowers/specs/2026-12-06-base-analyses-design.md),
approved by the PI 2026-12-06) and its plan
([`superpowers/plans/2026-12-06-wl-xeval.md`](superpowers/plans/2026-12-06-wl-xeval.md), "The asks of other
repositories"). **They are asks, not builds:** each names a shape and a need, and wl.works designs its half.

**Read against** wl.works' `main` at `0889a321` (2026-12-06). "Plan 18" is
`docs/superpowers/specs/2026-08-04-plan-18-behavioural-analysis-design.md` there; sections are its own.

**What wl-xeval is.** It runs each wl-xtasks task's declared base analyses on a session's canonical NWB file once
wl-preproc has written it, and writes a report folder of numbers, figures, expectations met or not, and flags against
the animal's recent sessions, for wl.works to show. wl.works is the control plane: it triggers the run, and
wl-preproc never starts work itself (design, call 2). It is the analysis repository Plan 18 calls `wl-bhveval` (W6).

**Contract material.** The report's JSON Schemas are in `docs/schemas/*.json` (written at the plan's T4, kept current
by CI), each file's byte bound stated there as `x-max-bytes`; sample report trees will be in `docs/fixtures/reports/`
(T14). wl.works' own three asks of wl-xeval (its design for wl-xeval's reports §10, approved by the PI 2026-12-06:
one task's folder replaced alone, each metric's unit in `numbers.json`, stated bounds) were built at T4; the plan's
"The report tree" records them.

---

## W1. The trigger

**Status:** sent 2026-12-06

**What is asked.** Request wl-preproc's `behaviour` domain once a file's canonical is written: one task per declared
task name in its runs, with `task_type` keyed by the declared name, and the selected runs. Re-run on request. The
input manifest is the NWB file's path, size and mtime, unless the protocol settles a hash.

**Why:** Plan 18 §15, answer 1, rules that `task_type`'s key "is the task's declared name", and that "for behaviour,
the analysis entry point takes the same key". wl-preproc's NWB description names each run's task by that name
(`runs[].task.name`, wl-preproc `wl_preproc/contracts/nwb_description.py:159-161` at `aa743b5`), and Plan 18 §1.3
never pools different tasks, as wl-xeval reports each task within a session apart (design, call 4). Plan 18 §2.2
keys a result to its input manifest with hashes and names `(path, size, mtime)` as the fallback, a choice that
"belongs in the protocol document" (§13, item 1). The description also carries each dataset's sha256
(`checksums`, `nwb_description.py:261-271`), which the protocol may weigh. Re-running matters because a declaration's
thresholds are analysis settings, changed afterwards with the analysis re-run (design, call 5).

**Until it arrives:** nothing triggers a run. `wlxe run` is run by hand on a file's path, and its report reaches
wl.works only by hand.

## W2. A session report page

**Status:** sent 2026-12-06

**What is asked.** A page that shows each task's `report.json`:
- block statuses and reasons;
- figures;
- expectations with their basis visible: a citation resolved to its library entry, or the PI's dated words;
- flags;
- a demo marker.

Metrics become Plan 18's `behaviour_metric` rows (`<block>.<metric>`, the value, the unit from `blocks.json`) beside
the resolved commit, and figures become `file` rows of the analysis kind.

**Why:** the PI picked what people see on wl.works (design, Goals 5). Plan 18 §5.1 makes metrics "rows -- name, value,
unit -- hanging off a result", their vocabulary "declared by the analysis", with the commit recorded so a rename reads
as a series ending; §8 gives `behaviour_metric` (`resultId`, `name`, `value`, `unit`) and on `file`, "`kind` gains
`'analysis-figure'`" (§5.2). An expectation's basis is a paper, the PI's own rule, or an engineering default, and a
reader must see which. A demo is never an animal's data (wl.works' own
`docs/superpowers/specs/2026-12-06-demo-marking-design.md`).

**Until it arrives:** the report tree is read from disk, and wl-xeval's sample trees (T14) show its shape.

## W3. A history page

**Status:** sent 2026-12-06

**What is asked.** A page per animal per task with day, week, month and year views, and training steps marked from
the history block's markers.

**Why:** the PI asked to see an animal's course on each task over time (design, Goals 5). Plan 18 §5.3 ships
cross-session aggregation "over `behaviour_metric` only", which is the series this page draws. The task page's "Data
collected" (`docs/superpowers/specs/2026-11-20-task-pages-design.md` §7) counts runs, sessions and animals per task,
and links each session; this page would sit beside it.

**Until it arrives:** wl-xeval's `history` block (the plan's T12) draws the same series as a figure in each report.

## W4. Flags

**Status:** sent 2026-12-06

**What is asked.** Flags on the session and animal pages, with optional email, off by default, the recipients chosen
in wl.works.

**Why:** a flag says a session departs from the animal's recent pattern on the same task, in the same area (design,
Goals 5 and call 7). The design leaves email optional and off by default, and who receives it is a choice for the
place that holds the lab's people, which is wl.works.

**Until it arrives:** flags are written in each `report.json` and drawn in its figures, and nobody is told.

## W5. The seam

**Status:** sent 2026-12-06

**What is asked.** Treat expectation results and flags as evidence. Plan 18 §6's `session_run_behaviour_assertion`
remains a person's conclusion, and nothing wl-xeval writes fills it.

**Why:** Plan 18 §6: "metrics are evidence, the verdict is the conclusion", the assertion is "an authored record with
a real actor", and "absence of a row means no judgment was made". An expectation not met is evidence a person weighs,
not a verdict on the run.

**Until it arrives:** nothing to do on wl-xeval's side; it writes no verdict.

## W6. The name

**Status:** sent 2026-12-06

**What is asked.** Read `wl-bhveval` as `wl-xeval` in Plan 18 and `docs/ops/waiting-on.md`.

**Why:** Plan 18 §9.3 (lines 680 and 692), and `waiting-on.md` (lines 284, 503 and 629), name the
analysis repository `wl-bhveval`, which "does not exist yet" (`waiting-on.md:503`). It exists now as
`westerberg-lab-be/wl-xeval`. wl-orchestrator's registry carries `wl-bhveval` as an alias of wl-xtasks
(`registry/packages/wl-xtasks.yaml:3`), which wl-xeval's T0 left unchanged, so a reference to the old name still
resolves; wl-xeval is registered under its own name only.

**Until it arrives:** both names are in use, and this file says they are one repository.
