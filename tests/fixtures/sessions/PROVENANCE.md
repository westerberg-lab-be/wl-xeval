# Provenance of the session fixtures

Copied 2026-12-06 (wl-xeval's T2) from wl-xcon's `paradigms` worktree,
`.superpowers/paradigms/for-preproc/`, a git-ignored folder there. The sessions were written by
wl-xcon's branch `paradigms` at commit `f9be72dd`, as the note below says. Copied byte for byte,
then scrubbed as below: `fuzz/`, `popout-standard/`, `reference-mac/`, `reference-wh-dws0/` and
`mixed-old-new-runs.jsonl`. Not copied: `make_reference.py`, the script that wrote the two
reference sessions. It stays in wl-xcon's worktree, and the note below names it.

**Scrubbed 2026-12-06 (wl-xeval's T3), because wl-xeval is public.** Three replacements, made as
plain text substitutions on the copied bytes, and nothing else changed: every word, clock row and
number is as wl-xcon wrote it.
- **Home folders became a placeholder root.** The user's home folder at the head of a path (the
  macOS one under `Users`, the Linux one under `home`, and the `~/` of the note below) now reads
  `/placeholder-root/`; the rest of each path is kept. 18 paths in the records (`task_file`,
  `allocation`, `versions.allocation` and the preflight's "bounded config" line in `runs.jsonl`,
  `versions.bounds` in `config.json`) and 3 in the note.
- **The box actor's typed name became a role.** Each actor `{"kind": "box", "name": <name>}` (63,
  in `runs.jsonl`, `controls.jsonl`, `warnings.jsonl`, `welfare_notes.jsonl` and
  `mixed-old-new-runs.jsonl`, `by` and `acknowledged_by`) now names `"experimenter"`, and each
  `stopped_because` line that quotes it (5) reads `stopped by experimenter (box, unverified)`. The
  fuzzed sessions' actor, `"fuzz"`, is the fuzzer's and was kept.
- The two machines' paths now share the one root, so the paths no longer say which machine wrote
  them; the note below says so for each session.

**Scrubbed again 2026-12-07 (the final review's Minor 2).** `mixed-old-new-runs.jsonl` held a
host's scratch folder at the head of 6 paths (`task`, `task_file` and the preflight's "bounded
config" line, in each of its 3 runs); that head now reads `/placeholder-root/` too, the rest of
each path kept.

`tests/test_fixtures.py` fails if the head of a macOS or Linux home folder, or of a host's
private temporary folder, an actor that is not a
role, or a name of the person this repository's `LICENSE` names appears under `tests/fixtures`,
this file included.

The paths written inside the records (a task's file, a subject's bounds) were the machines' that
wrote them. Nothing here reads them.

The note that came with them, wl-xcon's `README.txt`, follows verbatim but for the replacements
above.

---

```
Session records from wl-xcon branch "paradigms", commit f9be72dd, for wl-preproc's reader (backlog XC-619).
Each was read back by wl-preproc's read_rig_runs (wl_preproc.events.rigruns) at
/placeholder-root/GitHub/wl-preproc-worktrees/main-b7c0238.

popout-standard/
  The pop-out (popout_search.py) run from its "standard" config through Service, as
  tests/test_popout_paradigm.py::test_a_popout_run_from_standard_records_it does it; the run
  was stopped at the 4th drain (3 trials). Session folder: sessions/2027-01-14_01/ (xcon/ holds
  runs, trials, trial_starts, words, clock, controls, warnings, welfare_notes, config.json),
  animal REFERENCE.  read_rig_runs(sessions/2027-01-14_01, "REFERENCE"): 1 run, problems: none.

mixed-old-new-runs.jsonl
  runs.jsonl of the fix wave's test (tests/test_config_record.py::
  test_a_session_resumed_across_the_upgrade_reads_old_and_new_rows, case old=0): run 0 in the
  old form (path in "task", no new fields), runs 1 and 2 in the new form.
  read_rig_runs on a folder holding xcon/runs.jsonl alone ("REFERENCE"): 3 runs, problems: none.

fuzz/
  tools/fuzz_sessions.py 3 none 0 (PYTHONHASHSEED=0): three randomized sessions, one per
  c3fuzz* folder, each task/2027-01-14_01/xcon/ plus sent_codes.json and the task file.
  read_rig_runs(task/2027-01-14_01, "A") on each of c3fuzzblfo8er8, c3fuzzdmpt52j8,
  c3fuzzmqar0dl2: 1 run each, problems: none.

Reference sessions for the lab-time reader (2026-12-05): real, closed sessions on wl-xcon's rig path,
outside the test suite's seams. Script: make_reference.py (beside this file; run from a wl-xcon
checkout as `python make_reference.py OUT 5 70`). The pop-out (wl-xtasks paradigms 31d7beb) from its
"standard" config through wl_xcon.service.Service; no conftest, no WLX_HOST_CLOCK, no injected wall
or host clock, so hostclock read the real host. Card and pump are Service's defaults, the simulators
(dio.Simulated, welfare.Simulated) -- this commit has no `syncbox` module or `--sync-box` flag; the
simulated card is what `wlx taskd` builds. The open accepted every warning service.open_warnings
offered. Stop pressed at the run's 6th drain (5 trials), then 70 s between runs (a pass each 0.5 s)
so a pair falls due, then the end as the page sends it: runs ended and head released, the return
typed 2 s later; the session closed. Animal REFERENCE, rig_fixed, direct, training.
Session folder sessions/2026-12-05_01/ in each (xcon/ holds clock, runs, trials, trial_starts,
words, controls, warnings, welfare_notes, config.json).

reference-mac/
  commit f9be72dd, host: this Mac (macOS, no chronyd).  sync.source seen: "none" (synchronized
  null) on all three rows; the open offered and accepted "host clock".  clock.jsonl: open, pair,
  close -- close row present.  Trials: 5 (1 correct, 3 abort, 1 no_fixation).
  read_rig_runs(sessions/2026-12-05_01, "REFERENCE"): 1 run, problems: none.
  Lab-time reader: not on wl-preproc main (only on feat/lab-time), so not run.

reference-wh-dws0/
  commit f9be72dd (rsync copy at /placeholder-root/wl-build-e/paradigms-ref/, wl-xtasks link to its copy of
  31d7beb), host: wh-dws0 (Fedora, chronyd), /placeholder-root/wl-build-e/venv Python 3.14.8, over SSH, no display.
  sync.source seen: "chrony" (synchronized true) on all three rows; the open offered no "host clock"
  warning (only "default calibration").  clock.jsonl: open, pair, close -- close row present.  The
  pair carries chrony's held reading (read_at = the open's, ~60 s old, under
  HELD_CHRONY_MAX_AGE_S 120) with offset null, as designed (XC-610).  Trials: 5 (5 correct).
  read_rig_runs(sessions/2026-12-05_01, "REFERENCE"): 1 run, problems: none.
  Lab-time reader: not on wl-preproc main, so not run.
```
