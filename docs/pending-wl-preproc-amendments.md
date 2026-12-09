# Asks of wl-preproc

wl-xeval's asks of wl-preproc, written here in the requesting repository for wl-preproc to accept, amend or refuse,
following the lab's `pending-wl-*-amendments.md` convention. They come from wl-xeval's design
([`superpowers/specs/2026-12-06-base-analyses-design.md`](superpowers/specs/2026-12-06-base-analyses-design.md),
approved by the PI 2026-12-06) and its plan
([`superpowers/plans/2026-12-06-wl-xeval.md`](superpowers/plans/2026-12-06-wl-xeval.md), "The asks of other
repositories"). **They are asks, not builds:** each names a shape and a need, and wl-preproc designs its half.

**Read against** wl-preproc's `main` at `aa743b5` (2026-12-06, "the demo marking"). Every file and line below is at
that commit. wl-preproc is to be renamed wl-xpreproc (decided 2026-12-06; its `wl.yaml:169` and
`docs/CHECKPOINT.md:17`). wl-xeval writes the package name in one place, `wl_xeval/preproc.py`'s `PREPROC`, so the
rename costs it one line (P5).

**Why wl-xeval asks at all.** It reads wl-preproc's canonical NWB files and runs each wl-xtasks task's declared base
analyses on them. Its rule is to **read, never recompute**, what wl-preproc computes: saccades and microsaccades from
its offline detections, eye quality from its tables, unit metrics from its metrics (design, call 1). wl-xeval only
reads the NWB file and writes only under its own reports root, so a failing analysis never blocks or alters
preprocessing or the record.

---

## P1. A published NWB reader

**Status:** sent 2026-12-06; delivered 2026-12-09 on wl-xpreproc main f2cec1a (`wl_xpreproc/nwb/read.py`: `layout_of`, `read_identity`, `read_session`, `read_series`; layout 1 only; anything unstamped raises `ReadRefused`). Published as `nwb-reader`, with `nwb-session` provisional. Wiring it is XE-019.

**What is asked.** A module that opens a canonical NWB file and returns plain data, for example
`wl_preproc/nwb/read.py`. It should be importable without DataJoint, spikeinterface or numba, and published in
wl-preproc's `wl.yaml` as a `python-model`, with `nwb-session` moved to `provisional` for what the reader covers. It
would return:
- the description's identity: `montage_id`, `activation_id` and `supersedes_activation_id`
  (`wl_preproc/contracts/nwb_description.py:59-78`, `Identity`), and the description's `demo` (`:351`, `DemoInfo`);
- the runs, blocks, trials and conditions as the file writes them;
- the task events with their numeric codes (`/intervals/task_events`, `wl_preproc/nwb/intervals.py:216`);
- the rig record's `controls`, `parameter_changes`, `stimuli` and `stimulus_objects` (`wl_preproc/nwb/rig_record.py`:
  `stimuli` at 67, `stimulus_objects` at 113, `parameter_changes` at 251, `controls` at 316);
- each `(detector, trace)` table of detections with its `MEASUREMENTS` columns (`wl_preproc/nwb/eye_events.py:15`,
  and `add_detections` at 53, one `TimeIntervals` per detector per trace);
- the pupil series with their unit (`unit="pixels"`, `wl_preproc/nwb/eye.py:86`), and the validity intervals
  (`eye_validity_{eye}`, `wl_preproc/nwb/eye.py:118`).

wl-xeval calls it from that one module and keeps its names.

**Why:** wl-preproc publishes no reader. Its `nwb-session` artifact is `stability: planned` and says "nothing should
be built against its structure yet" (`wl.yaml:804-812`). Its own code reads its files only through `h5py` for its own
purposes (`wl_preproc/nwb/correct.py:92`, `wl_preproc/nwb/checksums.py:44`). wl-xeval's design reads "through its own
published readers, not by guessing the file layout", so without a reader it can analyze no canonical file.

**Until it arrives:** `wl_xeval.preproc.open_nwb` (the plan's T2) raises `ReaderUnpublished`, whose message names
this ask (P1). For tests and sample reports only, wl-xeval builds its session model from a rig session folder
through wl-preproc's own database-free readers: `events.rigruns.read_rig_runs` (`wl_preproc/events/rigruns.py:367`),
`events.rigtrials.read_rig_trials` (`rigtrials.py:312`), `events.rigsession.read_rig_session` (`rigsession.py:191`),
`contracts.events.decode_stream` (`contracts/events.py:311`) and `events.assemble.assemble` (`assemble.py:87`). Every
report built that way says its source is `"rig_record"`.

## P2. Test files

**Status:** delivered 2026-12-09 on wl-xpreproc main (frozen in 4fd7715): `docs/fixtures/nwb/v1/<case>/` (one `.nwb`, `expected.json`, `inputs.json` each), published as `nwb-test-files` (stable). The grafted cases carry pupils but no gaze. Read them in XE-019.

**Status:** sent 2026-12-06

**What is asked.** Canonical NWB files built by wl-preproc's builder (`wl_preproc/nwb/build.py`) from wl-xcon's
fuzzed sessions (`tools/fuzz_sessions.py`) and its reference sessions, with eye recordings from wl-preproc's `synth`
(`wl_preproc/synth/ohdpi.py`), so that the detectors ran. They would be published as a versioned `test-fixture`
artifact, never edited once published, as its saccade fixtures are. The set includes:
- one demo;
- one replacement canonical (one whose `supersedes_activation_id` is set);
- one session with two montages.

**Why:** wl-xeval's contract tests must read real canonical files through P1's reader, and CI must require them, or
the reader's contract is untested where it is used. wl-preproc already publishes fixtures this way:
`saccade-detector-fixtures`, `kind: test-fixture`, "Versioned, and never edited once published" (`wl.yaml:785-802`,
the phrase at 799). The demo, the replacement and the two montages are the inputs most likely to be miscounted: a
replaced canonical must be counted once in an animal's history, two montages' files kept apart, and a demo left out
of history (the plan's Review Focus, items 1 and 2).

**Until it arrives:** neither the fuzzed nor the reference sessions carry an eye tracker's recording, so they have no
offline detections. wl-xeval attaches synthetic detections and pupil traces with known ground truth
(`sim.with_synthetic_eye`), labeled as its stand-in. When P2's files exist, the contract tests read them through
`open_nwb`, and CI requires them.

## P3. The behaviour job (its §11.4, Plan 18b)

**Status:** sent 2026-12-06; accepted 2026-12-07 (wl-xpreproc's design
`docs/superpowers/specs/2026-12-07-behaviour-job-design.md` on its branch `spec/behaviour-job`,
`998507a`). What it relies on from `wlxe` (exit 3 for `ReaderUnpublished`; `--commit`,
`--xtasks-commit` and `--library`; `x-max-bytes` in the exported schemas; `manifest.json`'s per-task
status rows; the identifier's lock) is pinned by `tests/test_xpreproc_contract.py`: changing any
of it is an ask of them. Their ask of us, whether a side tree's report can read the live tree's
past, is answered by `wlxe run --past-from DIR` (`wl_xeval/runner.py`'s docstring): history reads
DIR, the report is written under `--reports` and says `side: true`, nothing is written or locked in
DIR, and a side report is never read as past. Its history shows DIR's past and then this session
marked partial (`history`'s docstring). It raises no flags (the PI, 2026-12-07): flags come from
full-session reports, and its report says "flags are not raised on a report covering only some runs".

**What is asked.** wl-xeval is the analysis repository that wl-preproc's §11.4 and wl.works' Plan 18 call
`wl-bhveval`. The `behaviour` domain would:
- run `wlxe run` in its own environment, a process apart from the NWB build, so that a failure touches no file and no
  table;
- report the resolved SHAs of wl-xeval and wl-xtasks;
- return the report folder as host, share and path.

wl-preproc's §6.7 session-level "behavioural summary (trials, hit rate, RT distribution, per block)" would be
wl-xeval's, so it is not built twice. Eye quality (tracking-loss %, blink rate, calibration residual) stays
wl-preproc's, and wl-xeval reads it.

**Why:** wl-preproc's design gives the `behaviour` domain to "Per-task behavioural analysis. Pulls `wl-bhveval` from
GitHub, reports the **resolved commit SHA it actually pulled**"
(`docs/superpowers/specs/2026-08-12-wl-preproc-design.md` §11.4, line 1287), and places 18b "Post-January", needing `wl-bhveval`, "which does not exist yet" (line 1346). The
domain is already in its action list (`wl_preproc/responder/actions.py:63`), with no stage behind it. Its §6.7
(line 762) lists the behavioural summary beside eye quality among the session-level enrichments, which would
duplicate wl-xeval's `behavior_summary` and `reaction_times` blocks. A task's analysis reads wl-xtasks as well as
wl-xeval, so both SHAs are the provenance. wl-orchestrator's registry keeps `wl-bhveval` as an alias of wl-xtasks
(`registry/packages/wl-xtasks.yaml:3`), and wl-xeval is registered under its own name.

**Until it arrives:** `wlxe run` is run by hand, or by a test, on a file's path. Nothing triggers it, and no report
reaches wl.works except by hand.

## P4. Phase 2: the neural data

**Status:** sent 2026-12-06

**What is asked.** For wl-xeval's neural blocks, which are gated on these:
- the NWB units table with Siegle et al.'s metrics [@siegle2021survey]. Its `QualityMetrics.Cluster` holds five today
  (`firing_rate, snr, presence_ratio, isi_violation, amplitude_cutoff`; `wl_preproc/schema/ephys.py:497-507`); its
  §6.5 also names isolation distance, L-ratio, d-prime, nearest-neighbor metrics and drift;
- each unit's templates and peak channel;
- per-channel quality;
- each unit's insertion and area;
- receptive fields from an `rf_map` run (its §6.8), with their significance.

**Why:** wl-xeval reads unit metrics and never recomputes them (design, call 1). wl-preproc's §6.5 plans them
("`spikeinterface.qualitymetrics`: ISI violations, presence ratio, amplitude cutoff, SNR, isolation distance,
L-ratio, d-prime, nearest-neighbour metrics, drift metrics", line 684), and its §6.7 plans waveform metrics and
per-channel quality (lines 741-762). Its §6.8 lists `rf_map` as feeding "RF estimation" (line 772), and §6.9 plans
"bootstrap significance so units without a real RF are flagged rather than fitted to noise". The PI's ruling
(2026-12-06) is that a target-in versus distractor-in comparison uses a receptive-field mapping run in the same
session, and that neural comparisons are with the same animal in the same brain area. That needs each unit's area.
Spike sorting, and the NWB's units, wait on the compute machine (`wl.yaml`, `status`).

**Until it arrives:** the neural blocks are not built. Each is registered needing `"units"` (and `"rf"`), and on
today's files reports `skipped` with the reason naming this ask, never empty numbers. They start only when
`nwb-session` is `provisional` or `stable` for units, P1 returns these, and P2's files include sorted units.

## P5. Questions

**Status:** sent 2026-12-06; answered 2026-12-06 (wl-preproc `d0c19d1`)

**The answer:** (1) every run lies whole in one canonical: montage bounds are run numbers, and a bank change in a run
puts the boundary after it, so wl-xeval takes each run whole from the one file. (2) Area is per insertion
(`gather.py` `area_from`: the latest assignment, else the target, else `"unknown"`, written as the electrode group's
and the electrode's `location`); units will carry their probe's area, and a per-unit depth-resolved area is not
designed. (3) The import name is `wl_xpreproc`; the `wl_preproc` shim stays until wl-xcon, wl-phantom and wl-xeval
have switched.

**What is asked:**
1. **Can one run's trials be split across two canonical files at a montage boundary?** Our reading of the montages
   design is no: "A move inside a run leaves the run in the earlier montage", and a selection change inside a run puts
   the boundary after that run (`docs/superpowers/specs/2026-11-24-montages-design.md` §4.3, lines 130-140). Is that
   true of every canonical, so that wl-xeval may take each run whole from one file?
2. **Which area does a unit carry?** The description gives each probe its `target` and `assignment` (the latest
   `insertion_area_assignment`), and `area_from` says which one the file's area label came from
   (`wl_preproc/contracts/nwb_description.py:291-304`; the request's `target` and `area_assignment` at
   `wl_preproc/contracts/protocol.py:233-234`). Will a unit carry its probe's area as `area_from` says, the
   assignment, else the target?
3. **When `wl-xpreproc` ships, what is the import name?** We were told it keeps a `wl_preproc` shim for one release.
   wl-preproc's source at `aa743b5` says only that the rename was decided (`wl.yaml:169`). Which name, and which
   release drops the shim?

**Why:** each answer changes what wl-xeval reads. (1) decides whether a task's slice of a session may span two files;
(2) decides the area a neural comparison groups by, under the PI's same-animal, same-area ruling; (3) decides the one
line, `PREPROC = "wl_preproc"` in `wl_xeval/preproc.py`, and when it must change.

**Until it arrives:** (1) wl-xeval takes each run whole from the one file that holds it, as the montages design
reads; (2) no neural block is built (P4); (3) `PREPROC` stays `"wl_preproc"`, which the shim keeps working.
