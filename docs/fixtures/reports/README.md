# Sample report trees

Written by `tools/sample_reports.py`, never by hand; `tests/test_samples.py` holds them to it.
Each is `<subject>/<identifier>/` as the plan's "The report tree" describes, read by wl.works.
Every report is stamped 2027-01-15T12:00:00+00:00; no commit is recorded (a real run records both).
The figures are drawn in DejaVu Serif, the lab's fallback serif (`RENDERED.json`).

- `popout-standard`: the pop-out's declaration on wl-xcon's `popout-standard` record (3 trials) with synthetic eye events: every block runs, each expectation is not evaluable for too few trials, and each watched metric has a flag note. The record ran at a simulator's speed with its clock not fitted (every event at one instant), so its eye and reaction-time numbers show only the layout.
- `reference-mac`: the same on the `reference-mac` record (5 trials, each a few milliseconds long); written first, so neither pop-out sample is the other's past (the tool's `RIG_SAMPLES` says why).
- `fuzzed-c3fuzzblfo8er8`: a fuzzed session (78 trials) under a test declaration: blocks that ran, were skipped for their needs or as wl-xonline's, and failed (with every metric null and the traceback in its notes); expectations met, not met and not evaluable.
- `sim`: six synthetic sessions and a demo of one animal on one task: the sixth's percent correct is flagged against the five before it, its trial count is a flat history (a flag note), and the demo is compared with nothing. Only the sixth has synthetic eye events, so it alone shows the eye blocks and reaction times on trials of a realistic length.
