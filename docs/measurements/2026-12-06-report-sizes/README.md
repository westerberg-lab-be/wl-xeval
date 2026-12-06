# Report-tree file sizes, 2026-12-06

What the report tree's byte bounds (`wl_xeval/report.py`, `BOUNDS`) are set from. wl.works asked for
stated bounds (its design for wl-xeval's reports, section 10, approved by the PI 2026-12-06); its
plan 18b sets the cap it pulls report files under from these.

- **Tool:** `tools/measure_report_sizes.py`, run as
  `.venv/bin/python tools/measure_report_sizes.py --preproc <wl-preproc at aa743b5> sizes.json`.
- **Where:** the PI's Mac (macOS 27.3, arm64), Python 3.13.9, pydantic 2.14.4, numpy 2.5.5,
  matplotlib 3.11.2, wl-preproc at `aa743b5`, wl-xeval at T4 (`build-1`).
- **Result:** `sizes.json`, beside this file.

**What it is a measurement of.** No block exists yet, so each file is measured in the largest shape
the plan gives its kind, written by `report.dump`, filled from the fixture sessions where they hold
the values. The counts (5,000 trials, 12 blocks, 30 expectations and so on, listed in `sizes.json`
under `assumptions`) are assumptions chosen large, not the lab's sessions: none has been recorded
in this format yet. A figure is drawn by matplotlib's Agg, not by T5's `render_png`, which is not
written.

| File | Measured | Bound | Headroom |
|---|---|---|---|
| `manifest.json` | 57,477 bytes | 256 KiB | 4.5x |
| `report.json` | 86,005 bytes | 256 KiB | 3x |
| `numbers.json`, `reaction_times`' per-trial table at 5,000 trials | 213-228 bytes a trial, 1.1 MB | 8 MiB | 7x |
| `numbers.json`, a session's whole trials table at 5,000 trials | 341-1,202 bytes a trial, 6.0 MB | 8 MiB | 1.4x |
| a figure PNG, 6.5 x 4.5 in, 5,000 points | 184,129 bytes at 150 dpi, 405,585 at 300 | 2 MiB | 5x |

Every bound is an **engineering default**. A file over its bound is refused whole, naming the bound,
never cut. Re-measure when the first blocks (T7 to T12) and T5's figures exist, and when real
sessions are analyzed.
