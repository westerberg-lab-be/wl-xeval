# Pitfalls

The failure modes this package is designed against, each with where it was learned. A lesson that
would cost the next session something to rediscover goes here, in the commit that learns it.
Inherited from wl-xcon at T0 (2026-12-06), where each cost something first.

## P1. A neighbor's checkout that is not there reads green

The tests read wl-preproc, wl-xtasks and wl-xcon from checkouts (`tests/conftest.py`). A missing
checkout skips the tests that need it, and a skipped contract test passes a build that checked
nothing: wl-xcon's codec round-trip skipped for five days with three encoder mutations surviving
(its `tests/conftest.py`, 2026-09-05). CI sets `WLXE_REQUIRE_PREPROC`, `WLXE_REQUIRE_XTASKS` and
`WLXE_REQUIRE_XCON` to `1`, which turns each skip into a failure. Keep them set in every job that
runs the suite, the mutation jobs included: a sweep's baseline with the contract tests skipped
proves less than it appears to.

## P2. The mutation harness's exit code is not its verdict

`tools/mutate.py` has been wrong seven times in wl-xcon, once reporting `caught` on a function for
as long as it existed because it had inserted the mutation into the parameter list and the
`SyntaxError` did the reporting. `N failed` is a test noticing; `N errors in 0.8s` is not. Read the
output. Never run the suite, edit a test or `git add` while a sweep is in flight: the module on
disk is neutered.

## P3. "navy" is not the lab's navy

`"navy"` in matplotlib, CSS or SVG is `#000080`, a bright royal blue. The lab's navy is `#030711`,
written by hex, and the two navies before it are retired (CLAUDE.md names them; they are not
written here because `tests/test_skeleton.py` refuses them anywhere under `docs/`, as it refuses
the word "navy" passed as a color in the package).

## P4. A README is not a registry

A package's stage is what `wl-orchestrator/registry/` says. A neighbor's README or manifest has
been wrong about what it holds (wl-xcon's CLAUDE.md: the event codec was found frozen in
wl-preproc after a manifest said nothing was allocated). Read the neighbor's source before
specifying against it.

## P5. A neighbor's checkout that is there may not be at the pin

`tests/conftest.py` takes `../wl-xpreproc` first, whatever it has checked out. On 2026-12-06 (T2)
the laptop's `../wl-preproc` (as it was then named) was on a feature branch (`feat/auto-reclaim`,
`df87f9c`), not the commit `wl.yaml` pinned (`aa743b5`), and the suite went green on it: a pass
there says nothing about the pin. Point `WLXE_PREPROC` at a checkout of the pin (a worktree of it,
or `git archive` of it) when the result matters; CI checks out the pin itself. wl-xpreproc's
readers import `wl_sync`, so the local `.venv` needs wl-sync at the commit wl-xpreproc's
`pyproject.toml` pins, as CI installs it.

## P6. A hand-break restored within a second can leave its bytecode behind

Python's cached bytecode is checked against the source's size and mtime to the second. A
hand-break that swaps a same-length piece of text (`return 3` for `return 1`) and is restored
within the same second leaves the mutated `.pyc` valid, so every later run imports the break: on
2026-12-06 (T4) a scratch copy's baseline went red on a restored `cli.py`. Run hand-breaks with
`PYTHONDONTWRITEBYTECODE=1`, and clear `__pycache__` in the copy first.

## P7. The exported schemas depend on pydantic's version

`docs/schemas/` is exported from the models by pydantic, whose JSON Schema output can change
between releases with no change to a model; CI diffs a fresh export against the committed files.
So CI exports with one pinned pydantic (`SCHEMA_PYDANTIC` in `.github/workflows/ci.yml`, 2.14.4,
the version T4 exported with), in a venv of its own, while the tests run on the newest pydantic
allowed (T5, 2026-12-06). Export locally with that version
(`.venv/bin/python -c "import pydantic; print(pydantic.VERSION)"`); to move it, re-export with
the new version and commit both in one commit.

## P8. wl-style's matplotlib style writes a different ink

wl-style's `07-figures/westerberg-lab.mplstyle` sets text to `161F2E`; the lab's stated body ink
(BRAND.md §2, the PI's global instructions) is `#16202E`, and figures here use that: the mplstyle's
value is wl-style's own discrepancy, not a second ink (T5, 2026-12-06).

## P9. A block module and `blocks` import each other

A block module imports `Metric`, `Figure` and `BlockResult` from `wl_xeval.blocks`, and `blocks`
imports each block module at its end to fill `BLOCKS`. Read `blocks` first and the circle closes;
read a block module first and `blocks` meets it half-defined and fails with an `ImportError`. So the
package's `__init__` imports `blocks` before anything else can be read, and
`tests/test_behavior_summary.py` imports the block first in a fresh interpreter to hold it there.
A block module imports matplotlib inside the functions that draw, never at its top, or importing
`blocks` would load it (wl-xonline's ask XE4) (T7, 2026-12-06).


## P10. A figure's first layout is not its last

matplotlib's constrained layout is made before a figure's tick labels exist, and the next layout,
with them, moves the axes; each later one moves them less, by fractions of a pixel that the edges
of a translucent band still show. So a figure rendered twice gave two PNGs (wl-xonline's XO-008,
found on `ea73276b`), and the polish check measured a different layout from the one written.
`figures.settle` lays a figure out until its axes stop moving by a thousandth of a pixel, puts them
exactly there, and keeps that layout; `render_png` and `polish_problems` both settle first. **A
figure is settled once**: draw everything before it is first rendered or checked, since a title
added afterwards gets no room. What is kept is each axes' room from the layout, not the box a fixed
aspect (`imshow`) shrinks it to inside that room, which drawing redoes the same way (T12, 2026-12-06).
