"""wl-xeval: each wl-xtasks task's base analyses, run on a session once wl-preproc has written it.

The plan is `docs/superpowers/plans/2026-12-06-wl-xeval.md`; the design,
`docs/superpowers/specs/2026-12-06-base-analyses-design.md`.

**`blocks` is imported here, first**, so that importing any module of the package (a block's own
included) reads `blocks` before any block module: `blocks` registers each block at its end, and
each block module imports `blocks`' names (`wl_xeval/blocks.py`'s docstring). Neither wl-preproc
nor matplotlib is loaded by it (wl-xonline's ask XE4).
"""

__version__ = "0.0.1"

from wl_xeval import blocks as _blocks  # noqa: E402, F401
