"""Flags: a session's metric set against the animal's recent sessions, by a robust z.

The plan's "Expectations and flags". `flag` takes the last `window` past values (the caller hands
only those of the same block version, oldest first: `Past.values`), their median, and their scale,
`MAD_SCALE` times the median absolute deviation. `z = (value - median) / scale`, and the session is
flagged when `|z| > threshold`. It returns a note instead of a flag (the plan's Review Focus 3, so a
flag does not cry wolf) when the value is missing, when fewer than `min_sessions` past sessions are
in the window ("4 past sessions, needs 5"), when the scale is 0 ("flat history: ..."), and when
`|z|` is within the threshold (so a reader sees each watched metric was compared, and how far it
was). `window`, `threshold` and `min_sessions` are the declaration's settings (`FlagSettings`; the
defaults are engineering defaults, `declaration.py` says), laid per block by `watched`.

`MAD_SCALE`, 1.4826, makes the median absolute deviation estimate the standard deviation of normal
data (1 / the 0.75 quantile of the standard normal, 1 / 0.6745); an engineering default, the robust
z's usual constant, not a claim that a metric is normal.

**The comparison group** (spec, call 7; the PI, 2026-12-06): a behavior metric is compared with the
same animal's sessions on the same task, whatever the probe (`past.read_past` reads exactly those).
A neural metric is compared with the same animal in the same brain area, which is per insertion
(wl-preproc's answer to P5, its `d0c19d1`). The past reports carry no area until the neural blocks
exist (the plan's phase 2, Task N1, waiting on wl-preproc's P4), so a declaration watching a metric
of a block that needs `NEURAL_NEEDS` is refused by the runner (`runner.Unwired`), never compared
across areas.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from wl_xeval.declaration import Declaration, FlagSettings
from wl_xeval.expectations import shown
from wl_xeval.report import FlagResult

__all__ = ["MAD_SCALE", "NEURAL_NEEDS", "flag", "watched"]

#: The median absolute deviation times this estimates a normal standard deviation.
MAD_SCALE = 1.4826
#: A block needing any of these gives neural metrics, compared only within one brain area.
NEURAL_NEEDS = frozenset({"units", "rf"})


def watched(declaration: Declaration) -> list[tuple[str, FlagSettings]]:
    """Each watched metric (`<block>.<metric>`), once, in the order first named (the declaration's
    `flags.watch`, then each block's), with its settings: the declaration's, with those its own
    block's `flags` set laid over them. A metric's settings are its block's, wherever it is
    watched from."""
    own = {use.name: use.flags for use in declaration.blocks if use.flags is not None}
    names = [*declaration.flags.watch, *(metric for use in declaration.blocks if use.flags is not None
                                         for metric in use.flags.watch)]
    result = []
    for metric in dict.fromkeys(names):
        settings, mine = declaration.flags, own.get(metric.partition(".")[0])
        if mine is not None:
            settings = settings.model_copy(update={field: getattr(mine, field)
                                                   for field in mine.model_fields_set})
        result.append((metric, settings))
    return result


def _sessions(count: int) -> str:
    return f"{count} past session" + ("" if count == 1 else "s")


def _flat(values: list[float], median: float) -> str:
    if len(set(values)) == 1:
        return f"flat history: every past value was {shown(values[0])}"
    return (f"flat history: the median absolute deviation of the {len(values)} past values is 0 "
            f"(their median is {shown(median)})")


def flag(metric: str, value: float | None, history: Sequence[tuple[str, float]],
         settings: FlagSettings) -> FlagResult | str:
    """`metric`'s `value` this session against the last `settings.window` of `history`
    (`(identifier, value)`, oldest first): a `FlagResult` when it departs, else the note saying why
    not."""
    if value is None or not math.isfinite(value):
        return "no value this session, so nothing is compared"
    window = list(history)[-settings.window:]
    if len(window) < settings.min_sessions:
        return f"{_sessions(len(window))}, needs {settings.min_sessions}"
    values = [float(past) for _, past in window]
    median = float(np.median(values))
    scale = MAD_SCALE * float(np.median(np.abs(np.asarray(values) - median)))
    if scale == 0:
        return _flat(values, median)
    z = (float(value) - median) / scale
    if abs(z) <= settings.threshold:
        return f"z = {z:.2f} against {_sessions(len(window))}, within the threshold {shown(settings.threshold)}"
    return FlagResult(metric=metric, value=float(value), median=median, scale=scale, z=z,
                      threshold=settings.threshold, window=settings.window, n_past=len(window),
                      direction="above" if z > 0 else "below", compared=[identifier for identifier, _ in window])
