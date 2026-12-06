"""The animal's earlier reports on one task, as a block receives them.

T4 writes what a block's `run` is handed and what wl-xonline needs live (its ask XE4): `Past` and
`PastSession`, and `Past.empty()`, a past holding no sessions, for a caller with no reports tree.
**Reading a reports tree is T6's** (`read_past(reports_root, subject, task, *, include_demo=False)`,
the plan's Task 6, with `Past.values`); until it is written, `runner.run` refuses a run that would
need it (`runner.Unwired`), and a test passes its own past.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping

from wl_xeval.report import BlockNumbers, ReportManifest, TaskReport

__all__ = ["PastSession", "Past"]


@dataclasses.dataclass(frozen=True)
class PastSession:
    """One earlier session's report on the task: its file, when it was, and what it said."""

    identifier: str
    session_datetime: dt.datetime | None
    manifest: ReportManifest
    report: TaskReport
    numbers: Mapping[str, BlockNumbers]


@dataclasses.dataclass(frozen=True)
class Past:
    """Earlier sessions on one task, in no particular order until asked."""

    past: tuple[PastSession, ...] = ()

    @classmethod
    def empty(cls) -> Past:
        """A past holding no sessions."""
        return cls(())

    def sessions(self, before: dt.datetime | None = None) -> list[PastSession]:
        """The sessions dated before `before` (every dated one when None), oldest first. A session
        with no date is never before anything, so it is left out."""
        dated = [session for session in self.past if session.session_datetime is not None
                 and (before is None or session.session_datetime < before)]
        return sorted(dated, key=lambda session: session.session_datetime)
