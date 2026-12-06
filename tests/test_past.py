"""The animal's past as T4 hands it to a block: `Past.empty()` (wl-xonline's ask XE4) and
`Past.sessions`. Reading a reports tree into one is T6's, and its tests join these."""

from __future__ import annotations

import datetime as dt

from wl_xeval.past import Past, PastSession
from wl_xeval.report import DeclarationRef, ReportManifest, TaskReport, WlXeval

DAY = dt.datetime(2027, 1, 10, 9, tzinfo=dt.timezone.utc)


def _session(identifier: str, when: dt.datetime | None) -> PastSession:
    manifest = ReportManifest(identifier=identifier, subject="sim", session_id="s", session_datetime=when,
                              demo=False, source="sim", wl_xeval=WlXeval(version="0.0.1"), created_at=DAY)
    report = TaskReport(task="sim_task", task_hashes=[], runs=[1], blocks=[],
                        declaration=DeclarationRef(path="tasks/sim_task/analysis.toml", version="sha256:x"))
    return PastSession(identifier, when, manifest, report, {})


def test_an_empty_past_holds_no_sessions():
    assert Past.empty() == Past(())
    assert Past.empty().sessions() == [] and Past.empty().sessions(DAY) == []


def test_sessions_are_oldest_first_and_before_the_given_time():
    later, earlier, undated, same = (_session("later", DAY + dt.timedelta(days=2)), _session("earlier", DAY),
                                     _session("undated", None), _session("same", DAY + dt.timedelta(days=3)))
    past = Past((later, undated, same, earlier))
    assert [item.identifier for item in past.sessions()] == ["earlier", "later", "same"]
    assert [item.identifier for item in past.sessions(DAY + dt.timedelta(days=3))] == ["earlier", "later"]
    assert past.sessions(DAY) == []
