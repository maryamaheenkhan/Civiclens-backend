"""The data layer for live monitoring: monitors, observations and alerts.

This module is deliberately boring. It is the only place in the monitoring
feature that talks to Supabase, and it contains no business logic and no AI —
the rules engine decides *what* is true, the scheduler decides *when* to say it,
and this file just reads and writes rows.

Two habits make it safe to use from a request handler:

* **Nothing raises.** Every Supabase call is wrapped. A flaky classroom Wi-Fi
  connection turns into a logged warning and an empty result, not a 500. A row
  that is not there comes back as ``None``, not an exception.
* **Plain dictionaries come out.** Internal columns (anything embedding-shaped)
  are stripped, so whatever this module returns can be handed straight to
  FastAPI and serialised to JSON.

Remember which clock each column is on (contract section 6):
``sim_time`` and ``due_at`` are SIMULATED time; ``created_at``, ``sent_at`` and
``next_check_at`` are REAL time.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Iterable

from ..db import service

log = logging.getLogger("civiclens.monitor")

#: Columns that are machinery rather than content: never sent to the browser.
_INTERNAL_KEYS = ("embedding",)

#: Statuses a monitor can be in and still be worth looking at with the camera.
_ACTIVE_STATUSES = ("watching", "alerted")


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------


def _clean(row: Any) -> dict | None:
    """One row as a plain dict, with the internal columns removed."""
    if not isinstance(row, dict):
        return None
    return {k: v for k, v in row.items() if k not in _INTERNAL_KEYS}


def _clean_all(rows: Any) -> list[dict]:
    """A list of rows, cleaned, skipping anything that is not a row."""
    if not isinstance(rows, (list, tuple)):
        return []
    return [c for c in (_clean(r) for r in rows) if c is not None]


def _iso(value: datetime | str | None) -> str | None:
    """A timestamp PostgREST will accept. Datetimes are forced to UTC-aware."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return moment.isoformat()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fail(what: str, exc: Exception) -> None:
    """One place for 'the database did not cooperate'. Warn, never raise."""
    log.warning("monitoring store: %s failed (%s)", what, exc)


# ---------------------------------------------------------------------------
# monitors
# ---------------------------------------------------------------------------


def create_monitor(
    owner_id: str,
    *,
    label: str,
    asset_type: str,
    lat: float | None = None,
    lng: float | None = None,
    address: str | None = None,
    mode: str = "live",
    department_id: str | None = None,
) -> dict:
    """Start watching a spot. Returns the new monitor row (``{}`` on failure)."""
    payload = {
        "owner_id": owner_id,
        "label": (label or "").strip(),
        "asset_type": asset_type,
        "lat": lat,
        "lng": lng,
        "address": address,
        "mode": mode,
        "department_id": department_id,
        "status": "watching",
    }
    try:
        rows = service().table("monitors").insert(payload).execute().data or []
        return _clean(rows[0]) or {}
    except Exception as exc:
        _fail("create_monitor", exc)
        return {}


def get_monitor(monitor_id: str) -> dict | None:
    """One monitor, or ``None`` if there is no such row."""
    try:
        rows = (
            service().table("monitors").select("*").eq("id", monitor_id).limit(1).execute().data
            or []
        )
        return _clean(rows[0]) if rows else None
    except Exception as exc:
        _fail("get_monitor", exc)
        return None


def list_monitors(owner_id: str, *, all_owners: bool = False) -> list[dict]:
    """This owner's monitors, newest first.

    ``all_owners=True`` is for an official's city-wide view and for the
    background scheduler, which has no signed-in user at all.
    """
    try:
        query = service().table("monitors").select("*")
        if not all_owners:
            query = query.eq("owner_id", owner_id)
        rows = query.order("created_at", desc=True).execute().data or []
        return _clean_all(rows)
    except Exception as exc:
        _fail("list_monitors", exc)
        return []


def update_monitor(monitor_id: str, patch: dict) -> dict | None:
    """Apply a patch and return the saved row (``None`` if it is not there)."""
    if not patch:
        return get_monitor(monitor_id)
    body = {k: (_iso(v) if isinstance(v, datetime) else v) for k, v in patch.items()}
    try:
        rows = (
            service().table("monitors").update(body).eq("id", monitor_id).execute().data or []
        )
        return _clean(rows[0]) if rows else get_monitor(monitor_id)
    except Exception as exc:
        _fail("update_monitor", exc)
        return None


def due_monitors(real_now: datetime, owner_id: str | None = None) -> list[dict]:
    """Monitors whose next camera check is due.

    ``next_check_at`` is a REAL timestamp — the camera cadence is never sped up
    by the demo clock, however fast simulated time is running.
    """
    try:
        query = (
            service()
            .table("monitors")
            .select("*")
            .in_("status", list(_ACTIVE_STATUSES))
            .not_.is_("next_check_at", "null")
            .lte("next_check_at", _iso(real_now))
        )
        if owner_id:
            query = query.eq("owner_id", owner_id)
        return _clean_all(query.execute().data or [])
    except Exception as exc:
        _fail("due_monitors", exc)
        return []


# ---------------------------------------------------------------------------
# observations
# ---------------------------------------------------------------------------


def add_observation(
    monitor_id: str,
    *,
    source: str,
    sim_time: datetime,
    image_url: str | None = None,
    screener: dict | None = None,
    grader: dict | None = None,
    estimate: dict | None = None,
    verification: dict | None = None,
    severity: str | None = None,
    heavy_vehicle_count: int = 0,
) -> dict:
    """Record one analysis. ``sim_time`` is on the SIMULATED clock."""
    payload = {
        "monitor_id": monitor_id,
        "source": source,
        "image_url": image_url,
        "screener": screener,
        "grader": grader,
        "estimate": estimate,
        "verification": verification,
        "severity": severity,
        "heavy_vehicle_count": int(heavy_vehicle_count or 0),
        "sim_time": _iso(sim_time),
    }
    try:
        rows = service().table("observations").insert(payload).execute().data or []
        return _clean(rows[0]) or {}
    except Exception as exc:
        _fail("add_observation", exc)
        return {}


def list_observations(monitor_id: str, limit: int = 50) -> list[dict]:
    """The monitor's observations, newest first."""
    try:
        rows = (
            service()
            .table("observations")
            .select("*")
            .eq("monitor_id", monitor_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
            or []
        )
        return _clean_all(rows)
    except Exception as exc:
        _fail("list_observations", exc)
        return []


def recent_grader_history(monitor_id: str, limit: int = 10) -> list[dict]:
    """The last few grader replies, **oldest first**.

    The rules engine reads this to see whether the damage is growing, so the
    order matters: it wants to walk forwards through time.
    """
    try:
        rows = (
            service()
            .table("observations")
            .select("grader,created_at")
            .eq("monitor_id", monitor_id)
            .not_.is_("grader", "null")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        _fail("recent_grader_history", exc)
        return []
    graders = [r["grader"] for r in rows if isinstance(r, dict) and isinstance(r.get("grader"), dict)]
    graders.reverse()  # newest-first from the query -> oldest-first for the engine
    return graders


def frame_stats(monitor_id: str, limit: int = 5) -> tuple[int, int]:
    """``(frames with a heavy vehicle, frames looked at)`` over the last N frames.

    This pair is what the heavy-load factor is built from: "heavy vehicles were
    seen in 3 of the last 5 frames". Only screener observations count, because
    those are the sampled video frames.
    """
    try:
        rows = (
            service()
            .table("observations")
            .select("heavy_vehicle_count")
            .eq("monitor_id", monitor_id)
            .eq("source", "screener")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        _fail("frame_stats", exc)
        return (0, 0)
    counts = [int(r.get("heavy_vehicle_count") or 0) for r in rows if isinstance(r, dict)]
    return (sum(1 for c in counts if c > 0), len(counts))


# ---------------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------------


def create_alert(
    monitor_id: str,
    *,
    kind: str,
    due_at: datetime,
    severity: str | None = None,
    title: str = "",
    body: str = "",
    image_url: str | None = None,
    observation_id: str | None = None,
) -> dict:
    """Schedule one notification. ``due_at`` is on the SIMULATED clock."""
    payload = {
        "monitor_id": monitor_id,
        "observation_id": observation_id,
        "kind": kind,
        "severity": severity,
        "title": title,
        "body": body,
        "image_url": image_url,
        "due_at": _iso(due_at),
    }
    try:
        rows = service().table("monitor_alerts").insert(payload).execute().data or []
        return _clean(rows[0]) or {}
    except Exception as exc:
        _fail("create_alert", exc)
        return {}


def list_alerts(
    monitor_id: str | None = None, owner_id: str | None = None, limit: int = 100
) -> list[dict]:
    """Alerts, newest first — both the ones already sent and the pending ones."""
    try:
        query = service().table("monitor_alerts").select("*")
        if monitor_id:
            query = query.eq("monitor_id", monitor_id)
        elif owner_id:
            ids = [m["id"] for m in list_monitors(owner_id)]
            if not ids:
                return []
            query = query.in_("monitor_id", ids)
        rows = query.order("created_at", desc=True).limit(limit).execute().data or []
        return _clean_all(rows)
    except Exception as exc:
        _fail("list_alerts", exc)
        return []


def cancel_pending_alerts(monitor_id: str, kinds: tuple[str, ...] | None = None) -> int:
    """Call off alerts that have not been sent yet. Returns how many were cancelled.

    Used when a repair is proved (cancel everything) and on a re-grade (cancel
    the old reminders, because the new estimate replaces them).
    """
    try:
        query = (
            service()
            .table("monitor_alerts")
            .update({"cancelled_at": _now_iso()})
            .eq("monitor_id", monitor_id)
            .is_("sent_at", "null")
            .is_("cancelled_at", "null")
        )
        if kinds:
            query = query.in_("kind", list(kinds))
        rows = query.execute().data or []
        return len(rows)
    except Exception as exc:
        _fail("cancel_pending_alerts", exc)
        return 0


def due_alerts(sim_cutoff: datetime, owner_id: str | None = None) -> list[dict]:
    """Alerts that should fire now: due on the SIM clock, not yet sent or cancelled.

    ``sim_cutoff`` is the owner's current simulated time. Because every owner
    has their own clock, the caller filters by owner and passes that owner's
    simulated time.
    """
    try:
        query = (
            service()
            .table("monitor_alerts")
            .select("*")
            .lte("due_at", _iso(sim_cutoff))
            .is_("sent_at", "null")
            .is_("cancelled_at", "null")
        )
        if owner_id:
            ids = [m["id"] for m in list_monitors(owner_id)]
            if not ids:
                return []
            query = query.in_("monitor_id", ids)
        rows = query.order("due_at", desc=False).execute().data or []
        return _clean_all(rows)
    except Exception as exc:
        _fail("due_alerts", exc)
        return []


def mark_alert_sent(alert_id: str) -> dict | None:
    """Stamp an alert as delivered. ``sent_at`` is REAL time.

    This is also what makes the tick idempotent: once ``sent_at`` is set the
    alert can never be picked up by ``due_alerts`` again.
    """
    try:
        rows = (
            service()
            .table("monitor_alerts")
            .update({"sent_at": _now_iso()})
            .eq("id", alert_id)
            .is_("sent_at", "null")
            .execute()
            .data
            or []
        )
        return _clean(rows[0]) if rows else None
    except Exception as exc:
        _fail("mark_alert_sent", exc)
        return None


def owner_ids(monitors: Iterable[dict]) -> list[str]:
    """The distinct owners behind a list of monitors, in a stable order.

    The background scheduler has no signed-in user, so it reads every monitor
    and then walks the owners one at a time — each has their own sim clock.
    """
    seen: list[str] = []
    for monitor in monitors:
        owner = monitor.get("owner_id") if isinstance(monitor, dict) else None
        if isinstance(owner, str) and owner and owner not in seen:
            seen.append(owner)
    return seen
