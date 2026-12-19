"""The simulated clock.

Concrete deterioration takes months. A classroom demo lasts two minutes. So the
monitoring feature keeps a second, made-up clock per signed-in owner and
measures everything about *damage* on that clock instead of the wall clock.

The whole idea is two numbers and one line of arithmetic (contract section 6)::

    sim_now = epoch_sim + (real_now - epoch_real) * speed     # running
    sim_now = epoch_sim                                       # paused

``epoch_real`` and ``epoch_sim`` are the anchor: "at this real moment, the
simulation was at that simulated moment". Whenever the speed changes, or the
clock is paused or resumed, we **re-anchor** — we write down where the
simulation had got to and start measuring again from there. Without that step a
speed change would either skip simulated time or replay it.

``speed = 1`` is real time. The demo default is ``43200``, which turns a 30-day
month into about 60 real seconds.

**What is NOT on this clock:** how often we look at the camera. A phone camera
cannot be fast-forwarded, so ``next_check_at`` and the re-check intervals are
always real seconds. Only the deterioration window, ``sim_time`` and alert
``due_at`` values live here.

The pure helpers (``sim_now_from``, ``sim_to_real_seconds``, ``add_sim_days``)
take a plain clock dictionary and never touch the database, so the unit tests
can hand them a clock they made up.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from ..db import service

log = logging.getLogger("civiclens.monitor")

#: Slowest and fastest the simulation may run. 1 is real time; 604800 is a week
#: per real second, which is already far past anything useful in a lesson.
MIN_SPEED = 1.0
MAX_SPEED = 604800.0

#: Printed once if the monitoring tables are missing, so a student who has not
#: run the SQL yet gets a sentence they can act on instead of a stack trace.
_warned_missing_table = False


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    """Real wall-clock time, always timezone-aware UTC."""
    return datetime.now(timezone.utc)


def _parse(value: Any, fallback: datetime | None = None) -> datetime:
    """Read a timestamp that may arrive as a datetime or as an ISO string.

    PostgREST hands us strings; our own code and the tests hand us datetimes.
    Anything unreadable falls back to "now", because a broken anchor should
    slow the demo down, never crash it.
    """
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return fallback or _now()
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return fallback or _now()


def clamp_speed(value: Any) -> float:
    """A usable speed: a real number inside [1, 604800]. Nonsense becomes 1.

    NaN and infinity are rejected rather than clamped — a NaN speed would make
    every later comparison false and the demo would silently stop.
    """
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return 1.0
    if speed != speed or speed in (float("inf"), float("-inf")):  # NaN / inf
        return 1.0
    return max(MIN_SPEED, min(MAX_SPEED, speed))


# ---------------------------------------------------------------------------
# pure maths — no database, no network
# ---------------------------------------------------------------------------


def sim_now_from(clock: dict, real_now: datetime | None = None) -> datetime:
    """Where the simulation has got to, for a clock dict you already have.

    Pure: give it a made-up clock and a made-up ``real_now`` and it answers
    without ever reaching the database.
    """
    epoch_sim = _parse(clock.get("epoch_sim"))
    if clock.get("paused"):
        return epoch_sim
    epoch_real = _parse(clock.get("epoch_real"))
    speed = clamp_speed(clock.get("speed", 1))
    elapsed_real = ((real_now or _now()) - epoch_real).total_seconds()
    return epoch_sim + timedelta(seconds=elapsed_real * speed)


def sim_to_real_seconds(clock: dict, sim_seconds: float) -> float:
    """How long to wait in REAL seconds for ``sim_seconds`` of simulated time.

    At speed 43200, thirty simulated days (2,592,000 s) take 60 real seconds.
    A paused clock never gets there, so the answer is infinity — the callers
    treat that as "not until someone presses play".
    """
    if clock.get("paused"):
        return float("inf")
    return float(sim_seconds) / clamp_speed(clock.get("speed", 1))


def add_sim_days(clock: dict, days: float, *, base: datetime | None = None) -> datetime:
    """``base`` (default: the clock's current simulated time) plus N SIM days.

    This is how every alert due date is worked out. The clock is only used to
    find the starting point; the arithmetic itself is plain calendar days on
    the simulated clock.
    """
    start = base if base is not None else sim_now_from(clock)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return start + timedelta(days=float(days))


def shape(clock: dict, real_now: datetime | None = None) -> dict:
    """The clock in the shape the API and the browser expect (contract 8).

    Timestamps go out as ISO strings, and ``sim_now`` is computed fresh so the
    caller never has to repeat the arithmetic.
    """
    return {
        "owner_id": clock.get("owner_id"),
        "epoch_real": _parse(clock.get("epoch_real")).isoformat(),
        "epoch_sim": _parse(clock.get("epoch_sim")).isoformat(),
        "speed": clamp_speed(clock.get("speed", 1)),
        "paused": bool(clock.get("paused")),
        "sim_now": sim_now_from(clock, real_now).isoformat(),
    }


def default_clock(owner_id: str, real_now: datetime | None = None) -> dict:
    """A fresh, running, real-time clock — used for a new owner, and as the
    fall-back when the database cannot be reached."""
    moment = real_now or _now()
    return {
        "owner_id": owner_id,
        "epoch_real": moment,
        "epoch_sim": moment,
        "speed": 1.0,
        "paused": False,
    }


# ---------------------------------------------------------------------------
# the stored clock
# ---------------------------------------------------------------------------


def _missing_table(exc: Exception) -> None:
    """Say the useful sentence once, then stay quiet."""
    global _warned_missing_table
    if not _warned_missing_table:
        _warned_missing_table = True
        log.warning(
            "monitoring tables are not there yet (%s) — run supabase/monitoring.sql "
            "in the Supabase SQL editor. Using an in-memory clock until then.",
            exc,
        )


def get_clock(owner_id: str) -> dict:
    """This owner's clock, creating the row the first time they ask for it.

    Never raises. If the table is missing or Supabase is unreachable we hand
    back a plain real-time clock so the rest of the app keeps working.
    """
    try:
        db = service()
        rows = (
            db.table("sim_clock").select("*").eq("owner_id", owner_id).limit(1).execute().data
            or []
        )
        if rows:
            return shape({**rows[0], "owner_id": owner_id})

        fresh = default_clock(owner_id)
        db.table("sim_clock").upsert(
            {
                "owner_id": owner_id,
                "epoch_real": fresh["epoch_real"].isoformat(),
                "epoch_sim": fresh["epoch_sim"].isoformat(),
                "speed": 1,
                "paused": False,
                "updated_at": fresh["epoch_real"].isoformat(),
            },
            on_conflict="owner_id",
        ).execute()
        return shape(fresh)
    except Exception as exc:  # the table may not exist yet, or the network may be down
        _missing_table(exc)
        return shape(default_clock(owner_id))


def set_clock(
    owner_id: str,
    *,
    speed: float | None = None,
    paused: bool | None = None,
    reset: bool = False,
) -> dict:
    """Change the speed, pause/resume, or start the simulation over.

    Every change **re-anchors**: we write down where the simulation had got to
    (``epoch_sim``) at this real moment (``epoch_real``) and carry on from
    there. That is what stops a speed change from losing or repeating simulated
    time — press pause at simulated March 3rd and you resume at March 3rd.

    ``reset=True`` throws the simulation away: back to now, speed 1, running.
    """
    current = get_clock(owner_id)
    real_now = _now()

    if reset:
        patch = {
            "epoch_real": real_now,
            "epoch_sim": real_now,
            "speed": 1.0,
            "paused": False,
        }
    else:
        patch = {
            # re-anchor on the clock as it stands BEFORE the change
            "epoch_sim": sim_now_from(current, real_now),
            "epoch_real": real_now,
            "speed": clamp_speed(current["speed"] if speed is None else speed),
            "paused": bool(current["paused"] if paused is None else paused),
        }

    updated = {"owner_id": owner_id, **patch}
    try:
        service().table("sim_clock").upsert(
            {
                "owner_id": owner_id,
                "epoch_real": patch["epoch_real"].isoformat(),
                "epoch_sim": patch["epoch_sim"].isoformat(),
                "speed": patch["speed"],
                "paused": patch["paused"],
                "updated_at": real_now.isoformat(),
            },
            on_conflict="owner_id",
        ).execute()
    except Exception as exc:
        _missing_table(exc)
    return shape(updated, real_now)


def sim_now(owner_id: str) -> datetime:
    """This owner's simulated time right now, as a timezone-aware UTC datetime."""
    return sim_now_from(get_clock(owner_id))
