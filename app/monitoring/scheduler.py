"""The alert and reminder engine.

This is the part that turns "this road will probably need fixing in four to six
months" into actual notifications: one when the damage is found, a nudge at
about half the estimated window, another at about 85% of it, an overdue alert
when the window runs out, and a few chases after that. Reminders stop only when
a proof photo passes the before/after check.

The file is split in two on purpose:

* ``plan_alerts`` is **pure**. Give it a detection time, an estimate and a clock
  dictionary and it hands back the list of alerts that should exist, with no
  database anywhere near it. That is the part worth unit-testing, and
  ``test_monitoring.py`` tests exactly that.
* ``schedule_for_estimate``, ``on_proof`` and ``tick`` are the thin wrappers
  that write those decisions to Supabase through ``store``.

Which clock is which (contract section 6) matters more here than anywhere else:

* an alert's ``due_at`` is **simulated** time — that is what lets a two-minute
  classroom demo show six months of neglect;
* a monitor's ``next_check_at`` is **real** time — a phone camera cannot be
  fast-forwarded, so the camera cadence ignores the demo clock entirely.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from ..config import settings
from . import store, thresholds
from .clock import add_sim_days, get_clock, sim_now_from
from .deterioration import (
    check_interval_seconds,
    overdue_repeats_days,
    reminder_offsets_days,
    window_phrase,
)
from .models import ALERT_KINDS, SEVERITY_ORDER, worse_of

log = logging.getLogger("civiclens.monitor")

#: The alerts a new estimate replaces. A re-grade throws these away and plans
#: fresh ones; the original ``detected`` alert is left alone.
REMINDER_KINDS: tuple[str, ...] = ("reminder_50", "reminder_85", "overdue")

#: A proof photo has to be at least this confident before we believe it and
#: stop reminding anyone. Below it we ask for a better photo instead.
PROOF_MIN_CONFIDENCE = 0.5


def _real_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_datetime(value: datetime | str | None) -> datetime | None:
    """A timestamp from PostgREST (a string) or from our own code (a datetime)."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def _severity_word(estimate: dict, fallback: str | None = None) -> str | None:
    """The damage grade this estimate was built from."""
    word = estimate.get("severity") if isinstance(estimate, dict) else None
    if isinstance(word, str) and word in SEVERITY_ORDER:
        return word
    return fallback


# ---------------------------------------------------------------------------
# the pure part: what alerts should exist
# ---------------------------------------------------------------------------


def plan_alerts(
    *, detected_sim_at: datetime, estimate: dict, clock: dict
) -> list[dict]:
    """Work out every alert a defect deserves, in order, on the SIM clock.

    Returns a list of ``{kind, due_at, title, body}`` dictionaries, where
    ``due_at`` is a timezone-aware datetime on the **simulated** clock. Nothing
    is written anywhere — ``schedule_for_estimate`` does that.

    The shape of the plan, for a 180-day estimated window:

    ======  ============================================
    day 0   ``detected`` — we found it
    day 90  ``reminder_50`` — half the window has gone
    day 153 ``reminder_85`` — the window is nearly up
    day 180 ``overdue`` — the window has run out
    +45 ea  three more ``overdue`` chases, then we stop
    ======  ============================================
    """
    severity = _severity_word(estimate, "minor") or "minor"
    asset = estimate.get("asset_type") or "asset"
    window_max = int(estimate.get("window_max_days") or thresholds.MIN_WINDOW_DAYS)
    phrase = window_phrase(estimate)

    def at(days: float) -> datetime:
        """A due date that many SIM days after the detection."""
        return add_sim_days(clock, days, base=detected_sim_at)

    plan: list[dict] = [
        {
            "kind": "detected",
            "due_at": at(0),
            "title": f"{severity.capitalize()} damage found on this {asset}",
            "body": (
                f"The camera has found {severity} damage on this {asset}. "
                f"{phrase} Send a photo of the repair when it is done and the "
                "reminders stop."
            ),
        }
    ]

    # The two reminders and the first overdue alert, straight from the rules
    # engine so the fractions live in one place only.
    wording = {
        "reminder_50": (
            "Half of the estimated window has passed",
            "Half of the estimated window has passed and no repair proof has "
            "arrived.",
        ),
        "reminder_85": (
            "Most of the estimated window has passed",
            "About 85% of the estimated window has passed and no repair proof "
            "has arrived.",
        ),
        "overdue": (
            "The estimated window has run out",
            "The whole estimated window has passed and no repair proof has "
            "arrived.",
        ),
    }
    for kind, offset_days in reminder_offsets_days(window_max):
        title, lead = wording[kind]
        plan.append(
            {
                "kind": kind,
                "due_at": at(offset_days),
                "title": f"{title} — {severity} damage on this {asset}",
                "body": f"{lead} The damage was graded {severity}. {phrase}",
            }
        )

    # The chases after the deadline. We nag a fixed number of times and then
    # stop: an alert nobody can act on is just noise.
    repeats = overdue_repeats_days(window_max)
    for number, offset_days in enumerate(repeats, start=1):
        plan.append(
            {
                "kind": "overdue",
                "due_at": at(offset_days),
                "title": (
                    f"Still not repaired — reminder {number} of {len(repeats)} "
                    f"for this {asset}"
                ),
                "body": (
                    f"This {severity} damage is past the whole estimated repair "
                    f"window and still has no repair proof. {phrase} "
                    f"This is follow-up {number} of {len(repeats)}."
                ),
            }
        )

    plan.sort(key=lambda row: row["due_at"])
    return plan


# ---------------------------------------------------------------------------
# writing a plan down
# ---------------------------------------------------------------------------


def schedule_for_estimate(
    monitor: dict,
    estimate: dict,
    *,
    observation_id: str | None = None,
    image_url: str | None = None,
    owner_id: str,
) -> list[dict]:
    """Save the alerts a fresh estimate calls for, and re-arm the camera.

    A re-grade is normal: the camera looks again, the grade or the stresses
    change, and the window moves. When that happens we throw away the unsent
    reminders and plan new ones — but we keep the original ``detected_sim_at``,
    because the defect itself did not start again, and we do not raise a second
    ``detected`` alert unless the damage actually got *worse*.

    Returns the alert rows that were created (empty when nothing was needed).
    """
    monitor_id = monitor["id"]
    severity = _severity_word(estimate, monitor.get("severity"))

    # Hairline cracks: recorded so the history shows them, never alerted on.
    if estimate.get("log_only"):
        store.update_monitor(monitor_id, {"severity": severity, "estimate": estimate})
        log.info("monitor %s: %s damage logged only, no alerts", monitor_id[:8], severity)
        return []

    clock = get_clock(owner_id)
    now_sim = sim_now_from(clock)

    previous = monitor.get("severity")
    first_time = not monitor.get("detected_sim_at")
    # worse_of returns the more serious of the two words; if that is the new one
    # and it is not simply the same word, the defect has deteriorated.
    got_worse = severity != previous and worse_of(severity, previous) == severity

    detected_sim_at = monitor.get("detected_sim_at") or now_sim

    # The old reminders describe a window that no longer applies.
    store.cancel_pending_alerts(monitor_id, REMINDER_KINDS)

    created: list[dict] = []
    for row in plan_alerts(detected_sim_at=detected_sim_at, estimate=estimate, clock=clock):
        if row["kind"] == "detected" and not (first_time or got_worse):
            continue  # the official has already been told about this defect
        alert = store.create_alert(
            monitor_id,
            kind=row["kind"],
            due_at=row["due_at"],
            severity=severity,
            title=row["title"],
            body=row["body"],
            image_url=image_url,
            observation_id=observation_id,
        )
        if alert:
            created.append(alert)

    # The camera cadence is REAL seconds, even in demo mode.
    interval = check_interval_seconds(severity, monitor.get("mode") or "live")
    store.update_monitor(
        monitor_id,
        {
            "severity": severity,
            "estimate": estimate,
            "detected_sim_at": detected_sim_at,
            "status": "alerted",
            "check_interval_seconds": interval,
            "next_check_at": _real_now() + timedelta(seconds=interval),
        },
    )
    return created


def on_proof(
    monitor: dict,
    verification: dict,
    *,
    observation_id: str | None = None,
    image_url: str | None = None,
    owner_id: str,
) -> dict:
    """Handle a repair photo: either close the defect, or ask for a better photo.

    The photo has to clear three bars before the reminders stop — the same
    place, actually repaired, and the model reasonably sure. Anything less and
    the reminders stay exactly where they were, because "I sent a photo" is not
    the same as "it is fixed".

    Returns ``{"passed": bool, "monitor": dict, "alerts": [...]}``.
    """
    monitor_id = monitor["id"]
    clock = get_clock(owner_id)
    now_sim = sim_now_from(clock)
    severity = monitor.get("severity")

    same_place = bool(verification.get("same_location"))
    repaired = bool(verification.get("repaired"))
    try:
        confidence = float(verification.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    passed = same_place and repaired and confidence >= PROOF_MIN_CONFIDENCE

    if passed:
        cancelled = store.cancel_pending_alerts(monitor_id)
        alert = store.create_alert(
            monitor_id,
            kind="repaired",
            due_at=now_sim,
            severity=severity,
            title="Repair confirmed — this monitor is closed",
            body=(
                "The proof photo shows the same place, repaired. "
                f"{cancelled} pending reminder(s) have been cancelled."
            ),
            image_url=image_url,
            observation_id=observation_id,
        )
        updated = store.update_monitor(monitor_id, {"status": "repaired"})
        log.info("monitor %s: repair confirmed, %s alerts cancelled", monitor_id[:8], cancelled)
        return {
            "passed": True,
            "monitor": updated or {**monitor, "status": "repaired"},
            "alerts": [a for a in (alert,) if a],
        }

    # Say plainly which of the three bars the photo missed.
    if not same_place:
        why = "the photo does not look like the same place"
    elif not repaired:
        why = "the damage is still visible in the photo"
    else:
        why = f"the check was only {confidence:.0%} confident, which is not enough to close it"

    alert = store.create_alert(
        monitor_id,
        kind="verification_failed",
        due_at=now_sim,
        severity=severity,
        title="Repair photo not accepted",
        body=(
            f"The repair photo was not accepted because {why}. "
            "The reminders are still running. Please send a clear photo taken "
            "from the same spot as the first one."
        ),
        image_url=image_url,
        observation_id=observation_id,
    )
    log.info("monitor %s: proof rejected (%s)", monitor_id[:8], why)
    return {
        "passed": False,
        "reason": why,
        "monitor": monitor,
        "alerts": [a for a in (alert,) if a],
    }


# ---------------------------------------------------------------------------
# the tick
# ---------------------------------------------------------------------------


def tick(owner_id: str | None = None) -> dict:
    """One pass of the scheduler: send what is due, list what needs a new look.

    Called three ways — by the background loop (with no owner, so it covers
    everybody), by ``POST /api/monitoring/tick``, and by the demo UI, which
    ticks while the sped-up clock runs.

    It is safe to call as often as you like. Sending an alert sets its
    ``sent_at``, and ``due_alerts`` only ever returns alerts with no
    ``sent_at``, so a second tick a millisecond later sends nothing.

    Returns ``{"sim_now": iso, "sent": [...], "due_checks": [monitor_id, ...]}``.
    """
    real_now = _real_now()
    monitors = store.list_monitors(owner_id or "", all_owners=owner_id is None)
    owners = [owner_id] if owner_id else store.owner_ids(monitors)

    sent: list[dict] = []
    sim_now_iso = real_now.isoformat()

    for index, owner in enumerate(owners):
        clock = get_clock(owner)
        owner_sim_now = sim_now_from(clock, real_now)
        if index == 0:
            # With one owner in scope this is their clock; the background loop
            # reports the first owner's and uses the per-owner value internally.
            sim_now_iso = owner_sim_now.isoformat()
        for alert in store.due_alerts(owner_sim_now, owner_id=owner):
            if alert.get("kind") not in ALERT_KINDS:
                continue  # a row from a future version of the app: leave it alone
            delivered = store.mark_alert_sent(alert["id"])
            if delivered:
                sent.append(delivered)

    # Monitors whose camera is due another look. REAL time, never simulated.
    due_checks: list[str] = []
    for monitor in monitors:
        if monitor.get("status") not in ("watching", "alerted"):
            continue
        when = _as_datetime(monitor.get("next_check_at"))
        if when is not None and when <= real_now:
            due_checks.append(monitor["id"])

    if sent:
        log.info("monitor tick: sent %s alert(s)", len(sent))
    return {"sim_now": sim_now_iso, "sent": sent, "due_checks": due_checks}


async def scheduler_loop() -> None:
    """Run ``tick()`` forever, every ``MONITOR_TICK_SECONDS``.

    Started from ``main.py``'s lifespan alongside the existing severity loop.
    ``tick`` is ordinary blocking code that talks to Supabase, so it runs in a
    worker thread and never blocks the event loop. Any failure is logged and
    the loop carries on — a hiccup must not stop the demo.
    """
    log.info("monitor scheduler started (every %ss)", settings.monitor_tick_seconds)
    while True:
        try:
            await asyncio.sleep(settings.monitor_tick_seconds)
            await asyncio.to_thread(tick)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("monitor tick failed: %s", exc)
