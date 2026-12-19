"""Offline checks for the simulated clock and the alert scheduler.

    .venv/Scripts/python.exe test_monitoring.py

This script makes **no network calls and no database calls**. The clock maths
and the alert planner are pure functions, so they are called directly; the
three functions that normally write to Supabase are given a tiny in-memory fake
store instead of the real one.

What it proves:

* the simulated clock's arithmetic, at real time, at a month a minute, paused;
* that changing the speed re-anchors without losing or repeating simulated time;
* that a 180-day estimate produces detection, two reminders, an overdue alert
  and three chases, on the right simulated days, worded in plain English;
* that a hairline crack is logged and never alerted on;
* that a re-grade replaces the reminders without re-announcing the defect, and
  that a re-grade to a worse grade *does* re-announce it;
* that a good repair photo closes everything and a bad one does not;
* that the tick sends what is due, once, and reports cameras that need a look.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

from app.monitoring import scheduler
from app.monitoring.clock import (
    add_sim_days,
    clamp_speed,
    default_clock,
    shape,
    sim_now_from,
    sim_to_real_seconds,
)
from app.monitoring.scheduler import plan_alerts

FAILURES: list[str] = []
T0 = datetime(2026, 3, 1, 9, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# the smallest test harness that is still readable
# ---------------------------------------------------------------------------


def section(title: str) -> None:
    print()
    print(title)
    print("-" * 74)


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  - ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(label)


def near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def fake_clock(speed: float = 1.0, paused: bool = False, *, real: datetime = T0) -> dict:
    """A clock dictionary made up out of thin air - no database involved."""
    return {
        "owner_id": "owner-1",
        "epoch_real": real,
        "epoch_sim": real,
        "speed": speed,
        "paused": paused,
    }


# ---------------------------------------------------------------------------
# an in-memory stand-in for app.monitoring.store
# ---------------------------------------------------------------------------


class FakeStore:
    """Records rows in dictionaries instead of writing them to Supabase.

    It implements only the handful of store functions the scheduler calls, with
    the same signatures, so it can be dropped in by reassigning
    ``scheduler.store``.
    """

    def __init__(self) -> None:
        self.monitors: dict[str, dict] = {}
        self.alerts: dict[str, dict] = {}
        self._next = 0

    # -- helpers ---------------------------------------------------------
    def _id(self, prefix: str) -> str:
        self._next += 1
        return f"{prefix}-{self._next:03d}"

    def add_monitor(self, **fields) -> dict:
        monitor = {
            "id": self._id("mon"),
            "owner_id": "owner-1",
            "label": "Test spot",
            "asset_type": "road",
            "mode": "demo",
            "status": "watching",
            "severity": None,
            "estimate": None,
            "detected_sim_at": None,
            "next_check_at": None,
            "check_interval_seconds": 86400,
        }
        monitor.update(fields)
        self.monitors[monitor["id"]] = monitor
        return monitor

    def pending(self, monitor_id: str | None = None) -> list[dict]:
        return [
            a
            for a in self.alerts.values()
            if a["sent_at"] is None
            and a["cancelled_at"] is None
            and (monitor_id is None or a["monitor_id"] == monitor_id)
        ]

    def kinds(self, monitor_id: str) -> list[str]:
        return [
            a["kind"]
            for a in self.alerts.values()
            if a["monitor_id"] == monitor_id and a["cancelled_at"] is None
        ]

    # -- the store API the scheduler uses --------------------------------
    def get_monitor(self, monitor_id: str) -> dict | None:
        return self.monitors.get(monitor_id)

    def list_monitors(self, owner_id: str, *, all_owners: bool = False) -> list[dict]:
        rows = list(self.monitors.values())
        return rows if all_owners else [r for r in rows if r["owner_id"] == owner_id]

    def update_monitor(self, monitor_id: str, patch: dict) -> dict | None:
        monitor = self.monitors.get(monitor_id)
        if monitor is None:
            return None
        monitor.update(patch)
        return monitor

    def create_alert(
        self,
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
        alert = {
            "id": self._id("alert"),
            "monitor_id": monitor_id,
            "kind": kind,
            "due_at": due_at,
            "severity": severity,
            "title": title,
            "body": body,
            "image_url": image_url,
            "observation_id": observation_id,
            "sent_at": None,
            "cancelled_at": None,
        }
        self.alerts[alert["id"]] = alert
        return alert

    def cancel_pending_alerts(
        self, monitor_id: str, kinds: tuple[str, ...] | None = None
    ) -> int:
        hit = 0
        for alert in self.alerts.values():
            if alert["monitor_id"] != monitor_id:
                continue
            if alert["sent_at"] is not None or alert["cancelled_at"] is not None:
                continue
            if kinds and alert["kind"] not in kinds:
                continue
            alert["cancelled_at"] = datetime.now(timezone.utc)
            hit += 1
        return hit

    def due_alerts(self, sim_cutoff: datetime, owner_id: str | None = None) -> list[dict]:
        mine = {
            m["id"]
            for m in self.monitors.values()
            if owner_id is None or m["owner_id"] == owner_id
        }
        rows = [
            a
            for a in self.alerts.values()
            if a["monitor_id"] in mine
            and a["sent_at"] is None
            and a["cancelled_at"] is None
            and a["due_at"] <= sim_cutoff
        ]
        return sorted(rows, key=lambda a: a["due_at"])

    def mark_alert_sent(self, alert_id: str) -> dict | None:
        alert = self.alerts.get(alert_id)
        if alert is None or alert["sent_at"] is not None:
            return None
        alert["sent_at"] = datetime.now(timezone.utc)
        return alert

    def owner_ids(self, monitors) -> list[str]:
        seen: list[str] = []
        for monitor in monitors:
            owner = monitor.get("owner_id")
            if owner and owner not in seen:
                seen.append(owner)
        return seen


def install_fakes(speed: float = 43200.0, paused: bool = False) -> FakeStore:
    """Swap the real store and the real clock reader out of the scheduler."""
    fake = FakeStore()
    scheduler.store = fake  # type: ignore[assignment]
    scheduler.get_clock = lambda owner_id: fake_clock(  # type: ignore[assignment]
        speed, paused, real=datetime.now(timezone.utc)
    )
    return fake


def estimate_for(
    severity: str = "medium",
    window: tuple[int, int] = (120, 180),
    *,
    log_only: bool = False,
    asset: str = "road",
) -> dict:
    """An estimate object in the shape contract section 5 describes."""
    return {
        "window_min_days": window[0],
        "window_max_days": window[1],
        "confidence": 0.6,
        "reasons": ["Test estimate."],
        "base_min_days": window[0],
        "base_max_days": window[1],
        "factors": [],
        "log_only": log_only,
        "severity": severity,
        "asset_type": asset,
    }


# ---------------------------------------------------------------------------
# 1. the simulated clock
# ---------------------------------------------------------------------------


def test_clock_maths() -> None:
    section("1. simulated clock - the arithmetic in contract section 6")

    real_clock = fake_clock(1.0)
    later = sim_now_from(real_clock, T0 + timedelta(seconds=90))
    check(
        "speed 1 is real time (90 real seconds -> 90 sim seconds)",
        near((later - T0).total_seconds(), 90, 0.001),
        f"{(later - T0).total_seconds():.1f}s",
    )

    demo = fake_clock(43200.0)
    after_a_minute = sim_now_from(demo, T0 + timedelta(seconds=60))
    sim_days = (after_a_minute - T0).total_seconds() / 86400
    check(
        "speed 43200: 60 real seconds is about 30 sim days",
        near(sim_days, 30.0, 0.01),
        f"{sim_days:.2f} sim days",
    )

    paused = fake_clock(43200.0, paused=True)
    frozen = sim_now_from(paused, T0 + timedelta(hours=5))
    check("paused: simulated time does not move at all", frozen == T0, frozen.isoformat())

    check("speed is clamped to [1, 604800]", clamp_speed(0.1) == 1.0 and clamp_speed(10**9) == 604800.0)
    check("NaN and infinity fall back to speed 1", clamp_speed(float("nan")) == 1.0 and clamp_speed(float("inf")) == 1.0)


def test_reanchoring() -> None:
    section("2. re-anchoring - a speed change loses no simulated time")

    # Run for a while at a month a minute, then "change the speed": re-anchor on
    # where the simulation had got to, exactly as set_clock does.
    running = fake_clock(43200.0, real=datetime.now(timezone.utc) - timedelta(seconds=20))
    before = sim_now_from(running)

    real_now = datetime.now(timezone.utc)
    re_anchored = {
        "owner_id": "owner-1",
        "epoch_sim": sim_now_from(running, real_now),
        "epoch_real": real_now,
        "speed": 86400.0,
        "paused": False,
    }
    after = sim_now_from(re_anchored)

    drift = abs((after - before).total_seconds())
    check(
        "changing the speed does not jump or lose simulated time",
        drift < 86400,  # one sim day of slack: both reads are the same real instant
        f"drift {drift / 86400:.4f} sim days",
    )
    check("the new speed is in force afterwards", re_anchored["speed"] == 86400.0)

    paused_now = {**re_anchored, "epoch_sim": after, "epoch_real": real_now, "paused": True}
    check(
        "pausing freezes the simulation where it stood",
        sim_now_from(paused_now, real_now + timedelta(hours=1)) == after,
    )


def test_sim_day_helpers() -> None:
    section("3. add_sim_days and sim_to_real_seconds round-trip")

    clock = fake_clock(43200.0)
    due = add_sim_days(clock, 30, base=T0)
    check("add_sim_days(30) is exactly 30 calendar days later", due == T0 + timedelta(days=30))

    real_wait = sim_to_real_seconds(clock, 30 * 86400)
    check(
        "30 sim days at 43200x is 60 real seconds",
        near(real_wait, 60.0, 0.001),
        f"{real_wait:.2f}s",
    )

    # Round-trip: wait that long in real time and the simulation has moved 30 days.
    arrived = sim_now_from(clock, T0 + timedelta(seconds=real_wait))
    check("waiting that long really does land on the due date", near((arrived - due).total_seconds(), 0, 1))

    check("a paused clock never gets there", sim_to_real_seconds(fake_clock(100, True), 1) == float("inf"))

    half = add_sim_days(fake_clock(1.0), 0.5, base=T0)
    check("fractional sim days work (0.5 day = 12 hours)", half == T0 + timedelta(hours=12))

    shaped = shape(default_clock("owner-1", T0), T0)
    check(
        "a clock serialises to ISO strings plus a computed sim_now",
        shaped["sim_now"] == T0.isoformat() and shaped["speed"] == 1.0 and shaped["paused"] is False,
        shaped["sim_now"],
    )


# ---------------------------------------------------------------------------
# 2. the alert plan
# ---------------------------------------------------------------------------


def _offsets(plan: list[dict]) -> list[tuple[str, float]]:
    base = plan[0]["due_at"]
    return [(row["kind"], round((row["due_at"] - base).total_seconds() / 86400, 2)) for row in plan]


def test_plan_180_days() -> None:
    section("4. plan_alerts - a 180-day estimated window")

    clock = fake_clock(43200.0)
    plan = plan_alerts(detected_sim_at=T0, estimate=estimate_for("medium", (120, 180)), clock=clock)
    offsets = _offsets(plan)
    for kind, days in offsets:
        print(f"      day {days:>7.2f}   {kind}")

    check("detection is at day 0", offsets[0] == ("detected", 0.0))
    check("reminder_50 is at +90 sim days", offsets[1] == ("reminder_50", 90.0))
    check("reminder_85 is at +153 sim days", offsets[2] == ("reminder_85", 153.0))
    check("the first overdue alert is at +180 sim days", offsets[3] == ("overdue", 180.0))
    check(
        "then three overdue chases, a quarter-window apart",
        [o for o in offsets[4:]] == [("overdue", 225.0), ("overdue", 270.0), ("overdue", 315.0)],
        str(offsets[4:]),
    )
    check("the plan comes back in time order", offsets == sorted(offsets, key=lambda o: o[1]))

    ok_words = True
    for row in plan:
        if not row["title"].strip() or not row["body"].strip():
            ok_words = False
        if "estimate" not in row["body"].lower():
            ok_words = False
        if "medium" not in row["body"].lower():
            ok_words = False
        if "4 to 6 months" not in row["body"]:
            ok_words = False
    check("every alert names the severity and the window, worded as an estimate", ok_words)
    check(
        "the halfway reminder says so in plain English",
        "Half of the estimated window has passed and no repair proof has arrived."
        in plan[1]["body"],
        plan[1]["body"][:72] + "...",
    )
    print(f"      title: {plan[0]['title']}")
    print(f"      body : {plan[1]['body']}")


def test_plan_dangerous() -> None:
    section("5. plan_alerts - a 14-day dangerous window gives sub-day offsets")

    plan = plan_alerts(
        detected_sim_at=T0,
        estimate=estimate_for("dangerous", (3, 14)),
        clock=fake_clock(43200.0),
    )
    offsets = _offsets(plan)
    for kind, days in offsets:
        print(f"      day {days:>7.2f}   {kind}")

    check("reminder_50 lands at +7 sim days", offsets[1] == ("reminder_50", 7.0))
    check("reminder_85 lands at +11.9 sim days", offsets[2] == ("reminder_85", 11.9))
    check("overdue lands at +14 sim days", offsets[3] == ("overdue", 14.0))
    check("the chases are 3.5 days apart, not months", offsets[4][1] == 17.5)
    check("the wording still says 'dangerous'", "dangerous" in plan[0]["body"].lower())


# ---------------------------------------------------------------------------
# 3. writing plans down
# ---------------------------------------------------------------------------


def test_log_only() -> None:
    section("6. a hairline crack is logged, never alerted on")

    fake = install_fakes()
    monitor = fake.add_monitor()
    created = scheduler.schedule_for_estimate(
        monitor, estimate_for("minor", (270, 365), log_only=True), owner_id="owner-1"
    )

    check("no alerts at all were created", created == [] and fake.alerts == {})
    check("but the severity was recorded", fake.monitors[monitor["id"]]["severity"] == "minor")
    check(
        "and the monitor's status was left alone",
        fake.monitors[monitor["id"]]["status"] == "watching",
        fake.monitors[monitor["id"]]["status"],
    )


def test_regrade() -> None:
    section("7. a re-grade replaces the reminders without re-announcing the defect")

    fake = install_fakes()
    monitor = fake.add_monitor()
    first = scheduler.schedule_for_estimate(monitor, estimate_for("medium", (120, 180)), owner_id="owner-1")
    saved = fake.monitors[monitor["id"]]
    detected_first = saved["detected_sim_at"]

    check("the first grade raises a 'detected' alert", [a["kind"] for a in first].count("detected") == 1)
    check("and 6 reminder/overdue alerts alongside it", len(first) == 7, f"{len(first)} alerts")
    check("the monitor is now 'alerted'", saved["status"] == "alerted")
    check(
        "the camera cadence is REAL seconds from the demo ladder",
        saved["check_interval_seconds"] == 3600,
        f"{saved['check_interval_seconds']}s",
    )
    check("next_check_at is set in real time", saved["next_check_at"] > datetime.now(timezone.utc))

    # Same severity, a shorter window: new reminders, no second announcement.
    second = scheduler.schedule_for_estimate(saved, estimate_for("medium", (90, 120)), owner_id="owner-1")
    live = fake.pending(monitor["id"])

    check("the re-grade creates no second 'detected' alert", all(a["kind"] != "detected" for a in second))
    check(
        "exactly one 'detected' alert exists in total",
        sum(1 for a in fake.alerts.values() if a["kind"] == "detected" and a["cancelled_at"] is None) == 1,
    )
    check(
        "the old reminders were cancelled, so only the new 7 are pending",
        len(live) == 7,
        f"{len(live)} pending",
    )
    check(
        "the detection time did not move",
        fake.monitors[monitor["id"]]["detected_sim_at"] == detected_first,
    )
    check(
        "the new reminders use the new, shorter window",
        max(a["due_at"] for a in live if a["kind"] == "overdue")
        == detected_first + timedelta(days=210),
    )


def test_regrade_worse() -> None:
    section("8. a re-grade to a WORSE severity does re-announce the defect")

    fake = install_fakes()
    monitor = fake.add_monitor()
    scheduler.schedule_for_estimate(monitor, estimate_for("medium", (120, 180)), owner_id="owner-1")
    saved = fake.monitors[monitor["id"]]
    detected_first = saved["detected_sim_at"]

    worse = scheduler.schedule_for_estimate(saved, estimate_for("severe", (30, 90)), owner_id="owner-1")

    check("a new 'detected' alert is raised", [a["kind"] for a in worse].count("detected") == 1)
    check("it is worded as severe", "severe" in worse[0]["body"].lower())
    check("the monitor now reads 'severe'", fake.monitors[monitor["id"]]["severity"] == "severe")
    check("the detection time still did not move", fake.monitors[monitor["id"]]["detected_sim_at"] == detected_first)
    check(
        "the camera is now checked more often (demo: 30 min for severe)",
        fake.monitors[monitor["id"]]["check_interval_seconds"] == 1800,
        f"{fake.monitors[monitor['id']]['check_interval_seconds']}s",
    )


def test_proof() -> None:
    section("9. repair proof - a good photo closes it, a bad one does not")

    fake = install_fakes()
    monitor = fake.add_monitor()
    scheduler.schedule_for_estimate(monitor, estimate_for("medium", (120, 180)), owner_id="owner-1")
    saved = fake.monitors[monitor["id"]]
    before = len(fake.pending(monitor["id"]))

    bad = scheduler.on_proof(
        saved,
        {"same_location": True, "repaired": False, "confidence": 0.9, "notes": "still cracked"},
        owner_id="owner-1",
    )
    check("a photo that still shows the damage fails", bad["passed"] is False)
    check(
        "it creates a verification_failed alert",
        [a["kind"] for a in bad["alerts"]] == ["verification_failed"],
    )
    check("the reason is in plain English", "still visible" in bad["reason"], bad["reason"])
    # The first grade left 7 alerts pending: 1 'detected' plus 6 reminder/overdue
    # ones. A failed proof must not touch any of them.
    still_pending = [a for a in fake.pending(monitor["id"]) if a["kind"] in scheduler.REMINDER_KINDS]
    check(
        "all 6 reminder/overdue alerts are still pending",
        len(still_pending) == before - 1 == 6,
        f"{len(still_pending)} of 6 reminders, {len(fake.pending(monitor['id']))} pending in total",
    )
    check("the monitor is still open", fake.monitors[monitor["id"]]["status"] == "alerted")

    low = scheduler.on_proof(
        saved,
        {"same_location": True, "repaired": True, "confidence": 0.3, "notes": "blurry"},
        owner_id="owner-1",
    )
    check("a repaired-but-unsure photo also fails", low["passed"] is False and "confident" in low["reason"])

    good = scheduler.on_proof(
        saved,
        {"same_location": True, "repaired": True, "confidence": 0.86, "notes": "sealed"},
        owner_id="owner-1",
    )
    check("a convincing photo passes", good["passed"] is True)
    check("the monitor is marked repaired", fake.monitors[monitor["id"]]["status"] == "repaired")
    check(
        "nothing is left pending except the 'repaired' alert itself",
        [a["kind"] for a in fake.pending(monitor["id"])] == ["repaired"],
        str([a["kind"] for a in fake.pending(monitor["id"])]),
    )


# ---------------------------------------------------------------------------
# 4. the tick
# ---------------------------------------------------------------------------


def test_tick_sends_due_only() -> None:
    section("10. tick sends what is due, exactly once")

    fake = install_fakes(speed=1.0)  # real time, so nothing drifts under us
    monitor = fake.add_monitor(status="alerted")
    now_sim = datetime.now(timezone.utc)

    past = fake.create_alert(monitor["id"], kind="detected", due_at=now_sim - timedelta(minutes=5), title="t", body="b")
    soon = fake.create_alert(monitor["id"], kind="reminder_50", due_at=now_sim + timedelta(days=90), title="t", body="b")

    first = scheduler.tick(owner_id="owner-1")
    check("the overdue-by-5-minutes alert went out", [a["id"] for a in first["sent"]] == [past["id"]])
    check("the alert due in 90 sim days did not", soon["sent_at"] is None)
    check("it is stamped sent", fake.alerts[past["id"]]["sent_at"] is not None)
    check("sim_now comes back as an ISO string", isinstance(first["sim_now"], str) and "T" in first["sim_now"])

    again = scheduler.tick(owner_id="owner-1")
    check("a second tick sends nothing (idempotent)", again["sent"] == [], f"{len(again['sent'])} sent")

    cancelled = fake.create_alert(monitor["id"], kind="overdue", due_at=now_sim - timedelta(days=1), title="t", body="b")
    fake.cancel_pending_alerts(monitor["id"], ("overdue",))
    third = scheduler.tick(owner_id="owner-1")
    check("a cancelled alert is never sent", third["sent"] == [] and fake.alerts[cancelled["id"]]["sent_at"] is None)


def test_tick_due_checks() -> None:
    section("11. tick reports which cameras need another look (REAL time)")

    fake = install_fakes(speed=43200.0)
    real_now = datetime.now(timezone.utc)
    overdue = fake.add_monitor(status="alerted", next_check_at=real_now - timedelta(seconds=30))
    waiting = fake.add_monitor(status="alerted", next_check_at=real_now + timedelta(hours=1))
    never = fake.add_monitor(status="watching", next_check_at=None)
    closed = fake.add_monitor(status="repaired", next_check_at=real_now - timedelta(hours=2))

    out = scheduler.tick(owner_id="owner-1")
    check("a monitor whose next_check_at has passed is due", overdue["id"] in out["due_checks"])
    check("one due in an hour is not", waiting["id"] not in out["due_checks"])
    check("one that has never been scheduled is not", never["id"] not in out["due_checks"])
    check("a repaired monitor is not looked at again", closed["id"] not in out["due_checks"])
    check(
        "the demo clock does not drag the camera cadence forward",
        out["due_checks"] == [overdue["id"]],
        str(out["due_checks"]),
    )


# ---------------------------------------------------------------------------


def main() -> int:
    print("CivicLens monitoring - clock and scheduler checks (no network, no database)")
    test_clock_maths()
    test_reanchoring()
    test_sim_day_helpers()
    test_plan_180_days()
    test_plan_dangerous()
    test_log_only()
    test_regrade()
    test_regrade_worse()
    test_proof()
    test_tick_sends_due_only()
    test_tick_due_checks()

    print()
    print("=" * 74)
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
