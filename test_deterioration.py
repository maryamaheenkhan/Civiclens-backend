"""Unit tests for the deterioration rules engine.

    .venv/Scripts/python test_deterioration.py

No pytest, no network, no database — a plain script that prints a table of
every case and exits non-zero if anything failed. These are the tests the brief
asks for: they prove that the *timeline* comes from our own arithmetic and not
from the language model, and that it is the same every time.
"""

from __future__ import annotations

import itertools
import sys
import types

# `app/monitoring/models.py` is written by another part of the team. If it is
# not there yet, stand in a copy of the shared literals (contract section 3) so
# these tests still run. The engine itself never carries a fallback.
try:
    from app.monitoring import models as _models  # noqa: F401
    MODELS_SOURCE = "app.monitoring.models"
except Exception:                                    # pragma: no cover - dev only
    _stub = types.ModuleType("app.monitoring.models")
    _stub.ASSET_TYPES = ("road", "bridge", "wall", "pipe", "pole", "building", "other")
    _stub.DAMAGE_SEVERITIES = ("minor", "medium", "severe", "dangerous")
    _stub.SEVERITY_ORDER = {"minor": 1, "medium": 2, "severe": 3, "dangerous": 4}
    sys.modules["app.monitoring.models"] = _stub
    MODELS_SOURCE = "fallback literals inside this test (models.py not written yet)"

from app.monitoring import deterioration as det   # noqa: E402
from app.monitoring import thresholds as th       # noqa: E402

PASSED = 0
FAILED = 0


def line(char: str = "-") -> None:
    print(char * 94)


def head(title: str) -> None:
    print(f"\n{title}")
    line()


def check(name: str, ok: bool, detail: str = "") -> bool:
    """Record one assertion and print it as a table row."""
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name[:58]:<58} {detail}")
    return ok


def grader(
    severity: str = "medium",
    *,
    damage_type: str = "crack",
    asset: str | None = "road",
    width: float | None = None,
    length: float | None = None,
    spreading: bool = False,
    water: bool = False,
    size_ref: bool = True,
    confidence: float = 0.80,
) -> dict:
    """A grader reading, shaped exactly like contract section 4.2."""
    return {
        "asset_type": asset,
        "damage_type": damage_type,
        "severity": severity,
        "est_length_cm": length,
        "est_width_mm": width,
        "size_reference_available": size_ref,
        "spreading_signs": spreading,
        "water_present": water,
        "reasons": [],
        "confidence": confidence,
    }


def win(est: dict) -> tuple[int, int]:
    return est["window_min_days"], est["window_max_days"]


# --------------------------------------------------------------------------
def test_base_windows() -> None:
    head("1. base windows for a road with nothing else going on")
    want = {
        "minor": (270, 365),
        "medium": (120, 180),
        "severe": (30, 90),
        "dangerous": (3, 14),
    }
    for sev, expect in want.items():
        est = det.estimate(grader(sev), asset_type="road")
        check(
            f"{sev} road -> {expect[0]} to {expect[1]} days",
            win(est) == expect and (est["base_min_days"], est["base_max_days"]) == expect,
            f"got {win(est)}  reasons[0]={est['reasons'][0]!r}",
        )
        check(f"{sev} road records no shortening factors", est["factors"] == [], "")


# --------------------------------------------------------------------------
def test_worked_example() -> None:
    head("2. the worked example: one medium road crack through every factor")
    g = grader("medium", width=8, length=140)

    steps = [
        ("nothing", dict(), (120, 180), 1.0),
        ("heavy 3 of 5", dict(heavy_vehicle_frames=3, total_frames=5), (72, 108), 0.60),
        ("+ standing water", dict(heavy_vehicle_frames=3, total_frames=5), (54, 81), 0.45),
        ("+ recent rain", dict(heavy_vehicle_frames=3, total_frames=5, rain_recent=True),
         (46, 69), 0.3825),
        ("+ spreading", dict(heavy_vehicle_frames=3, total_frames=5, rain_recent=True),
         (28, 41), 0.2295),
        ("+ big size (30 mm)", dict(heavy_vehicle_frames=3, total_frames=5, rain_recent=True),
         (22, 33), 0.1836),
    ]
    for i, (label, kwargs, expect, product) in enumerate(steps):
        gg = dict(g)
        if i >= 2:
            gg["water_present"] = True
        if i >= 4:
            gg["spreading_signs"] = True
        if i >= 5:
            gg["est_width_mm"] = 30
        est = det.estimate(gg, asset_type="road", **kwargs)
        arithmetic = (det._round_days(120 * product), det._round_days(180 * product))
        check(
            f"{label} -> {expect[0]} to {expect[1]} days",
            win(est) == expect == arithmetic,
            f"got {win(est)}  product={product}  factors={[f['name'] for f in est['factors']]}",
        )

    est = det.estimate(
        dict(g, water_present=True),
        asset_type="road", heavy_vehicle_frames=3, total_frames=5,
    )
    check("worked example reasons read like English", len(est["reasons"]) == 3
          and est["reasons"][0].startswith("Medium damage on a road"),
          " | ".join(est["reasons"])[:60] + "...")
    check("every reason is a sentence", all(r.endswith(".") for r in est["reasons"]), "")
    check("reasons are capped at six", len(det.estimate(
        dict(g, water_present=True, spreading_signs=True, est_width_mm=30),
        asset_type="bridge", heavy_vehicle_frames=5, total_frames=5, rain_recent=True,
    )["reasons"]) <= 6, "")


# --------------------------------------------------------------------------
def test_asset_factors() -> None:
    head("3. every asset type produces a window, and the factor points the right way")
    road = det.estimate(grader("medium"), asset_type="road")
    for asset in th.ASSET_WINDOW_FACTOR:
        est = det.estimate(grader("medium"), asset_type=asset)
        lo, hi = win(est)
        expect = (
            det._round_days(120 * th.ASSET_WINDOW_FACTOR[asset]),
            det._round_days(180 * th.ASSET_WINDOW_FACTOR[asset]),
        )
        check(f"{asset:<8} medium window", (lo, hi) == expect and 1 <= lo <= hi,
              f"got {lo} to {hi} days (factor {th.ASSET_WINDOW_FACTOR[asset]})")
    bridge = det.estimate(grader("medium"), asset_type="bridge")
    wall = det.estimate(grader("medium"), asset_type="wall")
    check("bridge is inspected sooner than a road", win(bridge)[1] < win(road)[1],
          f"{win(bridge)} vs road {win(road)}")
    check("a wall has longer than a road", win(wall)[1] > win(road)[1],
          f"{win(wall)} vs road {win(road)}")
    check("an unknown asset word falls back to 'other'",
          det.estimate(grader("medium"), asset_type="spaceship")["asset_type"] == "other", "")


# --------------------------------------------------------------------------
def test_heavy_load_bands() -> None:
    head("4. heavy-vehicle shares pick the right band, and hit a road hardest")
    cases = [(0, 10, 1.00), (1, 10, 0.90), (2, 10, 0.75), (5, 10, 0.60)]
    for seen, total, expect in cases:
        est = det.estimate(grader("medium"), asset_type="road",
                           heavy_vehicle_frames=seen, total_frames=total)
        got = next((f["multiplier"] for f in est["factors"] if f["name"] == "heavy_load"), 1.0)
        check(f"{seen} of {total} frames -> road multiplier {expect:.2f}",
              abs(got - expect) < 1e-9, f"got {got}  window {win(est)}")

    road = det.estimate(grader("medium"), asset_type="road",
                        heavy_vehicle_frames=5, total_frames=10)
    wall = det.estimate(grader("medium"), asset_type="wall",
                        heavy_vehicle_frames=5, total_frames=10)
    road_m = road["factors"][0]["multiplier"]
    wall_m = wall["factors"][0]["multiplier"]
    check("the same lorries shorten a road far more than a wall",
          road_m == 0.60 and wall_m == 0.88, f"road x{road_m}, wall x{wall_m}")
    check("no frames at all means no heavy-load factor",
          det.estimate(grader("medium"), asset_type="road",
                       heavy_vehicle_frames=3, total_frames=0)["factors"] == [],
          "total_frames=0 is never a divide by zero")


# --------------------------------------------------------------------------
def test_other_factors() -> None:
    head("5. water, rain, spreading and size each shorten, and combine by multiplying")
    base = det.estimate(grader("medium"), asset_type="road")
    singles = {
        "water": (det.estimate(grader("medium", water=True), asset_type="road"), 0.75),
        "rain": (det.estimate(grader("medium"), asset_type="road", rain_recent=True), 0.85),
        "spreading": (det.estimate(grader("medium", spreading=True), asset_type="road"), 0.60),
        "size": (det.estimate(grader("medium", width=30), asset_type="road"), 0.80),
    }
    for name, (est, mult) in singles.items():
        expect = (det._round_days(120 * mult), det._round_days(180 * mult))
        check(f"{name:<9} alone x{mult:.2f}", win(est) == expect and win(est)[1] < win(base)[1],
              f"got {win(est)}, expected {expect}")

    both = det.estimate(grader("medium", water=True, width=30, length=400),
                        asset_type="road", rain_recent=True)
    check("length over 300 cm counts as big too",
          any(f["name"] == "size" for f in both["factors"]), "")

    everything = det.estimate(grader("medium", water=True, spreading=True, width=30),
                              asset_type="road", rain_recent=True)
    product = 0.75 * 0.85 * 0.60 * 0.80
    check("all four multiply together", win(everything) ==
          (det._round_days(120 * product), det._round_days(180 * product)),
          f"got {win(everything)}  product {product:.4f}")


# --------------------------------------------------------------------------
def test_invariants() -> None:
    head("6. the invariants, over every combination we can think of")
    worst_short = None
    bad = 0
    combos = itertools.product(
        th.ASSET_WINDOW_FACTOR, th.BASE_WINDOWS_DAYS,
        (0, 1, 3, 5), (True, False), (True, False), (True, False), (None, 30),
    )
    total = 0
    for asset, sev, heavy, water, rain, spreading, width in combos:
        total += 1
        est = det.estimate(
            grader(sev, water=water, spreading=spreading, width=width),
            asset_type=asset, heavy_vehicle_frames=heavy, total_frames=5,
            rain_recent=rain,
        )
        lo, hi = win(est)
        blo, bhi = est["base_min_days"], est["base_max_days"]
        ok = (lo <= hi and lo >= th.MIN_WINDOW_DAYS and lo <= blo and hi <= bhi
              and isinstance(lo, int) and isinstance(hi, int))
        if sev == "dangerous" and hi > th.DANGEROUS_MAX_DAYS:
            ok = False
        if not ok:
            bad += 1
            worst_short = (asset, sev, heavy, water, rain, spreading, width, lo, hi, blo, bhi)
    check(f"factors never lengthen a window ({total} combinations)", bad == 0,
          f"{bad} broke it; first bad = {worst_short}")

    head("7. the hard ceilings and the hard floor")
    for asset in th.ASSET_WINDOW_FACTOR:
        est = det.estimate(grader("dangerous"), asset_type=asset)
        check(f"dangerous on a {asset:<8} stays inside two weeks",
              win(est)[1] <= th.DANGEROUS_MAX_DAYS, f"window {win(est)}")
    stacked = det.estimate(
        grader("dangerous", water=True, spreading=True, width=30),
        asset_type="pipe", heavy_vehicle_frames=5, total_frames=5, rain_recent=True,
    )
    check("everything stacked still leaves at least one day",
          win(stacked)[0] >= 1 and win(stacked)[0] <= win(stacked)[1],
          f"window {win(stacked)} from base "
          f"{stacked['base_min_days']} to {stacked['base_max_days']}")


# --------------------------------------------------------------------------
def test_hairline() -> None:
    head("8. the hairline rule: log it, do not wake anybody up")
    quiet = det.estimate(grader("minor", width=2), asset_type="road")
    check("2 mm crack, not spreading -> log_only true", quiet["log_only"] is True, "")
    spreading = det.estimate(grader("minor", width=2, spreading=True), asset_type="road")
    check("2 mm crack that is spreading -> log_only false", spreading["log_only"] is False, "")
    wider = det.estimate(grader("minor", width=4), asset_type="road")
    check("4 mm crack -> log_only false", wider["log_only"] is False, "")
    pothole = det.estimate(grader("minor", damage_type="pothole", width=2), asset_type="road")
    check("a 2 mm pothole is not a hairline crack", pothole["log_only"] is False, "")
    unknown = det.estimate(grader("minor"), asset_type="road")
    check("no width measured -> not treated as hairline", unknown["log_only"] is False, "")


# --------------------------------------------------------------------------
def test_growth() -> None:
    head("9. growth_detected")
    hist = [{"est_width_mm": 8, "est_length_cm": 100},
            {"est_width_mm": 10, "est_length_cm": 120}]
    cases = [
        ("grew: 8 mm -> 12 mm", {"est_width_mm": 12}, hist, True),
        ("just under 15%: 8 -> 9", {"est_width_mm": 9}, hist, False),
        ("exactly 15%: 8 -> 9.2", {"est_width_mm": 9.2}, hist, True),
        ("shrank: 8 -> 5", {"est_width_mm": 5}, hist, False),
        ("equal: 8 -> 8", {"est_width_mm": 8}, hist, False),
        ("length grew: 100 -> 200", {"est_length_cm": 200}, hist, True),
        ("current missing", {"est_width_mm": None}, hist, False),
        ("history missing the measure", {"est_width_mm": 99}, [{"severity": "minor"}], False),
        ("no history at all", {"est_width_mm": 99}, None, False),
        ("nothing measured anywhere", {}, [{}], False),
    ]
    for name, cur, history, expect in cases:
        got = det.growth_detected(cur, history)
        check(name, got is expect, f"got {got}, expected {expect}")

    est = det.estimate({"severity": "medium", "est_width_mm": 12},
                       asset_type="road", history=hist)
    check("growth alone triggers the spreading factor",
          any(f["name"] == "spreading" for f in est["factors"]), f"window {win(est)}")


# --------------------------------------------------------------------------
def test_confidence() -> None:
    head("10. confidence")
    plain = det.estimate(grader("medium", confidence=0.80), asset_type="road")
    check("one photo with a size reference: 0.80 x 0.85 = 0.68",
          plain["confidence"] == 0.68, f"got {plain['confidence']}")
    no_ref = det.estimate(grader("medium", confidence=0.80, size_ref=False), asset_type="road")
    check("no size reference drops it further", no_ref["confidence"] == 0.54
          and no_ref["confidence"] < plain["confidence"], f"got {no_ref['confidence']}")
    agree = det.estimate(
        grader("medium", confidence=0.80), asset_type="road",
        history=[{"severity": "medium"}, {"severity": "medium"}],
    )
    check("two earlier photos that agree raise it to 0.88",
          agree["confidence"] == 0.88, f"got {agree['confidence']}")
    one = det.estimate(grader("medium", confidence=0.80), asset_type="road",
                       history=[{"severity": "severe"}])
    check("history that disagrees gets no bonus", one["confidence"] == 0.80,
          f"got {one['confidence']}")
    high = det.estimate(
        grader("medium", confidence=1.0), asset_type="road",
        history=[{"severity": "medium"}, {"severity": "medium"}],
    )
    check("confidence never passes 0.95", high["confidence"] == th.CONFIDENCE_MAX,
          f"got {high['confidence']}")
    low = det.estimate(grader("medium", confidence=0.01, size_ref=False), asset_type="road")
    check("confidence never drops below 0.10", low["confidence"] == th.CONFIDENCE_MIN,
          f"got {low['confidence']}")


# --------------------------------------------------------------------------
def test_intervals() -> None:
    head("11. the adaptive re-check intervals (REAL seconds, not sim)")
    for sev in ("dangerous", "severe", "medium", "minor"):
        live = det.check_interval_seconds(sev, "live")
        demo = det.check_interval_seconds(sev, "demo")
        check(f"{sev:<9} live {live:>6} s / demo {demo:>5} s",
              live == th.CHECK_INTERVALS_REAL_SECONDS[sev]
              and demo == th.CHECK_INTERVALS_DEMO_SECONDS[sev] and demo < live,
              f"{live / 3600:.1f} h vs {demo / 60:.0f} min")
    check("no severity yet -> the daily default",
          det.check_interval_seconds(None) == th.DEFAULT_INTERVAL_SECONDS
          and det.check_interval_seconds(None, "demo") == th.DEFAULT_INTERVAL_SECONDS,
          f"{th.DEFAULT_INTERVAL_SECONDS} s")
    check("an unknown severity word -> the daily default",
          det.check_interval_seconds("catastrophic") == th.DEFAULT_INTERVAL_SECONDS, "")
    check("worse damage is always looked at more often",
          det.check_interval_seconds("dangerous") < det.check_interval_seconds("severe")
          < det.check_interval_seconds("medium") < det.check_interval_seconds("minor"), "")


# --------------------------------------------------------------------------
def test_reminders() -> None:
    head("12. reminder and overdue offsets (SIM days from detection)")
    offsets = det.reminder_offsets_days(180)
    names = [n for n, _ in offsets]
    days = [d for _, d in offsets]
    check("names in order", names == ["reminder_50", "reminder_85", "overdue"], str(names))
    check("a 180-day window reminds at 90, 153 and 180 days",
          days == [90.0, 153.0, 180.0], str(days))
    check("the offsets only ever move forward", days == sorted(days), "")
    repeats = det.overdue_repeats_days(180)
    check("three chases after the deadline, a quarter-window apart",
          repeats == [225.0, 270.0, 315.0] and len(repeats) == th.OVERDUE_MAX_REPEATS,
          str(repeats))
    check("a one-day window still produces sane offsets",
          det.reminder_offsets_days(1) == [("reminder_50", 0.5), ("reminder_85", 0.85),
                                           ("overdue", 1.0)], "")
    check("a zero or missing window is floored at one day",
          det.reminder_offsets_days(0)[2][1] == 1.0, "")


# --------------------------------------------------------------------------
def test_phrases() -> None:
    head("13. the sentence the UI shows")
    cases = [
        ({"window_min_days": 3, "window_max_days": 14}, "day"),
        ({"window_min_days": 30, "window_max_days": 60}, "week"),
        ({"window_min_days": 120, "window_max_days": 180}, "month"),
    ]
    for est, unit in cases:
        text = det.window_phrase(est)
        check(f"{est['window_min_days']}-{est['window_max_days']} days reads in {unit}s",
              unit in text and "estimate" in text, text)
    check("the worked example reads as the contract says",
          det.window_phrase({"window_min_days": 120, "window_max_days": 180}) ==
          "Likely to need repair in about 4 to 6 months — an estimate, not a fixed date.",
          det.window_phrase({"window_min_days": 120, "window_max_days": 180}))
    check("a phrase for every severity always says 'estimate'",
          all("estimate" in det.window_phrase(det.estimate(grader(s), asset_type="road"))
              for s in th.BASE_WINDOWS_DAYS), "")
    check("severity_from_estimate passes the word through",
          det.severity_from_estimate(det.estimate(grader("severe"), asset_type="road")) == "severe",
          "")
    check("severity_from_estimate copes with rubbish",
          det.severity_from_estimate({}) == "minor"
          and det.severity_from_estimate(None) == "minor", "")


# --------------------------------------------------------------------------
def test_malformed() -> None:
    head("14. a malformed grader must never crash the request")
    cases: list[tuple[str, object, dict]] = [
        ("empty dict", {}, {}),
        ("None instead of a dict", None, {}),
        ("a string instead of a dict", "boom", {}),
        ("unknown severity", {"severity": "apocalyptic"}, {}),
        ("None severity", {"severity": None, "asset_type": None}, {}),
        ("sizes as strings", {"severity": "medium", "est_width_mm": "30",
                              "est_length_cm": "nonsense"}, {}),
        ("confidence missing", {"severity": "severe", "water_present": True}, {}),
        ("confidence out of range", {"severity": "medium", "confidence": 42}, {}),
        ("history full of rubbish", {"severity": "medium"},
         {"history": [None, "x", {"severity": None}]}),
        ("negative frame counts", {"severity": "medium"},
         {"heavy_vehicle_frames": -3, "total_frames": -5}),
        ("more heavy frames than frames", {"severity": "medium"},
         {"heavy_vehicle_frames": 9, "total_frames": 2}),
    ]
    for name, bad, kwargs in cases:
        try:
            est = det.estimate(bad, asset_type=None, **kwargs)
            lo, hi = win(est)
            ok = (
                isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi
                and est["severity"] in th.BASE_WINDOWS_DAYS
                and est["asset_type"] in th.ASSET_WINDOW_FACTOR
                and th.CONFIDENCE_MIN <= est["confidence"] <= th.CONFIDENCE_MAX
                and isinstance(est["reasons"], list) and est["reasons"]
                and isinstance(est["log_only"], bool)
            )
            check(name, ok, f"{est['severity']}/{est['asset_type']} {lo}-{hi} days, "
                            f"confidence {est['confidence']}")
        except Exception as exc:                      # noqa: BLE001 - that is the point
            check(name, False, f"raised {type(exc).__name__}: {exc}")

    est = det.estimate({}, asset_type=None)
    check("the contract keys are all present",
          set(est) == {"window_min_days", "window_max_days", "confidence", "reasons",
                       "base_min_days", "base_max_days", "factors", "log_only",
                       "severity", "asset_type"}, str(sorted(est)))


# --------------------------------------------------------------------------
def main() -> int:
    line("=")
    print("CivicLens deterioration rules engine — unit tests")
    print(f"shared literals from: {MODELS_SOURCE}")
    line("=")

    test_base_windows()
    test_worked_example()
    test_asset_factors()
    test_heavy_load_bands()
    test_other_factors()
    test_invariants()
    test_hairline()
    test_growth()
    test_confidence()
    test_intervals()
    test_reminders()
    test_phrases()
    test_malformed()

    print()
    line("=")
    print(f"  {PASSED} passed, {FAILED} failed, {PASSED + FAILED} checks in total")
    line("=")
    if FAILED:
        print("  SOMETHING IS WRONG — see the FAIL rows above.")
        return 1
    print("  The rules engine behaves exactly as the contract describes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
