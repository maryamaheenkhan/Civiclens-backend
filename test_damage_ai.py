"""Offline test for the CivicLens damage AI.

    .venv/Scripts/python test_damage_ai.py

ZERO network calls: the one function that talks to a model
(``damage_ai._ask``) is replaced by a stub, so this script checks our own
logic — the reply cleaners, the hairline rule, the one-retry path, the shared
daily budget, the frame cache and the frame fingerprint — without spending a
single token.
"""

from __future__ import annotations

import json
import logging
import sys

from PIL import Image

from app.config import settings
from app.monitoring import damage_ai, models

# available() must be true for the service layer to run at all; the key is
# never used because _ask is stubbed out below.
settings.damage_api_key = "test-key-never-sent-anywhere"

# the warning lines are expected here, so keep the output readable
logging.getLogger("civiclens.damage").setLevel(logging.CRITICAL)

FAILURES: list[str] = []
IMG = Image.new("RGB", (320, 240), (110, 112, 116))


def line(char: str = "-") -> None:
    print(char * 74)


def section(title: str) -> None:
    print(f"\n{title}")
    line()


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  — ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


GOOD_SCREENER = {
    "damage_present": True,
    "asset_type": "road",
    "damage_type": "crack",
    "heavy_vehicle_count": 2,
    "needs_grading": True,
}

GOOD_GRADER = {
    "asset_type": "road",
    "damage_type": "pothole",
    "severity": "severe",
    "est_length_cm": 140,
    "est_width_mm": 8,
    "size_reference_available": True,
    "spreading_signs": True,
    "water_present": True,
    "reasons": ["Deep pothole across half the lane", "Edges are crumbling"],
    "confidence": 0.72,
}

GOOD_VERIFY = {
    "same_location": True,
    "repaired": True,
    "confidence": 0.86,
    "notes": "The crack has been sealed; the kerb and lamp post match the first photo.",
}


# ---------------------------------------------------------------------------
# 1. the reply cleaners
# ---------------------------------------------------------------------------


def test_cleaners() -> None:
    section("clean_screener")
    out = models.clean_screener(GOOD_SCREENER)
    check("good reply passes through", out == GOOD_SCREENER, json.dumps(out))

    check("None is rejected", models.clean_screener(None) is None)
    check("a list is rejected", models.clean_screener(["road"]) is None)
    check("a string is rejected", models.clean_screener("road") is None)

    out = models.clean_screener({})
    check(
        "missing keys get safe defaults",
        out
        == {
            "damage_present": False,
            "asset_type": "other",
            "damage_type": "other",
            "heavy_vehicle_count": 0,
            "needs_grading": False,
        },
        json.dumps(out),
    )

    out = models.clean_screener(
        {
            "damage_present": "yes",
            "asset_type": "flyover",
            "damage_type": "exploded",
            "heavy_vehicle_count": 999,
            "needs_grading": 1,
        }
    )
    check("unknown asset_type -> other", out["asset_type"] == "other")
    check("unknown damage_type -> other", out["damage_type"] == "other")
    check("heavy_vehicle_count clamped to 20", out["heavy_vehicle_count"] == 20)
    check("truthy strings become booleans", out["damage_present"] is True)

    out = models.clean_screener({"heavy_vehicle_count": -4})
    check("negative vehicle count -> 0", out["heavy_vehicle_count"] == 0)
    out = models.clean_screener({"heavy_vehicle_count": "lots"})
    check("unparseable vehicle count -> 0", out["heavy_vehicle_count"] == 0)

    section("clean_grader")
    out = models.clean_grader(GOOD_GRADER)
    check("good reply passes through", out == {**GOOD_GRADER, "est_length_cm": 140.0, "est_width_mm": 8.0})
    check("None is rejected", models.clean_grader(None) is None)
    check("a number is rejected", models.clean_grader(7) is None)

    out = models.clean_grader({})
    check("missing severity -> minor", out["severity"] == "minor")
    check("missing sizes -> None", out["est_length_cm"] is None and out["est_width_mm"] is None)
    check("missing confidence -> 0.5", out["confidence"] == 0.5)
    check("missing reasons -> []", out["reasons"] == [])

    out = models.clean_grader(
        {
            "severity": "CATASTROPHIC",
            "confidence": 4.5,
            "est_length_cm": -30,
            "est_width_mm": "wide",
            "reasons": ["ok", 42, None, "b" * 400, "c", "d", "e", "f"],
        }
    )
    check("unknown severity -> minor", out["severity"] == "minor")
    check("confidence clamped to 1.0", out["confidence"] == 1.0)
    check("negative length -> 0.0", out["est_length_cm"] == 0.0)
    check("unparseable width -> None", out["est_width_mm"] is None)
    check("reasons capped at 5", len(out["reasons"]) == 5, str(out["reasons"][:2]))
    check("long reason trimmed to 200 chars", max(len(r) for r in out["reasons"]) == 200)
    check("non-strings dropped from reasons", all(isinstance(r, str) for r in out["reasons"]))

    out = models.clean_grader({"confidence": -2})
    check("negative confidence clamped to 0.0", out["confidence"] == 0.0)
    out = models.clean_grader({"reasons": "one single string"})
    check("a bare string reason becomes a list", out["reasons"] == ["one single string"])

    section("clean_verification")
    out = models.clean_verification(GOOD_VERIFY)
    check("good reply passes through", out == GOOD_VERIFY, json.dumps(out))
    check("None is rejected", models.clean_verification(None) is None)
    out = models.clean_verification({})
    check(
        "missing keys get safe defaults",
        out == {"same_location": False, "repaired": False, "confidence": 0.5, "notes": ""},
        json.dumps(out),
    )
    out = models.clean_verification({"notes": 12, "confidence": "0.9", "repaired": "yes"})
    check("non-string notes -> empty string", out["notes"] == "")
    check("numeric string confidence parsed", out["confidence"] == 0.9)
    check("truthy string -> True", out["repaired"] is True)


# ---------------------------------------------------------------------------
# 2. the hairline rule, enforced in code
# ---------------------------------------------------------------------------


def test_hairline() -> None:
    section("hairline rule (a crack under 3 mm that is not spreading is minor)")

    base = dict(GOOD_GRADER, damage_type="crack", severity="severe")

    out = models.clean_grader(dict(base, est_width_mm=2, spreading_signs=False))
    check("2 mm, not spreading, severe -> forced to minor", out["severity"] == "minor")
    check("the reason is added", models.HAIRLINE_REASON in out["reasons"], out["reasons"][-1])

    out = models.clean_grader(dict(base, est_width_mm=2, spreading_signs=True))
    check("2 mm but spreading -> severity kept", out["severity"] == "severe")
    check("no hairline reason added", models.HAIRLINE_REASON not in out["reasons"])

    out = models.clean_grader(dict(base, est_width_mm=4, spreading_signs=False))
    check("4 mm, not spreading -> severity kept", out["severity"] == "severe")

    out = models.clean_grader(dict(base, est_width_mm=None, spreading_signs=False))
    check("unknown width -> severity kept", out["severity"] == "severe")

    out = models.clean_grader(dict(base, damage_type="pothole", est_width_mm=2, spreading_signs=False))
    check("a 2 mm pothole is not a hairline crack", out["severity"] == "severe")

    out = models.clean_grader(
        dict(base, est_width_mm=1, spreading_signs=False, reasons=["a", "b", "c", "d", "e"])
    )
    check("reasons stay at 5 after the rule fires", len(out["reasons"]) == 5)
    check("the hairline reason is still there", out["reasons"][-1] == models.HAIRLINE_REASON)

    section("severity helpers")
    check("SEVERITY_ORDER ranks the four words", models.SEVERITY_ORDER == {"minor": 1, "medium": 2, "severe": 3, "dangerous": 4})
    check("worse_of picks the worse one", models.worse_of("minor", "severe") == "severe")
    check("worse_of ignores None", models.worse_of(None, "medium") == "medium")
    check("worse_of of two Nones is None", models.worse_of(None, None) is None)
    check("worse_of ignores junk", models.worse_of("banana", "minor") == "minor")
    check("SEVERITY_TO_1_5 maps onto the old scale", models.SEVERITY_TO_1_5 == {"minor": 2, "medium": 3, "severe": 4, "dangerous": 5})
    check("every severity has a plain-English phrase", all(s in models.SEVERITY_WORDS for s in models.DAMAGE_SEVERITIES))


# ---------------------------------------------------------------------------
# 3. the retry path, the give-up path and the daily budget
# ---------------------------------------------------------------------------


class Stub:
    """Stands in for damage_ai._ask and records what it was asked."""

    def __init__(self, replies: list[str | None], repeat_last: bool = False) -> None:
        self.replies = replies
        self.repeat_last = repeat_last
        self.calls = 0
        self.bodies: list[list[dict]] = []
        self.models: list[str] = []
        self.timeouts: list[float] = []
        self.efforts: list[str] = []

    def __call__(self, content, schema, model, timeout, effort):
        self.calls += 1
        self.bodies.append(content)
        self.models.append(model)
        self.timeouts.append(timeout)
        self.efforts.append(effort)
        index = min(self.calls - 1, len(self.replies) - 1) if self.repeat_last else self.calls - 1
        return self.replies[index] if 0 <= index < len(self.replies) else None


def install(stub: Stub) -> None:
    damage_ai.reset_for_tests()
    damage_ai._ask = stub  # the only seam that would otherwise hit the network


def test_calls() -> None:
    original_ask = damage_ai._ask
    original_limit = settings.damage_daily_limit

    try:
        section("happy path (one call each)")
        stub = Stub([json.dumps(GOOD_SCREENER)])
        install(stub)
        out = damage_ai.screen(IMG)
        check("screen returns the cleaned dict", out == GOOD_SCREENER, json.dumps(out))
        check("the model was asked once", stub.calls == 1)
        check("the screener model was used", stub.models == [settings.screener_model], str(stub.models))
        check("the screener timeout is 20 s", stub.timeouts == [damage_ai.SCREENER_TIMEOUT])
        check("the screener runs at low effort", stub.efforts == ["low"])
        check("one call was counted", damage_ai.status()["calls_today"] == 1)

        stub = Stub([json.dumps(GOOD_GRADER)])
        install(stub)
        out = damage_ai.grade(IMG)
        check("grade returns the cleaned dict", out is not None and out["severity"] == "severe")
        check("the grader model was used", stub.models == [settings.grader_model], str(stub.models))
        check("the grader timeout is 45 s", stub.timeouts == [damage_ai.GRADER_TIMEOUT])
        check("the grader runs at medium effort", stub.efforts == ["medium"])

        stub = Stub([json.dumps(GOOD_VERIFY)])
        install(stub)
        out = damage_ai.verify_fix(IMG, IMG, "road", "crack")
        check("verify_fix returns the cleaned dict", out == GOOD_VERIFY, json.dumps(out))
        check("it sent two images and one prompt", len(stub.bodies[0]) == 3)
        check(
            "the prompt names the asset and the damage",
            "road" in stub.bodies[0][2]["text"] and "crack" in stub.bodies[0][2]["text"],
        )

        section("one retry when the reply is not usable JSON")
        stub = Stub(["this is not JSON at all", json.dumps(GOOD_GRADER)])
        install(stub)
        out = damage_ai.grade(IMG)
        check("the retry's reply is returned", out is not None and out["damage_type"] == "pothole")
        check("the model was asked exactly twice", stub.calls == 2, f"calls={stub.calls}")
        check("the first attempt had no nudge", len(stub.bodies[0]) == 2)
        check(
            "the retry appended the nudge",
            stub.bodies[1][-1]["text"] == damage_ai.RETRY_NUDGE,
            stub.bodies[1][-1]["text"][:40] + "...",
        )
        check("both attempts counted against the budget", damage_ai.status()["calls_today"] == 2)

        stub = Stub(['"a bare string, not an object"', json.dumps(GOOD_SCREENER)])
        install(stub)
        out = damage_ai.screen(IMG)
        check("valid JSON that is not an object also retries", out == GOOD_SCREENER)
        check("still exactly two calls", stub.calls == 2, f"calls={stub.calls}")

        section("giving up after the retry")
        stub = Stub(["{not json", "still not json"])
        install(stub)
        out = damage_ai.screen(IMG)
        check("screen returns None", out is None)
        check("it stopped at two calls", stub.calls == 2, f"calls={stub.calls}")

        stub = Stub(["<html>rubbish</html>"], repeat_last=True)
        install(stub)
        out = damage_ai.grade(IMG)
        check("grade returns None", out is None)
        check("it stopped at two calls, not more", stub.calls == 2, f"calls={stub.calls}")

        stub = Stub([None])
        install(stub)
        out = damage_ai.grade(IMG)
        check("a hard API failure returns None without a retry", out is None and stub.calls == 1,
              f"calls={stub.calls}")

        section("shared daily budget")
        settings.damage_daily_limit = 1
        stub = Stub([json.dumps(GOOD_SCREENER)], repeat_last=True)
        install(stub)
        first = damage_ai.screen(IMG)
        check("the first call goes through", first == GOOD_SCREENER)
        second = damage_ai.screen(IMG)
        check("the second call returns None", second is None)
        check("the model was never asked again", stub.calls == 1, f"calls={stub.calls}")
        check("the counter sits at the limit", damage_ai.status()["calls_today"] == 1)
        check("the grader shares the same pot", damage_ai.grade(IMG) is None and stub.calls == 1)
        settings.damage_daily_limit = original_limit

        section("no key configured")
        settings.damage_api_key = ""
        saved_anthropic = settings.anthropic_api_key
        settings.anthropic_api_key = ""
        stub = Stub([json.dumps(GOOD_SCREENER)], repeat_last=True)
        install(stub)
        check("available() is false", damage_ai.available() is False)
        check("screen returns None without asking", damage_ai.screen(IMG) is None and stub.calls == 0)
        check("status reports the engine as off", damage_ai.status()["engine"] == "off")
        settings.anthropic_api_key = saved_anthropic
        settings.damage_api_key = "test-key-never-sent-anywhere"

    finally:
        damage_ai._ask = original_ask
        settings.damage_daily_limit = original_limit
        damage_ai.reset_for_tests()


# ---------------------------------------------------------------------------
# 4. frame cache and fingerprint
# ---------------------------------------------------------------------------


def test_cache() -> None:
    section("frame fingerprint")
    a = damage_ai.digest_bytes(b"frame-one")
    check("digest_bytes is stable", a == damage_ai.digest_bytes(b"frame-one"), a[:16] + "...")
    check("different bytes, different digest", a != damage_ai.digest_bytes(b"frame-two"))
    check("it is a sha256 hex string", len(a) == 64 and all(c in "0123456789abcdef" for c in a))
    check("empty bytes still work", len(damage_ai.digest_bytes(b"")) == 64)

    section("frame cache")
    damage_ai.reset_for_tests()
    digest = damage_ai.digest_bytes(b"frame-one")
    check("an unknown digest misses", damage_ai.frame_cache_get(digest) is None)
    damage_ai.frame_cache_put(digest, GOOD_SCREENER)
    check("what went in comes back", damage_ai.frame_cache_get(digest) == GOOD_SCREENER)
    check("a different digest still misses", damage_ai.frame_cache_get("deadbeef") is None)

    original_ttl = settings.frame_cache_seconds
    try:
        settings.frame_cache_seconds = -1
        damage_ai.frame_cache_put("stale", GOOD_SCREENER)
        check("an expired entry is not returned", damage_ai.frame_cache_get("stale") is None)
    finally:
        settings.frame_cache_seconds = original_ttl

    for i in range(520):
        damage_ai.frame_cache_put(damage_ai.digest_bytes(f"f{i}".encode()), GOOD_SCREENER)
    check(
        "the cache is pruned at 500 entries",
        len(damage_ai._frame_cache) <= damage_ai._CACHE_MAX,
        f"size={len(damage_ai._frame_cache)}",
    )
    damage_ai.reset_for_tests()
    check("reset_for_tests empties the cache", len(damage_ai._frame_cache) == 0)


def main() -> int:
    print("CivicLens damage AI — offline checks (no network calls)")
    line("=")
    test_cleaners()
    test_hairline()
    test_calls()
    test_cache()

    print()
    line("=")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
