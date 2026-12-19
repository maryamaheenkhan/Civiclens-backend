"""The monitoring pipeline: frame -> screener -> grader -> estimate -> alerts.

This module is the only place that knows the whole story, so read it top to
bottom to understand "CCTV mode":

1. The browser samples a frame every few seconds and posts it here.
2. `ingest_frame` asks the cheap screener model "is anything damaged?". Most
   frames stop there — that is what keeps the API bill small.
3. When the screener flags damage, the expensive grader model measures it:
   how long, how wide, is it spreading, is there water.
4. `deterioration.estimate` — our own code, no model involved — turns those
   features into "this will probably need fixing in 4 to 6 months".
5. `scheduler.schedule_for_estimate` books the alert, the two reminders and
   the overdue escalation against the simulated clock.

The models never decide the timeline. They only describe the photo. That
separation is the point of the design: the estimate is auditable arithmetic a
person can check, not a number a model made up.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from functools import lru_cache
from pathlib import Path

from .. import pipeline, vision
from ..config import settings
from . import clock, damage_ai, deterioration, scheduler, store, thresholds
from .models import SEVERITY_ORDER

log = logging.getLogger("civiclens.monitor")

MONITOR_BUCKET = "monitor-images"

# The bundled demo photos live with the frontend so the browser can show the
# thumbnails; the backend reads the same files off disk when a sample is picked.
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public" / "samples" / "road-damage"

# How recently a monitor was graded, kept in memory. It only guards cost, so
# losing it on a restart is harmless.
_last_grade: dict[str, float] = {}
_grade_lock = threading.Lock()


class SampleMissing(Exception):
    """The demo sample asked for is not bundled with the app."""


class NothingToCompare(Exception):
    """A proof photo arrived for a monitor that has no 'before' photo yet."""


# ---------------------------------------------------------------------------
# The bundled demo samples
# ---------------------------------------------------------------------------


@lru_cache
def samples_manifest() -> list[dict]:
    """Read samples.json once. An empty list simply means demo mode has no
    pictures yet — the live camera still works."""
    path = SAMPLES_DIR / "samples.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        log.warning("no demo samples found at %s — demo mode will have no pictures", path)
        return []
    except Exception as exc:
        log.warning("could not read %s: %s", path, exc)
        return []
    items = data.get("samples") if isinstance(data, dict) else data
    return [s for s in (items or []) if isinstance(s, dict) and s.get("id")]


def find_sample(sample_id: str) -> dict:
    for s in samples_manifest():
        if s["id"] == sample_id:
            return s
    raise SampleMissing(f"there is no bundled sample called {sample_id!r}")


def read_sample_bytes(sample: dict) -> bytes:
    path = SAMPLES_DIR / str(sample.get("file") or "")
    try:
        return path.read_bytes()
    except Exception as exc:
        raise SampleMissing(f"the sample file {path.name} could not be read: {exc}") from exc


# ---------------------------------------------------------------------------
# What the browser is allowed to know
# ---------------------------------------------------------------------------


def config_payload() -> dict:
    """Thresholds, intervals and model NAMES. Never a key."""
    return {
        "asset_types": list(thresholds.ASSET_WINDOW_FACTOR.keys()),
        "severities": list(thresholds.BASE_WINDOWS_DAYS.keys()),
        "base_windows": {k: list(v) for k, v in thresholds.BASE_WINDOWS_DAYS.items()},
        "asset_factors": thresholds.ASSET_WINDOW_FACTOR,
        "intervals": {
            "live": thresholds.CHECK_INTERVALS_REAL_SECONDS,
            "demo": thresholds.CHECK_INTERVALS_DEMO_SECONDS,
        },
        "frame_interval_ms": {"live": 10_000, "demo": 4_000},
        "speeds": [
            {"value": 1, "label": "Real time"},
            {"value": 3600, "label": "1 hour a second"},
            {"value": 43200, "label": "1 month a minute"},
            {"value": 86400, "label": "2 months a minute"},
        ],
        "demo_default_speed": settings.demo_clock_speed,
        "samples": samples_manifest(),
        "models": {
            "screener": settings.screener_model,
            "grader": settings.grader_model,
            "available": damage_ai.available(),
        },
        "hairline_width_mm": thresholds.HAIRLINE_WIDTH_MM,
    }


# ---------------------------------------------------------------------------
# Shared steps
# ---------------------------------------------------------------------------


def _should_grade(monitor: dict, screener: dict) -> tuple[bool, str]:
    """Spending a grader call is the expensive decision, so it is made in one
    place and the reason is reported back to the UI."""
    if not screener.get("damage_present"):
        return False, "No damage in this frame."
    if not damage_ai.available():
        return False, "No AI key is configured, so only the screener ran."

    monitor_id = monitor["id"]
    with _grade_lock:
        last = _last_grade.get(monitor_id, 0.0)
    waited = time.time() - last
    if last and waited < settings.grader_min_gap_seconds:
        return False, (
            f"Already graded {int(waited)} seconds ago; the detailed model runs at most "
            f"once every {settings.grader_min_gap_seconds} seconds."
        )

    # The first sighting is always worth a grade, even if the screener was unsure.
    if not monitor.get("severity"):
        return True, "First damage seen on this watch."
    if screener.get("needs_grading"):
        return True, "The screener asked for a detailed look."
    return False, "The screener did not think a detailed look was needed."


def _mark_graded(monitor_id: str) -> None:
    with _grade_lock:
        _last_grade[monitor_id] = time.time()


def _run_grade(
    monitor: dict,
    data: bytes,
    content_type: str,
    owner_id: str,
    *,
    source: str,
    rain_recent: bool = False,
    store_image: bool = True,
) -> dict:
    """Grade one photo, compute the estimate from OUR rules, and book the alerts."""
    img = vision.open_image(data)
    grader = damage_ai.grade(img)
    _mark_graded(monitor["id"])

    if grader is None:
        return {
            "grader": None,
            "estimate": None,
            "observation_id": None,
            "monitor": monitor,
            "alerts": [],
            "note": "The detailed model could not answer this time, so the last known grade stands.",
        }

    heavy_frames, total_frames = store.frame_stats(monitor["id"])
    history = store.recent_grader_history(monitor["id"])
    estimate = deterioration.estimate(
        grader,
        asset_type=monitor.get("asset_type"),
        heavy_vehicle_frames=heavy_frames,
        total_frames=total_frames,
        rain_recent=rain_recent,
        history=history,
    )

    image_url = None
    if store_image:
        try:
            image_url = pipeline.upload_image(MONITOR_BUCKET, data, content_type)
        except Exception as exc:  # a storage hiccup must not lose the analysis
            log.warning("could not store the monitor photo: %s", exc)

    observation = store.add_observation(
        monitor["id"],
        source=source,
        sim_time=clock.sim_now(owner_id),
        image_url=image_url,
        grader=grader,
        estimate=estimate,
        severity=grader.get("severity"),
        heavy_vehicle_count=0,
    )
    observation_id = (observation or {}).get("id")

    alerts = scheduler.schedule_for_estimate(
        monitor,
        estimate,
        observation_id=observation_id,
        image_url=image_url,
        owner_id=owner_id,
    )
    store.update_monitor(monitor["id"], {"grades_run": int(monitor.get("grades_run") or 0) + 1})

    return {
        "grader": grader,
        "estimate": estimate,
        "observation_id": observation_id,
        "image_url": image_url,
        "monitor": store.get_monitor(monitor["id"]) or monitor,
        "alerts": alerts,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def ingest_frame(
    monitor: dict, data: bytes, content_type: str, owner_id: str, *, rain_recent: bool = False
) -> dict:
    """One sampled CCTV frame. Cheap by design."""
    digest = damage_ai.digest_bytes(data)

    cached = damage_ai.frame_cache_get(digest)
    if cached is not None:
        return {
            "screened": False,
            "skipped_reason": "This frame matched one already checked, so no AI call was needed.",
            "screener": cached,
            "graded": False,
            "grader": None,
            "estimate": None,
            "monitor": monitor,
            "alerts": [],
        }

    if not damage_ai.available():
        return {
            "screened": False,
            "skipped_reason": "No AI key is configured on the server.",
            "screener": None,
            "graded": False,
            "grader": None,
            "estimate": None,
            "monitor": monitor,
            "alerts": [],
        }

    img = vision.open_image(data)
    screener = damage_ai.screen(img)
    if screener is None:
        return {
            "screened": False,
            "skipped_reason": "The screener could not answer for this frame (it was skipped).",
            "screener": None,
            "graded": False,
            "grader": None,
            "estimate": None,
            "monitor": monitor,
            "alerts": [],
        }

    damage_ai.frame_cache_put(digest, screener)
    store.add_observation(
        monitor["id"],
        source="screener",
        sim_time=clock.sim_now(owner_id),
        screener=screener,
        heavy_vehicle_count=int(screener.get("heavy_vehicle_count") or 0),
    )
    store.update_monitor(
        monitor["id"], {"frames_screened": int(monitor.get("frames_screened") or 0) + 1}
    )

    grade_it, why = _should_grade(monitor, screener)
    if not grade_it:
        return {
            "screened": True,
            "skipped_reason": None,
            "screener": screener,
            "graded": False,
            "grade_skipped_reason": why,
            "grader": None,
            "estimate": None,
            "monitor": store.get_monitor(monitor["id"]) or monitor,
            "alerts": [],
        }

    graded = _run_grade(
        monitor, data, content_type, owner_id, source="grader", rain_recent=rain_recent
    )
    return {
        "screened": True,
        "skipped_reason": None,
        "screener": screener,
        "graded": graded["grader"] is not None,
        "grade_skipped_reason": None,
        **{k: graded[k] for k in ("grader", "estimate", "monitor", "alerts")},
        "observation_id": graded.get("observation_id"),
    }


def ingest_photo(
    monitor: dict, data: bytes, content_type: str, owner_id: str, *, rain_recent: bool = False
) -> dict:
    """A deliberately taken photo always reaches the grader — the person asked
    for a proper measurement, so the gap rule does not apply."""
    with _grade_lock:
        _last_grade.pop(monitor["id"], None)
    return _run_grade(
        monitor, data, content_type, owner_id, source="upload", rain_recent=rain_recent
    )


def ingest_sample(monitor: dict, sample_id: str, owner_id: str, *, rain_recent: bool = False) -> dict:
    """Demo mode: grade one of the bundled photos instead of the camera."""
    sample = find_sample(sample_id)
    data = read_sample_bytes(sample)
    with _grade_lock:
        _last_grade.pop(monitor["id"], None)

    asset = sample.get("asset_type")
    if asset and asset != monitor.get("asset_type"):
        store.update_monitor(monitor["id"], {"asset_type": asset})
        monitor = store.get_monitor(monitor["id"]) or {**monitor, "asset_type": asset}

    result = _run_grade(
        monitor, data, "image/jpeg", owner_id, source="sample", rain_recent=rain_recent
    )
    result["sample"] = sample
    return result


def ingest_proof(monitor: dict, data: bytes, content_type: str, owner_id: str) -> dict:
    """The official's 'it is fixed' photo. A failed check keeps the case open."""
    before_url = _latest_damage_image(monitor["id"])
    before_bytes = pipeline.fetch_image(before_url) if before_url else None
    if before_bytes is None:
        raise NothingToCompare(
            "There is no earlier damage photo for this watch yet, so there is nothing to compare against."
        )

    after_img = vision.open_image(data)
    verification = damage_ai.verify_fix(
        vision.open_image(before_bytes),
        after_img,
        str(monitor.get("asset_type") or "road"),
        _latest_damage_type(monitor["id"]),
    )
    if verification is None:
        verification = {
            "same_location": False,
            "repaired": False,
            "confidence": 0.0,
            "notes": "The check could not run this time, so the case stays open.",
        }

    after_url = None
    try:
        after_url = pipeline.upload_image(MONITOR_BUCKET, data, content_type)
    except Exception as exc:
        log.warning("could not store the proof photo: %s", exc)

    observation = store.add_observation(
        monitor["id"],
        source="proof",
        sim_time=clock.sim_now(owner_id),
        image_url=after_url,
        verification=verification,
    )

    outcome = scheduler.on_proof(
        monitor,
        verification,
        observation_id=(observation or {}).get("id"),
        image_url=after_url,
        owner_id=owner_id,
    )
    return {
        "verification": verification,
        "passed": bool(outcome.get("passed")),
        "before_image_url": before_url,
        "after_image_url": after_url,
        "monitor": outcome.get("monitor") or store.get_monitor(monitor["id"]) or monitor,
        "alerts": outcome.get("alerts") or [],
    }


# ---------------------------------------------------------------------------
# Small lookups
# ---------------------------------------------------------------------------


def _latest_damage_image(monitor_id: str) -> str | None:
    for obs in store.list_observations(monitor_id, limit=50):
        if obs.get("source") in ("grader", "upload", "sample") and obs.get("image_url"):
            return obs["image_url"]
    return None


def _latest_damage_type(monitor_id: str) -> str:
    for obs in store.list_observations(monitor_id, limit=50):
        grader = obs.get("grader") or {}
        if grader.get("damage_type"):
            return str(grader["damage_type"])
    return "crack"


def severity_rank(severity: str | None) -> int:
    return SEVERITY_ORDER.get(str(severity or ""), 0)
