"""HTTP endpoints for live monitoring ("CCTV mode").

Everything here is thin: it checks who is calling, reads the request, hands the
work to `app.monitoring.service` and returns the result. The interesting code
is in the monitoring package.

The AI key never leaves the server — `GET /config` tells the browser the model
*names* and the thresholds, and nothing else.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..monitoring import clock, damage_ai, scheduler, service, store
from ..monitoring.models import ASSET_TYPES, MONITOR_MODES, MONITOR_STATUSES
from ..security import Caller, current_user

log = logging.getLogger("civiclens.monitor")
router = APIRouter(prefix="/api/monitoring")

MAX_BYTES = 4 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}


async def _read_image(file: UploadFile) -> tuple[bytes, str]:
    ctype = (file.content_type or "image/jpeg").split(";")[0]
    if ctype not in ALLOWED:
        raise HTTPException(415, "Please send a JPEG, PNG or WebP image.")
    data = await file.read()
    if not data:
        raise HTTPException(400, "The frame was empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That image is larger than 4 MB.")
    return data, ctype


def _own_monitor(monitor_id: str, caller: Caller) -> dict:
    """Fetch a monitor the caller is allowed to see. Officials see them all."""
    monitor = store.get_monitor(monitor_id)
    if monitor is None:
        raise HTTPException(404, "That watch does not exist.")
    if monitor.get("owner_id") != caller.id and not caller.is_official:
        raise HTTPException(403, "That watch belongs to someone else.")
    return monitor


def _clock_owner(monitor: dict, caller: Caller) -> str:
    """The simulated clock belongs to whoever owns the watch, so an official
    looking at a resident's watch sees the same sped-up demo time."""
    return str(monitor.get("owner_id") or caller.id)


# ---------------------------------------------------------------------------


@router.get("/config")
def config(caller: Caller = Depends(current_user)) -> dict:
    return service.config_payload()


@router.get("/health")
def health(caller: Caller = Depends(current_user)) -> dict:
    return {"ok": True, "damage_ai": damage_ai.status()}


# ------------------------------------------------------------------ monitors


class MonitorBody(BaseModel):
    label: str = Field(default="Live watch", max_length=120)
    asset_type: str = "road"
    lat: float | None = None
    lng: float | None = None
    address: str | None = Field(default=None, max_length=300)
    mode: str = "live"


@router.get("/monitors")
def list_monitors(caller: Caller = Depends(current_user)) -> list[dict]:
    return store.list_monitors(caller.id, all_owners=caller.is_official)


@router.post("/monitors")
def create_monitor(body: MonitorBody, caller: Caller = Depends(current_user)) -> dict:
    if body.asset_type not in ASSET_TYPES:
        raise HTTPException(400, f"Unknown asset type. Pick one of: {', '.join(ASSET_TYPES)}.")
    if body.mode not in MONITOR_MODES:
        raise HTTPException(400, "Mode must be 'live' or 'demo'.")
    try:
        return store.create_monitor(
            caller.id,
            label=body.label.strip() or "Live watch",
            asset_type=body.asset_type,
            lat=body.lat,
            lng=body.lng,
            address=body.address,
            mode=body.mode,
        )
    except Exception as exc:
        log.exception("could not create the monitor")
        raise HTTPException(500, f"The watch could not be started: {exc}")


@router.get("/monitors/{monitor_id}")
def get_monitor(monitor_id: str, caller: Caller = Depends(current_user)) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    return {
        "monitor": monitor,
        "observations": store.list_observations(monitor_id, limit=40),
        "alerts": store.list_alerts(monitor_id=monitor_id),
        "clock": clock.get_clock(_clock_owner(monitor, caller)),
    }


class StateBody(BaseModel):
    status: str | None = None
    asset_type: str | None = None
    mode: str | None = None
    label: str | None = Field(default=None, max_length=120)


@router.post("/monitors/{monitor_id}/state")
def set_state(monitor_id: str, body: StateBody, caller: Caller = Depends(current_user)) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    patch: dict = {}
    if body.status is not None:
        if body.status not in MONITOR_STATUSES:
            raise HTTPException(400, "Unknown status.")
        patch["status"] = body.status
    if body.asset_type is not None:
        if body.asset_type not in ASSET_TYPES:
            raise HTTPException(400, "Unknown asset type.")
        patch["asset_type"] = body.asset_type
    if body.mode is not None:
        if body.mode not in MONITOR_MODES:
            raise HTTPException(400, "Mode must be 'live' or 'demo'.")
        patch["mode"] = body.mode
    if body.label is not None:
        patch["label"] = body.label.strip() or monitor.get("label") or "Live watch"
    if not patch:
        return monitor
    return store.update_monitor(monitor_id, patch) or monitor


# ------------------------------------------------------------------- frames


@router.post("/monitors/{monitor_id}/frame")
async def post_frame(
    monitor_id: str,
    image: UploadFile = File(...),
    rain: bool = Form(default=False),
    caller: Caller = Depends(current_user),
) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    data, ctype = await _read_image(image)
    try:
        return service.ingest_frame(
            monitor, data, ctype, _clock_owner(monitor, caller), rain_recent=rain
        )
    except Exception as exc:
        log.exception("frame analysis failed")
        raise HTTPException(500, f"That frame could not be checked: {exc}")


@router.post("/monitors/{monitor_id}/photo")
async def post_photo(
    monitor_id: str,
    image: UploadFile = File(...),
    rain: bool = Form(default=False),
    caller: Caller = Depends(current_user),
) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    data, ctype = await _read_image(image)
    try:
        return service.ingest_photo(
            monitor, data, ctype, _clock_owner(monitor, caller), rain_recent=rain
        )
    except Exception as exc:
        log.exception("photo analysis failed")
        raise HTTPException(500, f"That photo could not be analysed: {exc}")


class SampleBody(BaseModel):
    sample: str
    rain: bool = False


@router.post("/monitors/{monitor_id}/sample")
def post_sample(monitor_id: str, body: SampleBody, caller: Caller = Depends(current_user)) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    try:
        return service.ingest_sample(
            monitor, body.sample, _clock_owner(monitor, caller), rain_recent=body.rain
        )
    except service.SampleMissing as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        log.exception("sample analysis failed")
        raise HTTPException(500, f"That sample could not be analysed: {exc}")


@router.post("/monitors/{monitor_id}/proof")
async def post_proof(
    monitor_id: str,
    image: UploadFile = File(...),
    caller: Caller = Depends(current_user),
) -> dict:
    monitor = _own_monitor(monitor_id, caller)
    data, ctype = await _read_image(image)
    try:
        return service.ingest_proof(monitor, data, ctype, _clock_owner(monitor, caller))
    except service.NothingToCompare as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:
        log.exception("proof check failed")
        raise HTTPException(500, f"The repair check could not run: {exc}")


@router.post("/monitors/{monitor_id}/sample-proof")
def post_sample_proof(
    monitor_id: str, body: SampleBody, caller: Caller = Depends(current_user)
) -> dict:
    """Demo mode: use one of the bundled 'after' photos as the repair proof."""
    monitor = _own_monitor(monitor_id, caller)
    try:
        sample = service.find_sample(body.sample)
        data = service.read_sample_bytes(sample)
        return service.ingest_proof(monitor, data, "image/jpeg", _clock_owner(monitor, caller))
    except service.SampleMissing as exc:
        raise HTTPException(404, str(exc))
    except service.NothingToCompare as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:
        log.exception("sample proof check failed")
        raise HTTPException(500, f"The repair check could not run: {exc}")


# -------------------------------------------------------------------- clock


class ClockBody(BaseModel):
    speed: float | None = None
    paused: bool | None = None
    reset: bool = False


@router.get("/clock")
def get_clock(caller: Caller = Depends(current_user)) -> dict:
    return clock.get_clock(caller.id)


@router.post("/clock")
def set_clock(body: ClockBody, caller: Caller = Depends(current_user)) -> dict:
    return clock.set_clock(caller.id, speed=body.speed, paused=body.paused, reset=body.reset)


# ------------------------------------------------------------ alerts + tick


@router.get("/alerts")
def alerts(caller: Caller = Depends(current_user)) -> list[dict]:
    return store.list_alerts(owner_id=None if caller.is_official else caller.id)


@router.post("/tick")
def tick(caller: Caller = Depends(current_user)) -> dict:
    """Run the alert scheduler once. The background loop does this every few
    seconds anyway; the demo UI calls it so the professor never waits."""
    try:
        return scheduler.tick(None if caller.is_official else caller.id)
    except Exception as exc:
        log.exception("tick failed")
        raise HTTPException(500, f"The scheduler could not run: {exc}")
