"""The two-model damage AI for CivicLens live monitoring.

Two models share this module, and the split is the whole point of it:

* the **screener** (cheap, fast) looks at every sampled CCTV frame and answers
  one question: is there damage here worth measuring?
* the **grader** (expensive, careful) only runs on the frames the screener
  flags, and on photos a person uploads. It measures the damage and grades it
  on the four-word scale.

The same grader also does the before/after check on an official's proof photo.

Nothing in here ever decides *when* a repair is due — our own deterministic
rules engine does that from these features. The models only describe what they
can see.

Cost control is built in, because a camera pointed at a wall could otherwise
spend real money all afternoon: frames are downscaled hard, identical frames
are answered from a short-lived cache, and both models draw on one shared daily
call budget.

Every public function here returns ``None`` instead of raising. A monitoring
feed must survive a bad key, a rate limit or a nonsense reply — the caller just
skips that frame.

Provider note: ``DAMAGE_API_BASE_URL`` points this module's Anthropic client at
a different Anthropic-compatible endpoint (a proxy, a gateway, Bedrock-style
front door). It is **not** enough on its own for an OpenAI-shaped provider such
as OpenRouter: that needs a different client object and a different request
body, built right here in ``_get_client`` and ``_ask``. Setting the URL alone
would just fail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone

from PIL import Image

from .. import claude_vision
from ..config import settings
from .models import (
    GRADER_SCHEMA,
    SCREENER_SCHEMA,
    VERIFY_SCHEMA,
    clean_grader,
    clean_screener,
    clean_verification,
)

log = logging.getLogger("civiclens.damage")

# A frame must never stall the live feed, so the screener gets a short leash.
# The grader is allowed to think for longer because it only runs now and then.
SCREENER_TIMEOUT = 20.0
GRADER_TIMEOUT = 45.0

RETRY_NUDGE = (
    "Your previous reply was not valid JSON. Reply with only the JSON object, "
    "nothing else."
)

_lock = threading.Lock()
_usage = {"day": "", "calls": 0, "warned": False}
_client = None

# digest -> (expiry epoch seconds, result dict)
_frame_cache: dict[str, tuple[float, dict]] = {}
_CACHE_MAX = 500


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------


def available() -> bool:
    """True when a key is configured. Monitoring is off without one."""
    return bool(settings.damage_key)


def status() -> dict:
    """What the /config route reports. Model names only — never the key."""
    with _lock:
        today = datetime.now(timezone.utc).date().isoformat()
        calls = _usage["calls"] if _usage["day"] == today else 0
    return {
        "engine": "claude" if available() else "off",
        "screener_model": settings.screener_model,
        "grader_model": settings.grader_model,
        "calls_today": calls,
        "daily_limit": settings.damage_daily_limit,
    }


def _take_call() -> bool:
    """Count one API call against today's shared cap. False once it is reached.

    Exactly the same bookkeeping as ``claude_vision._take_call()``, except that
    the screener and the grader draw on the same pot: that is the number the
    student has to keep an eye on.
    """
    with _lock:
        today = datetime.now(timezone.utc).date().isoformat()
        if _usage["day"] != today:
            _usage["day"], _usage["calls"], _usage["warned"] = today, 0, False
        if _usage["calls"] >= settings.damage_daily_limit:
            if not _usage["warned"]:
                _usage["warned"] = True
                log.warning(
                    "Damage daily limit (%s) reached — monitoring stops calling models today",
                    settings.damage_daily_limit,
                )
            return False
        _usage["calls"] += 1
        return True


def _get_client():
    """One shared client for both models, built the first time it is needed."""
    global _client
    if _client is None:
        import anthropic

        kwargs: dict = {
            "api_key": settings.damage_key,
            "timeout": GRADER_TIMEOUT,  # per-request timeouts override this
            "max_retries": 1,
        }
        base = settings.damage_api_base_url.strip()
        if base:
            # The seam for pointing the damage models at another provider later
            # (a gateway or proxy that speaks the Anthropic API). Only set when
            # non-empty, so the default stays Anthropic's own endpoint.
            kwargs["base_url"] = base
        _client = anthropic.Anthropic(**kwargs)
    return _client


def reset_for_tests() -> None:
    """Clear the frame cache and the call counter. Used by the test script."""
    global _client
    with _lock:
        _usage["day"], _usage["calls"], _usage["warned"] = "", 0, False
    _frame_cache.clear()
    _client = None


# ---------------------------------------------------------------------------
# frame cache — a frame that has not changed must not cost anything
# ---------------------------------------------------------------------------


def digest_bytes(data: bytes) -> str:
    """A stable fingerprint of the raw frame bytes."""
    return hashlib.sha256(data).hexdigest()


def frame_cache_get(digest: str) -> dict | None:
    """The stored screener result for this frame, if it has not expired."""
    entry = _frame_cache.get(digest)
    if entry is None:
        return None
    expiry, result = entry
    if expiry < time.time():
        _frame_cache.pop(digest, None)
        return None
    return result


def frame_cache_put(digest: str, result: dict) -> None:
    """Remember this frame's result for FRAME_CACHE_SECONDS."""
    now = time.time()
    if len(_frame_cache) >= _CACHE_MAX:
        # Drop everything already expired; if that is not enough, drop the
        # entries closest to expiry. The cache is a saving, not a store.
        for key in [k for k, (exp, _) in _frame_cache.items() if exp < now]:
            _frame_cache.pop(key, None)
        while len(_frame_cache) >= _CACHE_MAX:
            oldest = min(_frame_cache, key=lambda k: _frame_cache[k][0])
            _frame_cache.pop(oldest, None)
    _frame_cache[digest] = (now + float(settings.frame_cache_seconds), result)


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the infrastructure inspector for CivicLens, an app that watches \
public assets — roads, bridges, walls, pipes, poles and buildings — so a city can fix damage \
before it becomes dangerous. You judge what you can actually see in the picture, in plain \
everyday English, and you say when you are unsure instead of guessing. You never describe \
people, faces or vehicle number plates, and you never invent detail that is not in the image."""

SCREENER_PROMPT = """This is one frame from a camera pointed at a piece of public infrastructure. \
You are the quick first look, so keep it simple and be strict.

1. damage_present: is there clear, visible damage to a public asset in this frame?
   Answer false for an asset that looks sound, for a blurred, dark or unclear frame, for an \
indoor scene, and for anything that is not public infrastructure (a person, a pet, food, a \
screenshot, a document, open sky, a plain empty street).
2. asset_type: which public asset is in the frame — road, bridge, wall, pipe, pole, building, \
or other. Pick the closest one even when there is no damage.
3. damage_type: the kind of damage you see — crack, pothole, spalling (concrete flaking off), \
erosion, leak, corrosion (rust), subsidence (sinking ground), collision_damage, or other. \
Use "none" when the asset looks sound.
4. heavy_vehicle_count: how many heavy vehicles are visible in this frame — lorries, buses, \
tankers, construction vehicles. Count 0 when there are none. Cars, bikes and people do not count.
5. needs_grading: should the careful measuring model look at this frame? Set it true only when \
there is real, visible damage worth measuring. Set it false for a sound asset, for an unclear \
frame, and for damage so faint you cannot be sure it is there."""

GRADER_PROMPT = """Look carefully at this picture of a damaged public asset and measure what \
you can see. This is the slow, careful pass, and the city will plan repairs from your answer.

1. asset_type: road, bridge, wall, pipe, pole, building, or other.
2. damage_type: crack, pothole, spalling, erosion, leak, corrosion, subsidence, \
collision_damage, none, or other.
3. severity: one of these four words, using these anchors.
   - minor: cosmetic. A hairline crack, light surface wear, a small stain. Nothing a person or \
a vehicle would notice.
   - medium: real damage that is spreading or will spread. A crack a few millimetres wide, a \
shallow pothole, a patch of flaking concrete.
   - severe: damage that already affects how the asset is used, or where the structure itself \
has started to fail. A wide open crack, a deep pothole that jolts a car, a leaning pole, \
concrete with the steel showing. Alligator or crocodile cracking — a web of interlocking cracks \
breaking an area of surface into loose plates — is severe even with no hole yet, because the \
layer underneath has already gone.
   - dangerous: a hole or break that could injure someone or wreck a vehicle today. A collapsed \
section, an open shaft, a pole about to fall, a bridge or wall with a structural break.
4. est_length_cm: roughly how long the damage is, in centimetres.
5. est_width_mm: roughly how wide it is, in millimetres (for a crack, the gap; for a pothole, \
the widest point).
   Give your best number for both whenever you can see the damage at all, even a rough one — \
the repair timeline is worked out from these two figures, so a number you are unsure of is far \
more use than no number. Scale from whatever is in the picture: road chippings are about 10 mm, \
a kerb is about 125 mm high, a lane line is about 100 mm wide, a coin is about 24 mm. Answer \
null only when the damage itself is too unclear in the photo to estimate — not merely because \
nothing of known size is in the frame.
6. size_reference_available: is there an object of known size in the frame to measure against — \
a kerb, a lane marking, a brick, a coin, a hand, a drain cover? Set this false when there is \
nothing to scale from. When it is false, still give your numbers, and say in one of your \
reasons that they are a guess without a reference object.
7. spreading_signs: is this damage visibly getting worse? Branching cracks, loose or crumbling \
edges, debris that has fallen out of it, a pattern that widens along its length.
8. water_present: is there standing water, a wet patch, or water running out of the damage? \
Water speeds decay, so this matters.
9. reasons: up to 3 short sentences in plain English explaining your grade — what you saw, not \
what you assume.
10. confidence: 0 to 1, honestly calibrated. 0.9 means you would stake the repair budget on it; \
0.4 means the picture is poor or the damage is ambiguous.

One firm rule: a hairline crack, under about 3 millimetres wide, with no signs of spreading, \
is minor. Never grade it medium, severe or dangerous, however long it runs."""

VERIFY_PROMPT = """The FIRST picture is the original damage CivicLens recorded: {damage} on a \
{asset}. The SECOND picture was taken by a city official as proof that it has now been repaired.

1. same_location: is the second picture the same spot as the first? Judge this from fixed \
landmarks only — kerbs, walls, buildings, poles, drain covers, road markings, the shapes around \
the damage. The lighting, the angle, the weather and the time of day will differ, and that is \
normal.
2. repaired: is the damage gone in the second picture? A proper repair looks filled, sealed, \
replaced or rebuilt. A picture taken from further away, a wet patch over the same damage, or a \
cone placed beside it is not a repair.
3. confidence: 0 to 1, honestly calibrated, covering both answers together.
4. notes: one or two short plain sentences for the case history, saying what you matched on and \
what changed, e.g. "The crack has been sealed with fresh tar; the kerb and lamp post match the \
first photo." Never describe people."""


# ---------------------------------------------------------------------------
# the one place we talk to a model
# ---------------------------------------------------------------------------


def _ask(
    content: list[dict],
    schema: dict,
    model: str,
    timeout: float,
    effort: str,
) -> str | None:
    """Send one request and hand back the model's raw text reply.

    This is deliberately the only function in the module that touches the
    network, and it returns the reply *unparsed*: parsing, validating and
    retrying all happen in ``_run`` above it. The test script replaces this one
    function, which is how the whole module is tested without a single API call.

    Returns None when the call itself failed — bad key, rate limit, no
    connection, or a reply that was cut short.
    """
    import anthropic

    kwargs = {
        "model": model,
        "max_tokens": 2000,
        "system": SYSTEM_PROMPT,
        "timeout": timeout,
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": schema},
        },
        "messages": [{"role": "user", "content": content}],
    }

    try:
        try:
            response = _get_client().messages.create(**kwargs)
        except (anthropic.BadRequestError, anthropic.APIStatusError) as exc:
            # Small, deliberate fallback: not every model accepts the "effort"
            # hint, and a model that does not rejects the whole request with a
            # 400. Drop the hint and try once more before giving up.
            message = str(getattr(exc, "message", "") or exc).lower()
            status_code = getattr(exc, "status_code", None)
            if status_code == 400 and ("effort" in message or "output_config" in message):
                log.info("%s rejected the effort hint — retrying without it", model)
                kwargs["output_config"] = {
                    "format": {"type": "json_schema", "schema": schema}
                }
                response = _get_client().messages.create(**kwargs)
            else:
                raise
    except anthropic.AuthenticationError:
        log.error("Damage models rejected the API key — skipping this frame")
        return None
    except anthropic.PermissionDeniedError as exc:
        log.error("Damage model permission denied (%s)", getattr(exc, "message", exc))
        return None
    except anthropic.RateLimitError:
        log.warning("Damage model %s rate limited — skipping this frame", model)
        return None
    except anthropic.APIStatusError as exc:
        # a 400 with a billing message lands here when the credit runs out
        log.error(
            "Damage model %s API error %s: %s",
            model,
            exc.status_code,
            getattr(exc, "message", exc),
        )
        return None
    except anthropic.APIConnectionError:
        log.warning("Damage model %s unreachable — skipping this frame", model)
        return None

    if response.stop_reason != "end_turn":
        log.warning("Damage model %s stopped with %s", model, response.stop_reason)
        return None

    usage = response.usage
    log.info(
        "Damage %s: %s in / %s out tokens",
        model,
        usage.input_tokens,
        usage.output_tokens,
    )
    return next((b.text for b in response.content if b.type == "text"), "")


def _run(
    content: list[dict],
    schema: dict,
    model: str,
    timeout: float,
    effort: str,
    cleaner,
) -> dict | None:
    """Ask once, and ask a second time if the first reply was not usable JSON.

    One retry only. After that we warn and return None: the caller degrades
    (skip the frame, or keep the last known grade and mark it stale) rather
    than showing the user an error.
    """
    if not available():
        return None

    for attempt in (1, 2):
        if not _take_call():  # the daily budget is shared by both models
            return None

        body = list(content)
        if attempt == 2:
            body.append({"type": "text", "text": RETRY_NUDGE})

        text = _ask(body, schema, model, timeout, effort)
        if text is None:
            return None  # a hard failure; _ask has already logged why

        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            data = None

        cleaned = cleaner(data) if data is not None else None
        if cleaned is not None:
            return cleaned

        if attempt == 1:
            log.warning("Damage model %s did not return usable JSON — asking once more", model)

    log.warning("Damage model %s failed twice — giving up on this image", model)
    return None


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def screen(img: Image.Image) -> dict | None:
    """The cheap triage pass on one sampled frame."""
    content = [
        claude_vision.image_block(img, settings.screener_max_px, 60),
        {"type": "text", "text": SCREENER_PROMPT},
    ]
    return _run(
        content,
        SCREENER_SCHEMA,
        settings.screener_model,
        SCREENER_TIMEOUT,
        "low",
        clean_screener,
    )


def grade(img: Image.Image) -> dict | None:
    """The careful measuring pass on a flagged frame or an uploaded photo."""
    content = [
        claude_vision.image_block(img, settings.grader_max_px, 85),
        {"type": "text", "text": GRADER_PROMPT},
    ]
    return _run(
        content,
        GRADER_SCHEMA,
        settings.grader_model,
        GRADER_TIMEOUT,
        "medium",
        clean_grader,
    )


def verify_fix(
    before: Image.Image,
    after: Image.Image,
    asset_type: str,
    damage_type: str,
) -> dict | None:
    """Before/after check on an official's proof photo. Uses the grader model."""
    prompt = VERIFY_PROMPT.format(
        asset=str(asset_type or "public asset").replace("_", " "),
        damage=str(damage_type or "damage").replace("_", " "),
    )
    content = [
        claude_vision.image_block(before, settings.grader_max_px, 85),
        claude_vision.image_block(after, settings.grader_max_px, 85),
        {"type": "text", "text": prompt},
    ]
    return _run(
        content,
        VERIFY_SCHEMA,
        settings.grader_model,
        GRADER_TIMEOUT,
        "medium",
        clean_verification,
    )
