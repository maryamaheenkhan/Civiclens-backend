"""Shared vocabulary for CivicLens live monitoring ("CCTV mode").

Every other monitoring module imports its words from here: the asset types, the
four-word damage scale, the JSON schemas the two models must answer with, and
the small coercion helpers that clean a model's reply.

Two things to keep in mind while reading:

* There are two unrelated severity scales in this app. The old complaint scale
  is 1-5 integers; the new damage scale is four words
  (minor / medium / severe / dangerous). ``SEVERITY_TO_1_5`` is the only bridge
  between them, so the monitoring screens can reuse the existing severity
  colours and chips.
* The ``clean_*`` helpers never raise and never reach the network. A model can
  reply with nonsense, a missing key or a number out of range; these helpers
  quietly straighten it out so the rules engine downstream only ever sees valid
  values. That also means the rules engine and the unit tests can import this
  module without an API key or an internet connection.
"""

from __future__ import annotations

from typing import Any, Literal

# ---------------------------------------------------------------------------
# shared literals (contract section 3)
# ---------------------------------------------------------------------------

ASSET_TYPES: tuple[str, ...] = (
    "road",
    "bridge",
    "wall",
    "pipe",
    "pole",
    "building",
    "other",
)

DAMAGE_SEVERITIES: tuple[str, ...] = ("minor", "medium", "severe", "dangerous")

DAMAGE_TYPES: tuple[str, ...] = (
    "crack",
    "pothole",
    "spalling",
    "erosion",
    "leak",
    "corrosion",
    "subsidence",
    "collision_damage",
    "none",
    "other",
)

MONITOR_MODES: tuple[str, ...] = ("live", "demo")

MONITOR_STATUSES: tuple[str, ...] = (
    "watching",
    "alerted",
    "paused",
    "repaired",
    "closed",
)

ALERT_KINDS: tuple[str, ...] = (
    "detected",
    "reminder_50",
    "reminder_85",
    "overdue",
    "verification_failed",
    "repaired",
)

OBSERVATION_SOURCES: tuple[str, ...] = (
    "screener",
    "grader",
    "upload",
    "sample",
    "proof",
)

AssetType = Literal["road", "bridge", "wall", "pipe", "pole", "building", "other"]
DamageSeverity = Literal["minor", "medium", "severe", "dangerous"]
DamageType = Literal[
    "crack",
    "pothole",
    "spalling",
    "erosion",
    "leak",
    "corrosion",
    "subsidence",
    "collision_damage",
    "none",
    "other",
]
MonitorMode = Literal["live", "demo"]
MonitorStatus = Literal["watching", "alerted", "paused", "repaired", "closed"]
AlertKind = Literal[
    "detected",
    "reminder_50",
    "reminder_85",
    "overdue",
    "verification_failed",
    "repaired",
]
ObservationSource = Literal["screener", "grader", "upload", "sample", "proof"]


# ---------------------------------------------------------------------------
# the damage scale, and how it reads to a person
# ---------------------------------------------------------------------------

#: How serious each word is. Bigger number = worse. Used to compare grades.
SEVERITY_ORDER: dict[str, int] = {"minor": 1, "medium": 2, "severe": 3, "dangerous": 4}

#: A short plain-English phrase for each grade, for chips and headings.
SEVERITY_WORDS: dict[str, str] = {
    "minor": "small, worth watching",
    "medium": "needs fixing within months",
    "severe": "needs fixing soon",
    "dangerous": "unsafe right now",
}

#: Bridge to the existing 1-5 complaint scale so monitoring can reuse the
#: severity colours and components the app already has.
SEVERITY_TO_1_5: dict[str, int] = {"minor": 2, "medium": 3, "severe": 4, "dangerous": 5}

#: Appended by ``clean_grader`` when it has to apply the hairline rule itself.
HAIRLINE_REASON = "Hairline crack under 3 mm, so it is logged as minor."


def worse_of(a: str | None, b: str | None) -> str | None:
    """The more serious of two damage grades. Either side may be None.

    A monitor keeps the worst grade it has ever seen, so this is how a new
    observation is folded into the old one.
    """
    known = [s for s in (a, b) if isinstance(s, str) and s in SEVERITY_ORDER]
    if not known:
        return None
    return max(known, key=lambda s: SEVERITY_ORDER[s])


# ---------------------------------------------------------------------------
# JSON schemas (contract section 4) — same shape claude_vision.py already uses
# ---------------------------------------------------------------------------

SCREENER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "damage_present": {"type": "boolean"},
        "asset_type": {"type": "string", "enum": list(ASSET_TYPES)},
        "damage_type": {"type": "string", "enum": list(DAMAGE_TYPES)},
        "heavy_vehicle_count": {"type": "integer"},
        "needs_grading": {"type": "boolean"},
    },
    "required": [
        "damage_present",
        "asset_type",
        "damage_type",
        "heavy_vehicle_count",
        "needs_grading",
    ],
    "additionalProperties": False,
}

GRADER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "asset_type": {"type": "string", "enum": list(ASSET_TYPES)},
        "damage_type": {"type": "string", "enum": list(DAMAGE_TYPES)},
        "severity": {"type": "string", "enum": list(DAMAGE_SEVERITIES)},
        # null is allowed: the grader often cannot judge size at all
        "est_length_cm": {"type": ["number", "null"]},
        "est_width_mm": {"type": ["number", "null"]},
        "size_reference_available": {"type": "boolean"},
        "spreading_signs": {"type": "boolean"},
        "water_present": {"type": "boolean"},
        "reasons": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": [
        "asset_type",
        "damage_type",
        "severity",
        "est_length_cm",
        "est_width_mm",
        "size_reference_available",
        "spreading_signs",
        "water_present",
        "reasons",
        "confidence",
    ],
    "additionalProperties": False,
}

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "same_location": {"type": "boolean"},
        "repaired": {"type": "boolean"},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["same_location", "repaired", "confidence", "notes"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# coercion helpers — these never raise
# ---------------------------------------------------------------------------


def _one_of(value: Any, allowed: tuple[str, ...], fallback: str) -> str:
    """Keep the value only if it is one of the words we recognise."""
    if isinstance(value, str):
        word = value.strip().lower()
        if word in allowed:
            return word
    return fallback


def _unit(value: Any, default: float = 0.5) -> float:
    """A 0..1 confidence. Anything unparseable becomes the default."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _count(value: Any, high: int = 20) -> int:
    """A small non-negative count, e.g. heavy vehicles in one frame."""
    try:
        return max(0, min(high, int(float(value))))
    except (TypeError, ValueError):
        return 0


def _measure(value: Any) -> float | None:
    """A size in cm or mm: a non-negative float, or None when unknown."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return max(0.0, number)


def _reasons(value: Any, limit: int = 5) -> list[str]:
    """At most `limit` short strings. Anything that is not a string is dropped."""
    if isinstance(value, str):  # a model sometimes sends one string, not a list
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()[:200]
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def clean_screener(data: Any) -> dict | None:
    """Straighten out one screener reply. None only when it is not a dict."""
    if not isinstance(data, dict):
        return None
    return {
        "damage_present": bool(data.get("damage_present")),
        "asset_type": _one_of(data.get("asset_type"), ASSET_TYPES, "other"),
        "damage_type": _one_of(data.get("damage_type"), DAMAGE_TYPES, "other"),
        "heavy_vehicle_count": _count(data.get("heavy_vehicle_count")),
        "needs_grading": bool(data.get("needs_grading")),
    }


def clean_grader(data: Any) -> dict | None:
    """Straighten out one grader reply. None only when it is not a dict.

    This is also where the hairline rule is enforced. The prompt asks for it,
    but a prompt is a request, not a guarantee, so the rule lives in code too: a
    crack narrower than 3 mm with no signs of spreading is logged as minor and
    never alerts.
    """
    if not isinstance(data, dict):
        return None
    out = {
        "asset_type": _one_of(data.get("asset_type"), ASSET_TYPES, "other"),
        "damage_type": _one_of(data.get("damage_type"), DAMAGE_TYPES, "other"),
        "severity": _one_of(data.get("severity"), DAMAGE_SEVERITIES, "minor"),
        "est_length_cm": _measure(data.get("est_length_cm")),
        "est_width_mm": _measure(data.get("est_width_mm")),
        "size_reference_available": bool(data.get("size_reference_available")),
        "spreading_signs": bool(data.get("spreading_signs")),
        "water_present": bool(data.get("water_present")),
        "reasons": _reasons(data.get("reasons")),
        "confidence": _unit(data.get("confidence")),
    }

    width = out["est_width_mm"]
    if (
        out["damage_type"] == "crack"
        and width is not None
        and width < 3.0
        and not out["spreading_signs"]
    ):
        out["severity"] = "minor"
        if HAIRLINE_REASON not in out["reasons"]:
            out["reasons"] = out["reasons"][:4] + [HAIRLINE_REASON]

    return out


def clean_verification(data: Any) -> dict | None:
    """Straighten out one before/after reply. None only when it is not a dict."""
    if not isinstance(data, dict):
        return None
    notes = data.get("notes")
    return {
        "same_location": bool(data.get("same_location")),
        "repaired": bool(data.get("repaired")),
        "confidence": _unit(data.get("confidence")),
        "notes": (notes.strip()[:500] if isinstance(notes, str) else ""),
    }
