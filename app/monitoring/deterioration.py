"""The deterioration rules engine — our own code decides the timeline.

The language model never says when something must be fixed. It only describes
what it can see: how wide the crack is, whether water is standing on it,
whether it looks like it is spreading. This module turns that description into
"it will probably need fixing in 4 to 6 months", using arithmetic a student can
do on paper and read aloud in a viva:

    window = the base window for the severity word          (thresholds.BASE_WINDOWS_DAYS)
             x a multiplier for the kind of asset           (thresholds.ASSET_WINDOW_FACTOR)
             x one shortening factor per piece of bad news   (heavy load, water,
                                                              rain, spreading, size)

Worked example, the reference case. A medium crack on a road starts at 120 to
180 days. The road factor is 1.0, so it stays 120 to 180. Heavy vehicles were
seen in 3 of the last 5 frames (a share of 0.6, which is the worst band, 0.60)
and a road feels heavy vehicles fully (sensitivity 1.0), so the factor stays
0.60. Standing water gives 0.75, again at full strength on a road. The window
becomes 120 x 0.60 x 0.75 = 54 days to 180 x 0.60 x 0.75 = 81 days.

Three rules hold for every input:

* a factor can only ever *shorten* a window, never lengthen it;
* no window is shorter than one day, and a `dangerous` window is never longer
  than two weeks;
* a malformed or half-empty grader dict still returns a valid estimate. This
  code runs inside a web request and must never crash it.

There is no I/O here: no database, no network, no clock. Same input, same
answer, every time.
"""

from __future__ import annotations

from .models import ASSET_TYPES, DAMAGE_SEVERITIES, SEVERITY_ORDER
from .thresholds import (
    ASSET_HEAVY_LOAD_SENSITIVITY,
    ASSET_WATER_SENSITIVITY,
    ASSET_WINDOW_FACTOR,
    BASE_WINDOWS_DAYS,
    BIG_LENGTH_CM,
    BIG_SIZE_FACTOR,
    BIG_WIDTH_MM,
    CHECK_INTERVALS_DEMO_SECONDS,
    CHECK_INTERVALS_REAL_SECONDS,
    CONFIDENCE_AGREEMENT_BONUS,
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    CONFIDENCE_NO_SIZE_REFERENCE,
    CONFIDENCE_SINGLE_OBSERVATION,
    DANGEROUS_MAX_DAYS,
    DEFAULT_INTERVAL_SECONDS,
    GROWTH_RATIO,
    HAIRLINE_WIDTH_MM,
    HEAVY_LOAD_FACTORS,
    MIN_WINDOW_DAYS,
    OVERDUE_MAX_REPEATS,
    OVERDUE_REPEAT_FRACTION,
    RAIN_FACTOR,
    REMINDER_FRACTIONS,
    SPREADING_FACTOR,
    WATER_FACTOR,
)

__all__ = [
    "estimate",
    "growth_detected",
    "check_interval_seconds",
    "reminder_offsets_days",
    "overdue_repeats_days",
    "window_phrase",
    "severity_from_estimate",
]

# Fallbacks used only when `models.py` hands us something unexpected. The real
# lists live there; these keep the engine working instead of raising.
DEFAULT_ASSET_TYPE = "other"
DEFAULT_SEVERITY = "minor"
MAX_REASONS = 6

# How to say each asset type in a sentence a resident would understand.
_ASSET_WORDS: dict[str, str] = {
    "road": "road",
    "bridge": "bridge",
    "wall": "wall",
    "pipe": "pipe",
    "pole": "pole",
    "building": "building",
    "other": "structure",
}


# --------------------------------------------------------------- small helpers


def _known_assets() -> tuple[str, ...]:
    """The asset words we accept. Falls back to the keys we have numbers for."""
    try:
        names = tuple(str(a) for a in ASSET_TYPES)
    except TypeError:
        names = ()
    return names or tuple(ASSET_WINDOW_FACTOR)


def _known_severities() -> tuple[str, ...]:
    """The severity words we accept, from `models.py`, however it spells them."""
    try:
        names = tuple(str(s) for s in DAMAGE_SEVERITIES)
    except TypeError:
        names = ()
    if not names:
        # SEVERITY_ORDER may be a ranking dict or just a list, worst or best
        # first. Either way its names are the severity words.
        try:
            names = tuple(str(s) for s in SEVERITY_ORDER)
        except TypeError:
            names = ()
    return names or tuple(BASE_WINDOWS_DAYS)


def _normalize_asset(value: object) -> str:
    """Any asset word we do not have numbers for becomes "other"."""
    if not isinstance(value, str):
        return DEFAULT_ASSET_TYPE
    word = value.strip().lower()
    if word in ASSET_WINDOW_FACTOR:
        return word
    if word in _known_assets():
        # models.py knows this asset word but we have no numbers for it yet,
        # so treat it as the neutral case rather than guessing.
        return DEFAULT_ASSET_TYPE
    return DEFAULT_ASSET_TYPE


def _normalize_severity(value: object) -> str:
    """Any severity word we do not have a base window for becomes "minor"."""
    if not isinstance(value, str):
        return DEFAULT_SEVERITY
    word = value.strip().lower()
    if word in BASE_WINDOWS_DAYS:
        return word
    if word in _known_severities():
        # models.py knows the word but we have no window for it: be cautious.
        return DEFAULT_SEVERITY
    return DEFAULT_SEVERITY


def _num(value: object) -> float | None:
    """A measurement as a float, or None for "the grader could not tell"."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str):
        try:
            out = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    if out != out or out in (float("inf"), float("-inf")):  # NaN / infinity
        return None
    return out


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _round_days(value: float) -> int:
    """Half-up rounding, so 2.5 days becomes 3 and nobody argues in the viva."""
    return int(value + 0.5) if value >= 0 else 0


def _soften(factor: float, sensitivity: float) -> float:
    """Scale a penalty by how much this asset actually cares about it.

    A factor of 0.60 at sensitivity 1.0 stays 0.60; at sensitivity 0.3 it only
    bites a third as hard, so 1 - (1 - 0.60) * 0.3 = 0.88. That is how heavy
    lorries hammer a road but barely touch a wall.
    """
    s = max(0.0, min(1.0, float(sensitivity)))
    return 1.0 - (1.0 - float(factor)) * s


def _percent_off(multiplier: float) -> int:
    """0.60 -> 40, for sentences like "shortens it by about 40%"."""
    return int(round((1.0 - multiplier) * 100))


def _units_for(max_days: float) -> tuple[str, float]:
    """Pick days, weeks or months so the sentence reads naturally."""
    if max_days < 21:
        return "day", 1.0
    if max_days < 70:          # under ten weeks
        return "week", 7.0
    return "month", 30.0


def _span_words(min_days: float, max_days: float, *, plural: bool) -> str:
    """"4 to 6 months", or "6 month" when used as an adjective before "window"."""
    unit, divisor = _units_for(max_days)
    low = max(1, _round_days(min_days / divisor))
    high = max(low, _round_days(max_days / divisor))
    if low == high:
        return f"{high} {unit}{'s' if plural and high != 1 else ''}"
    return f"{low} to {high} {unit}{'s' if plural else ''}"


# -------------------------------------------------------------- growth check


def growth_detected(grader: dict, history: list[dict] | None) -> bool:
    """True when this photo measures at least 15% bigger than an earlier one.

    We compare against the *smallest* earlier reading of the same measure, so a
    single odd photo cannot hide real growth. A missing measurement means
    "cannot tell", which is not growth.
    """
    g = _dict(grader)
    past = [_dict(h) for h in (history or [])]
    for key in ("est_width_mm", "est_length_cm"):
        now = _num(g.get(key))
        if now is None:
            continue
        earlier = [v for v in (_num(h.get(key)) for h in past) if v is not None and v > 0]
        if not earlier:
            continue
        if now >= GROWTH_RATIO * min(earlier):
            return True
    return False


# ------------------------------------------------------------- the factors


def _heavy_load_band(share: float) -> float:
    """The raw multiplier for a share of frames with heavy vehicles in them."""
    if share <= 0:
        return 1.0
    for threshold, factor in HEAVY_LOAD_FACTORS:
        if share >= threshold:
            return factor
    return 1.0


def _heavy_load_factor(
    asset: str, heavy_frames: int, total_frames: int
) -> tuple[float, str, str] | None:
    total = max(0, int(total_frames or 0))
    seen = max(0, int(heavy_frames or 0))
    share = (seen / total) if total > 0 else 0.0
    raw = _heavy_load_band(share)
    if raw >= 1.0:
        return None
    sensitivity = ASSET_HEAVY_LOAD_SENSITIVITY.get(asset, 0.5)
    multiplier = _soften(raw, sensitivity)
    if multiplier >= 1.0:
        return None
    why = f"Heavy vehicles seen in {seen} of the last {total} frames"
    reason = (
        f"Heavy vehicles were seen in {seen} of the last {total} frames, "
        f"which shortens the window by about {_percent_off(multiplier)}%."
    )
    return multiplier, why, reason


def _water_factor(asset: str) -> tuple[float, str, str] | None:
    multiplier = _soften(WATER_FACTOR, ASSET_WATER_SENSITIVITY.get(asset, 0.5))
    if multiplier >= 1.0:
        return None
    return (
        multiplier,
        "Standing water is sitting on the damage",
        "Water is standing on the damage, which washes out the material underneath "
        f"and shortens the window by about {_percent_off(multiplier)}%.",
    )


def _rain_factor(asset: str) -> tuple[float, str, str] | None:
    multiplier = _soften(RAIN_FACTOR, ASSET_WATER_SENSITIVITY.get(asset, 0.5))
    if multiplier >= 1.0:
        return None
    return (
        multiplier,
        "There has been rain recently",
        "It has rained recently, so the damage keeps getting wet, which shortens "
        f"the window by about {_percent_off(multiplier)}%.",
    )


def _spreading_factor(said_spreading: bool, grew: bool) -> tuple[float, str, str] | None:
    if not (said_spreading or grew):
        return None
    if grew and not said_spreading:
        why = "It measures bigger than an earlier photo"
        head = "It has grown measurably since an earlier photo"
    elif said_spreading and grew:
        why = "Spreading signs, and it measures bigger than an earlier photo"
        head = "It shows spreading signs and has grown since an earlier photo"
    else:
        why = "The damage shows signs of spreading"
        head = "The damage already shows signs of spreading"
    multiplier = SPREADING_FACTOR
    return (
        multiplier,
        why,
        f"{head}, which is the strongest warning we have and shortens the window "
        f"by about {_percent_off(multiplier)}%.",
    )


def _size_factor(width_mm: float | None, length_cm: float | None) -> tuple[float, str, str] | None:
    big_width = width_mm is not None and width_mm >= BIG_WIDTH_MM
    big_length = length_cm is not None and length_cm >= BIG_LENGTH_CM
    if not (big_width or big_length):
        return None
    parts: list[str] = []
    if big_width:
        parts.append(f"about {_trim(width_mm)} mm wide")
    if big_length:
        parts.append(f"about {_trim(length_cm)} cm long")
    size_text = " and ".join(parts)
    multiplier = BIG_SIZE_FACTOR
    return (
        multiplier,
        f"The damage is already large ({size_text})",
        f"The damage is already large — {size_text} — so there is less sound "
        f"material left, which shortens the window by about {_percent_off(multiplier)}%.",
    )


def _trim(value: float | None) -> str:
    """Print 8.0 as "8" and 8.5 as "8.5"."""
    if value is None:
        return "?"
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


# ----------------------------------------------------------------- clamping


def _clamp_window(min_days: float, max_days: float, severity: str) -> tuple[int, int]:
    """Apply the floor, the ceiling and the ordering, then round to whole days."""
    lo, hi = float(min_days), float(max_days)
    if hi < lo:                       # defensive: never report a backwards window
        lo, hi = hi, lo
    if severity == "dangerous":
        hi = min(hi, float(DANGEROUS_MAX_DAYS))
        lo = min(lo, hi)
    lo = max(lo, float(MIN_WINDOW_DAYS))
    hi = max(hi, lo)
    lo_i = max(MIN_WINDOW_DAYS, _round_days(lo))
    hi_i = max(lo_i, _round_days(hi))
    if severity == "dangerous":
        hi_i = min(hi_i, DANGEROUS_MAX_DAYS)
        lo_i = min(lo_i, hi_i)
    return lo_i, hi_i


# ------------------------------------------------------------- the estimate


def estimate(
    grader: dict,
    *,
    asset_type: str | None = None,
    heavy_vehicle_frames: int = 0,
    total_frames: int = 0,
    rain_recent: bool = False,
    history: list[dict] | None = None,   # earlier grader dicts, oldest first
) -> dict:
    """Turn one grader reading into a deterioration window (contract section 5)."""
    g = _dict(grader)
    past = [_dict(h) for h in (history or [])]

    # 1. the two words everything else hangs off
    severity = _normalize_severity(g.get("severity"))
    asset = _normalize_asset(asset_type if asset_type is not None else g.get("asset_type"))
    asset_word = _ASSET_WORDS.get(asset, "structure")

    # 2. the base window for that severity word
    raw_min, raw_max = BASE_WINDOWS_DAYS.get(severity, BASE_WINDOWS_DAYS[DEFAULT_SEVERITY])

    # 3. the per-asset multiplier; this one may lengthen as well as shorten
    asset_factor = float(ASSET_WINDOW_FACTOR.get(asset, 1.0))
    base_min_f = float(raw_min) * asset_factor
    base_max_f = float(raw_max) * asset_factor
    base_min_days, base_max_days = _clamp_window(base_min_f, base_max_f, severity)

    reasons: list[str] = [
        f"{severity.capitalize()} damage on a {asset_word} starts at a "
        f"{_span_words(raw_min, raw_max, plural=False)} window."
    ]
    if asset_factor != 1.0:
        direction = "shorter" if asset_factor < 1.0 else "longer"
        change = int(round(abs(1.0 - asset_factor) * 100))
        reasons.append(
            f"A {asset_word} is treated as {change}% {direction} than the reference case "
            f"of a road, so we start from {base_min_days} to {base_max_days} days."
        )

    # 4. one shortening factor per piece of bad news
    grew = growth_detected(g, past)
    width_mm = _num(g.get("est_width_mm"))
    length_cm = _num(g.get("est_length_cm"))

    candidates: list[tuple[str, tuple[float, str, str] | None]] = [
        ("heavy_load", _heavy_load_factor(asset, heavy_vehicle_frames, total_frames)),
        ("water", _water_factor(asset) if bool(g.get("water_present")) else None),
        ("rain", _rain_factor(asset) if bool(rain_recent) else None),
        ("spreading", _spreading_factor(bool(g.get("spreading_signs")), grew)),
        ("size", _size_factor(width_mm, length_cm)),
    ]

    factors: list[dict] = []
    product = 1.0
    for name, found in candidates:
        if found is None:
            continue
        multiplier, why, reason = found
        if multiplier >= 1.0:          # only bad news is recorded
            continue
        product *= multiplier
        factors.append({"name": name, "multiplier": round(multiplier, 3), "why": why})
        reasons.append(reason)

    # 5. factors only ever shorten
    window_min_f = min(base_min_f * product, base_min_f)
    window_max_f = min(base_max_f * product, base_max_f)
    assert window_min_f <= base_min_f and window_max_f <= base_max_f, "factors must not lengthen"

    # 6. floor, ceiling, ordering, whole days
    window_min_days, window_max_days = _clamp_window(window_min_f, window_max_f, severity)

    if not factors:
        reasons.append(
            "Nothing else about this spot shortens the window — no heavy traffic, "
            "water or spreading was seen."
        )

    # 7. how sure we are
    confidence = _num(g.get("confidence"))
    if confidence is None:
        confidence = 0.5          # the grader did not say, so sit on the fence
    if not g.get("size_reference_available"):
        confidence *= CONFIDENCE_NO_SIZE_REFERENCE
    if not past:
        confidence *= CONFIDENCE_SINGLE_OBSERVATION
    elif sum(1 for h in past if _normalize_severity(h.get("severity")) == severity) >= 2:
        confidence *= CONFIDENCE_AGREEMENT_BONUS
    confidence = round(max(CONFIDENCE_MIN, min(CONFIDENCE_MAX, confidence)), 2)

    # 8. the hairline rule: record it, do not wake anybody up
    log_only = bool(
        str(g.get("damage_type") or "").strip().lower() == "crack"
        and width_mm is not None
        and width_mm <= HAIRLINE_WIDTH_MM
        and not g.get("spreading_signs")
        and severity == "minor"
    )

    return {
        "window_min_days": window_min_days,
        "window_max_days": window_max_days,
        "confidence": confidence,
        "reasons": reasons[:MAX_REASONS],
        "base_min_days": base_min_days,
        "base_max_days": base_max_days,
        "factors": factors,
        "log_only": log_only,
        "severity": severity,
        "asset_type": asset,
    }


# ------------------------------------------------- cadence and reminder timing


def check_interval_seconds(severity: str | None, mode: str = "live") -> int:
    """How long to wait before looking at this camera again, in REAL seconds.

    Contract section 6: deterioration runs on the simulated clock, but how often
    we sample the camera is real time — a phone camera cannot be sped up. Demo
    mode just uses a tighter ladder so a classroom sees movement.
    """
    table = (
        CHECK_INTERVALS_DEMO_SECONDS
        if str(mode or "").strip().lower() == "demo"
        else CHECK_INTERVALS_REAL_SECONDS
    )
    if not isinstance(severity, str):
        return DEFAULT_INTERVAL_SECONDS
    return int(table.get(severity.strip().lower(), DEFAULT_INTERVAL_SECONDS))


def reminder_offsets_days(window_max_days: int) -> list[tuple[str, float]]:
    """When the two reminders and the overdue alert fall, in SIM days from detection."""
    window = max(float(MIN_WINDOW_DAYS), float(window_max_days or 0))
    first, second = REMINDER_FRACTIONS
    return [
        ("reminder_50", first * window),
        ("reminder_85", second * window),
        ("overdue", window),
    ]


def overdue_repeats_days(window_max_days: int) -> list[float]:
    """The follow-up chases after the deadline, in SIM days from detection."""
    window = max(float(MIN_WINDOW_DAYS), float(window_max_days or 0))
    step = OVERDUE_REPEAT_FRACTION * window
    return [window + step * (n + 1) for n in range(OVERDUE_MAX_REPEATS)]


# --------------------------------------------------------------- UI wording


def window_phrase(estimate: dict) -> str:
    """One sentence for the UI. Always worded as an estimate, never a date."""
    est = _dict(estimate)
    lo = _num(est.get("window_min_days")) or float(MIN_WINDOW_DAYS)
    hi = _num(est.get("window_max_days")) or lo
    span = _span_words(lo, max(lo, hi), plural=True)
    return (
        f"Likely to need repair in about {span} — an estimate, not a fixed date."
    )


def severity_from_estimate(estimate: dict) -> str:
    """The damage severity word an estimate was built from."""
    return _normalize_severity(_dict(estimate).get("severity"))
