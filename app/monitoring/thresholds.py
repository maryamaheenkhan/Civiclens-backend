"""Every tunable number in the monitoring feature, in one place.

If a professor asks "why four to six months?", the answer is a line in this
file. Nothing here has any logic — it is a list of named numbers with a plain
sentence each saying what it means and why it was chosen. The rules engine in
`deterioration.py` reads these and does the arithmetic; no other module is
allowed to invent a constant of its own.
"""

from __future__ import annotations

# --------------------------------------------------------------- base windows

# Base windows in days, straight from the severity word. The lower number is
# "it could need attention this soon", the higher one "it should not be left
# longer than this".
BASE_WINDOWS_DAYS: dict[str, tuple[int, int]] = {
    "minor":     (270, 365),   # 9 to 12 months
    "medium":    (120, 180),   # 4 to 6 months
    "severe":    (30, 90),     # 1 to 3 months
    "dangerous": (3, 14),      # under 2 weeks
}

# Per-asset multiplier on the base window. Below 1 = this asset fails sooner.
ASSET_WINDOW_FACTOR: dict[str, float] = {
    "road": 1.0,      # the worked example; a road is the reference case
    "bridge": 0.8,    # safety-critical, so inspect sooner than the raw window
    "wall": 1.2,      # a cracked wall usually has longer before it matters
    "pipe": 0.7,      # a leak gets worse quickly once water is moving
    "pole": 1.1,      # a leaning pole is slow to worsen, but it is a hazard
    "building": 1.0,  # treated like a road until we have better evidence
    "other": 1.0,     # unknown asset: no opinion, use the raw window
}

# --------------------------------------------------- how much each stress hurts

# 0..1 per asset type: how much heavy traffic matters to this thing.
# 1.0 = the full heavy-load penalty applies, 0.0 = lorries make no difference.
ASSET_HEAVY_LOAD_SENSITIVITY: dict[str, float] = {
    "road": 1.0,      # wheel loads are exactly what breaks a road surface
    "bridge": 1.0,    # a bridge carries the same lorries, with less margin
    "pipe": 0.8,      # buried under the road, so it feels most of the pounding
    "pole": 0.3,      # only vibration and the odd clip reach a pole
    "wall": 0.3,      # a wall beside the traffic, not under it
    "building": 0.3,  # vibration only
    "other": 0.5,     # unknown: assume it matters a bit
}

# 0..1 per asset type: how much water (standing water, or recent rain) matters.
ASSET_WATER_SENSITIVITY: dict[str, float] = {
    "road": 1.0,      # water in a crack freezes, washes out the base, done
    "pipe": 1.0,      # a wet pipe defect is a leak that scours its own hole
    "wall": 0.8,      # water tracking through a wall loosens the mortar
    "bridge": 0.7,    # drainage is usually designed for, but not perfect
    "building": 0.6,  # damp spreads, but slowly
    "pole": 0.3,      # rain barely changes a pole
    "other": 0.5,     # unknown: assume it matters a bit
}

# ------------------------------------------------------- shortening factors

# The multiplier chosen by the share of recent frames that had heavy vehicles.
# Read as "share >= 0.50 -> 0.60". The last row is "any heavy vehicle at all".
# Written as rows (not a dict) so the bands are read in order, top down.
HEAVY_LOAD_FACTORS: tuple[tuple[float, float], ...] = (
    (0.50, 0.60),   # half the frames or more: constant pounding, cut the window by 40%
    (0.20, 0.75),   # one frame in five: a busy route, cut it by a quarter
    (0.00, 0.90),   # seen at least once: cut it by a tenth
)

WATER_FACTOR = 0.75       # standing water on the damage: a quarter off the window
RAIN_FACTOR = 0.85        # rain in the last few days: 15% off
SPREADING_FACTOR = 0.60   # it is visibly growing: the strongest single signal
BIG_SIZE_FACTOR = 0.80    # already large, so less material left to lose

BIG_WIDTH_MM = 25.0       # a crack this wide is past sealing; it needs rebuilding
BIG_LENGTH_CM = 300.0     # three metres: it crosses a whole lane or bay

HAIRLINE_WIDTH_MM = 3.0   # at or under this, a non-spreading crack is logged, not alerted

GROWTH_RATIO = 1.15       # 15% bigger than an earlier photo counts as visible growth

MIN_WINDOW_DAYS = 1       # we never say "fix it in zero days"; one day is the floor
DANGEROUS_MAX_DAYS = 14   # a dangerous defect is never stretched past two weeks,
                          # whatever the per-asset factor says

# ------------------------------------------------------------ reminder timing

REMINDER_FRACTIONS = (0.50, 0.85)   # nudge the official halfway through the window, then near the end
OVERDUE_REPEAT_FRACTION = 0.25      # after the deadline, chase again every quarter-window
OVERDUE_MAX_REPEATS = 3             # three chases, then stop nagging and leave it escalated

# ------------------------------------------- how often we look at the camera

# REAL seconds (contract section 6): a phone camera cannot be sped up, so these
# are never on the simulated clock. Worse damage is looked at more often.
CHECK_INTERVALS_REAL_SECONDS: dict[str, int] = {
    "dangerous": 3600,        # hourly
    "severe": 4 * 3600,       # four times a day
    "medium": 12 * 3600,      # twice a day
    "minor": 86400,           # daily
}

# The same ladder squeezed for the classroom demo, so a lesson shows movement.
CHECK_INTERVALS_DEMO_SECONDS: dict[str, int] = {
    "dangerous": 900,         # every 15 minutes
    "severe": 1800,
    "medium": 3600,
    "minor": 7200,
}

DEFAULT_INTERVAL_SECONDS = 86400   # a monitor with no damage found yet: look once a day

# ----------------------------------------------------------------- confidence

CONFIDENCE_NO_SIZE_REFERENCE = 0.80   # no kerb/coin/hand in frame, so the sizes are a guess
CONFIDENCE_SINGLE_OBSERVATION = 0.85  # one photo is one opinion; trust it less
CONFIDENCE_AGREEMENT_BONUS = 1.10     # earlier photos said the same thing: trust it more
CONFIDENCE_MIN = 0.10                 # never claim we know nothing at all
CONFIDENCE_MAX = 0.95                 # never claim certainty; this is an estimate
