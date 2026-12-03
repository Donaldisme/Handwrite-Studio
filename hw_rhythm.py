"""Deterministic, context-aware rhythm for blocks of handwritten lines.

This module plans line geometry; it does not alter individual glyphs, read a
sample bank, or consume the composer's RNG. A plan is a pure function of the
profile, seed, block key, row index and text. Callers can therefore preflight
layout as often as needed without changing the final writing.

The personal defaults are conservative *design* choices informed by the
2026-10-27 source audit, not fitted population parameters. In particular, the
large observed left-start spread includes intentional indentation and must
not be reproduced as independent random displacement. The small observed
between-line pen-width variation argues for a mostly shared pressure state.

Units: cap/dx/gap are points, slope is dy/dx in y-down coordinates, bow_em is
the mid-line bow in cap-height units. A useful warp is
``slope*(x-centre_x) + bow_em*cap*4*u*(1-u)`` for normalized x coordinate u.
The caller must measure transformed ink and enforce its actual page/slot
bounds; this module cannot infer line width from text.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, Optional, Tuple


_DECIMAL = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?(?![A-Za-z0-9])")
_DIFFERENTIAL = re.compile(r"(?<![A-Za-z])d(?:\\theta|[xtuvVsrh])(?![A-Za-z])")
_PLAIN_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\Z")


def classify(text: str) -> str:
    """Return a semantic row role without interpreting or changing its maths."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    value = text.strip()
    if not value:
        return "blank"
    if value.startswith(("=", r"\approx", r"\simeq")):
        return "continuation"
    lowered = value.lower()
    if any(word in lowered for word in ("therefore", "hence", "answer", "absolute max", "absolute min",
                                        "local max", "local min", "critical point", "increasing at",
                                        "decreasing at", "conclusion")):
        return "result"
    if _PLAIN_NUMBER.fullmatch(value):
        return "numeric"
    if lowered.startswith((r"\text{let ", "let ")):
        return "definition"
    if _DIFFERENTIAL.search(value):
        return "differential"
    if re.match(r"^[A-Za-z](?:\([^)]*\))?\s*=", value):
        return "definition"
    if value.startswith(r"\text{"):
        return "prose"
    return "math"


def _finite(value: Any, name: str, lower: Optional[float] = None,
            upper: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + " must be finite")
    result = float(value)
    if lower is not None and result < lower or upper is not None and result > upper:
        raise ValueError(name + " is outside its permitted range")
    return result


def _bound(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _canonical(key: Any) -> str:
    try:
        return json.dumps(key, sort_keys=True, ensure_ascii=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("block key must be finite JSON-compatible data") from exc


@dataclass(frozen=True)
class LinePlan:
    dx_pt: float
    slope: float
    bow_em: float
    size_scale: float
    clear_gap_pt: float
    pressure_scale: float
    context: str
    calibration: str
    protected_chunks: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        """JSON-ready fields for layout/provenance reports."""
        return asdict(self)


class Rhythm:
    """Session-level owner of independent, reproducible block writers.

    Config keys accept measured values, but ``calibrated=True`` must only be
    set when those values were actually fitted. ``profile`` can be supplied to
    guard against applying a personal calibration to a generated profile.
    Unknown keys are retained for provenance and otherwise ignored.
    """

    def __init__(self, seed: int, variation: float, profile_name: str,
                 config: Optional[dict] = None):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.seed = seed
        self.variation = _finite(variation, "variation", 0., 1.6)
        if profile_name not in ("personal", "generated"):
            raise ValueError("profile_name must be personal or generated")
        self.profile_name = profile_name
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be a dictionary")
        supplied = dict(config or {})
        if supplied.get("profile", profile_name) != profile_name:
            raise ValueError("rhythm calibration belongs to another profile")
        # Personal slope is deliberately damped from the observed bottom-edge
        # proxy (median -2.455 degrees, n=11), which is not a true pen baseline.
        # Generated writing uses separate generic defaults with no personal
        # slope/spacing calibration implicitly copied into it.
        personal = profile_name == "personal"
        defaults = dict(profile=profile_name, calibrated=False,
                        source="design_defaults_informed_by_2026-10-27_audit" if personal else "generic_generated_design_defaults",
                        line_correlation=.72, left_offset_sd_em=.17 if personal else .10,
                        row_gap_cv=.21 if personal else .14,
                        mean_slope_deg=-.8 if personal else 0.,
                        slope_sd_deg=.45 if personal else .20,
                        min_slope_deg=-1.8 if personal else -.65,
                        max_slope_deg=.5 if personal else .65,
                        bow_sd_em=.012, max_bow_em=.03,
                        size_cv=.018, max_size_change=.045,
                        pressure_cv=.015, max_pressure_change=.04,
                        max_dx_em=.4, max_gap_change_cv=.32,
                        min_clear_gap_pt=2.4)
        defaults.update(supplied)
        for name, lo, hi in (
                ("line_correlation", 0., .98), ("left_offset_sd_em", 0., .5),
                ("row_gap_cv", 0., .6), ("mean_slope_deg", -4., 4.),
                ("slope_sd_deg", 0., 2.), ("min_slope_deg", -4., 4.),
                ("max_slope_deg", -4., 4.), ("bow_sd_em", 0., .1),
                ("max_bow_em", 0., .1), ("size_cv", 0., .1),
                ("max_size_change", 0., .15), ("pressure_cv", 0., .08),
                ("max_pressure_change", 0., .15), ("max_dx_em", 0., .75),
                ("max_gap_change_cv", 0., .6), ("min_clear_gap_pt", 0., 20.)):
            defaults[name] = _finite(defaults[name], name, lo, hi)
        if defaults["min_slope_deg"] > defaults["max_slope_deg"]:
            raise ValueError("min_slope_deg must not exceed max_slope_deg")
        if "left_offset_sd_pt" in defaults:
            defaults["left_offset_sd_pt"] = _finite(defaults["left_offset_sd_pt"], "left_offset_sd_pt", 0., 20.)
        if not isinstance(defaults["calibrated"], bool):
            raise ValueError("calibrated must be boolean")
        self.config = defaults
        self.calibration = "measured" if defaults["calibrated"] else "design_defaults_uncalibrated"

    def block(self, key: Any, ruled: bool = False) -> "Block":
        if not isinstance(ruled, bool):
            raise ValueError("ruled must be boolean")
        return Block(self, _canonical(key), ruled)


class Block:
    """Pure keyed planner. Repeated or reordered calls never advance state.

    ``dx_pt`` is a residual around the caller's chosen semantic margin/anchor;
    it is not a full continuation indent. ``available_slack_x`` caps its absolute
    magnitude. ``available_slack_y`` caps only *additional* clear gap above the
    nominal gap. Neither argument replaces actual transformed-ink fit checks.
    """

    def __init__(self, owner: Rhythm, key: str, ruled: bool):
        self.seed = owner.seed
        self.variation = owner.variation
        self.profile_name = owner.profile_name
        self.config = dict(owner.config)
        self.calibration = owner.calibration
        self.key, self.ruled = key, ruled

    def _noise(self, feature: str, row: Any) -> float:
        payload = _canonical(["handwrite-rhythm-v1", self.seed, self.profile_name,
                              self.key, feature, row])
        seed = int.from_bytes(hashlib.blake2b(payload.encode(), digest_size=16).digest(), "big")
        return _bound(random.Random(seed).gauss(0., 1.), -2.25, 2.25)

    def _line(self, feature: str, row: int, text: str) -> float:
        rho = self.config["line_correlation"]
        # Finite causal history gives correlations without mutable RNG state.
        # Use negative keyed indices for stationary-like starts, rather than
        # making the first row unnaturally quiet.
        count = 32
        scale = math.sqrt((1-rho*rho) / (1-rho**(2*count)))
        shared = scale * sum(rho**j * self._noise(feature, row-j) for j in range(count))
        local = self._noise(feature + ":text", [row, text])
        return _bound(.97 * shared + .12 * local, -2.25, 2.25)

    def plan(self, text: str, cap: float, row_index: int, natural_gap_pt: float,
             available_slack_x: Optional[float] = None,
             available_slack_y: Optional[float] = None) -> LinePlan:
        context = classify(text)
        cap = _finite(cap, "cap", .01, 1000.)
        gap = _finite(natural_gap_pt, "natural_gap_pt", 0., 1000.)
        if isinstance(row_index, bool) or not isinstance(row_index, int) or row_index < 0:
            raise ValueError("row_index must be a nonnegative integer")
        sx = None if available_slack_x is None else _finite(available_slack_x, "available_slack_x", 0.)
        sy = None if available_slack_y is None else _finite(available_slack_y, "available_slack_y", 0.)
        chunks = tuple(match.group(0) for expression in (_DECIMAL, _DIFFERENTIAL)
                       for match in expression.finditer(text))
        if self.variation == 0:
            return LinePlan(0., 0., 0., 1., gap, 1., context, self.calibration, chunks)
        c, v = self.config, self.variation
        line = lambda name: self._line(name, row_index, text)
        block = lambda name: self._noise("block:" + name, 0)

        left_sd = c.get("left_offset_sd_pt", c["left_offset_sd_em"] * cap)
        # Continuation rows use the same weak anchor within a block. Their
        # tiny residual is smaller than prose's; the caller owns the anchor.
        margin = .58 * block("margin") + .75 * line("margin")
        if context == "continuation":
            margin = .72 * block("continuation") + .32 * line("margin")
        elif context in ("result", "definition"):
            margin = .72 * block("margin") + .42 * line("margin")
        dx_limit = c["max_dx_em"] * cap
        if sx is not None:
            dx_limit = min(dx_limit, sx)
        dx = _bound(v * left_sd * margin, -dx_limit, dx_limit)

        slope_deg = v * (c["mean_slope_deg"] + c["slope_sd_deg"] *
                         (.62 * block("slope") + .62 * line("slope")))
        slope_deg = _bound(slope_deg, c["min_slope_deg"], c["max_slope_deg"])
        if self.ruled:
            slope_deg = _bound(slope_deg * .20, -.25, .25)
        bow = _bound(v * c["bow_sd_em"] * (.55 * block("bow") + .65 * line("bow")),
                     -c["max_bow_em"], c["max_bow_em"])
        if self.ruled:
            bow *= .45
        size_value = .72 * block("size") + .40 * line("size")
        if context == "numeric" or chunks:
            # Complete numeric/differential chunks inherit one pose and cap;
            # there is deliberately no per-digit displacement in this module.
            size_value = .86 * block("size") + .18 * line("size")
            bow *= .65
        size = 1. + _bound(v * c["size_cv"] * size_value,
                           -c["max_size_change"], c["max_size_change"])
        pressure = 1. + _bound(v * c["pressure_cv"] *
                               (.84 * block("pressure") + .28 * line("pressure")),
                               -c["max_pressure_change"], c["max_pressure_change"])

        gap_residual = c["row_gap_cv"] * (.30 * block("gap") + .88 * line("gap"))
        if context == "continuation":
            gap_residual -= .035
        elif context == "result":
            gap_residual += .035
        fraction = _bound(v * gap_residual, -c["max_gap_change_cv"], c["max_gap_change_cv"])
        clear_gap = max(min(c["min_clear_gap_pt"], gap), gap * (1+fraction))
        if sy is not None:
            clear_gap = min(clear_gap, gap + sy)
        return LinePlan(float(dx), math.tan(math.radians(slope_deg)), float(bow),
                        float(size), float(clear_gap), float(pressure), context,
                        self.calibration, chunks)
