#!/usr/bin/env python3
"""Make new, bounded variations of the writer's actual ink, without training.

The recovered pen paths change their bow, reach, entry/exit and loop shape.
Moving local frames then carry the original outline along those paths. Unlike a
global image wobble, this changes individual strokes; unlike redrawing the
skeleton with a round brush, it keeps the writer's pressure and pen edges.

Preparation (skeletons and local frames) is cached. All variation uses the
caller's ``random.Random`` so a saved seed reproduces the same writing.
Active variations also remove very short contour ripples left by bitmap
tracing. This is a bounded edge correction, not a new pen or glyph bank.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import os
import random
import sys
from typing import Hashable, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

Polys = List[np.ndarray]


def pen_path(polys: Polys) -> List[np.ndarray]:
    """The strokes inside the ink, including short stems and dots."""
    import hw_paths
    return [s for s in hw_paths.to_strokes(polys) if len(s) >= 2]


def resample(stroke: np.ndarray, n: int) -> np.ndarray:
    """Sample a path at equal arc-length intervals, keeping both endpoints."""
    p = np.asarray(stroke, dtype=float)
    if not len(p):
        return np.empty((0, 2), dtype=float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, p[:, i]) for i in range(2)])


def _bounded(rng: random.Random, sd: float, bound: float = 2.2) -> float:
    """Gaussian-looking variation without rare, unreadable outliers."""
    return max(-bound, min(bound, rng.gauss(0.0, 1.0))) * sd


def perturb(stroke: np.ndarray, rng: random.Random, strength: float = 1.0,
            local_size: Optional[float] = None) -> np.ndarray:
    """Redraw one path with bounded, smooth changes in its construction.

    Closed paths use a periodic field, preserving their closure while changing
    their roundness. Open paths vary both entry and exit, as well as their bow.
    Scale is limited to a *letter height*, even for a connected whole-word path.
    Curvature is never divided by a near-zero median (which used to spike at
    straight/corner transitions).
    """
    p = np.asarray(stroke, dtype=float)
    if len(p) < 2 or strength <= 0:
        return p.copy()
    st = min(float(strength), 2.0)
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = float(lengths.sum())
    extent = float(np.ptp(p, axis=0).max())
    if length < 1e-9 or extent < 1e-9:
        return p.copy()
    size = min(extent, local_size) if local_size is not None else extent
    size = max(size, 1e-6)
    t = np.r_[0.0, np.cumsum(lengths)] / length
    chord = p[-1] - p[0]
    closed = np.linalg.norm(chord) < 0.12 * extent and length > 2.2 * extent

    if closed:
        centre = (p.min(0) + p.max(0)) * 0.5
        radial = p - centre
        # A local ellipse change plus a two-lobed opening/tightening. The same
        # displacement at t=0 and t=1 keeps the original closure intact.
        ax = _bounded(rng, 0.055 * st)
        ay = _bounded(rng, 0.045 * st)
        phase = rng.uniform(0.0, math.tau)
        squeeze = _bounded(rng, 0.035 * st)
        wave = squeeze * np.sin(math.tau * 2 * t + phase)
        move = radial * (np.array([ax, ay]) + wave[:, None])
        sway = _bounded(rng, 0.024 * st) * size
        move[:, 0] += sway * np.sin(math.tau * t)
        # Recovered rings can have a small raster gap. Match their endpoint
        # displacement exactly, rather than widening that gap by deformation.
        move -= (move[-1] - move[0]) * t[:, None]
    else:
        if np.linalg.norm(chord) < 1e-6:
            chord = p[int(np.argmax(np.linalg.norm(p - p[0], axis=1)))] - p[0]
        u = chord / max(float(np.linalg.norm(chord)), 1e-9)
        normal = np.array([-u[1], u[0]])
        bow = _bounded(rng, 0.065 * st) * size
        entry = _bounded(rng, 0.034 * st) * size
        exit_ = _bounded(rng, 0.046 * st) * size
        reach = _bounded(rng, 0.055 * st) * size
        move = normal * (bow * np.sin(np.pi * t) +
                         entry * (1 - t) ** 2 + exit_ * t ** 2)[:, None]
        move += u * (reach * (t - 0.28))[:, None]
        # Connected strokes need variation at letter-scale intervals. One sine
        # across the full word merely bends the whole word into an arc.
        cycles = max(1.0, min(length / max(1.25 * size, 1e-6), 8.0))
        phase = rng.uniform(0.0, math.tau)
        detail = _bounded(rng, 0.014 * st) * size
        move += normal * (detail * np.sin(math.tau * cycles * t + phase) *
                          np.sin(np.pi * t))[:, None]

    # A rare RNG draw or a long connected path must never erase the original
    # letter. Clamp smoothly by scaling the *whole* displacement, not vertices.
    largest = float(np.linalg.norm(move, axis=1).max())
    limit = 0.13 * size * st
    if largest > limit:
        move *= limit / largest
    return p + move


@dataclass
class _Frames:
    """Cached local moving-least-squares frames for all outline vertices."""
    points: np.ndarray
    counts: List[int]
    weights: np.ndarray
    centres: np.ndarray
    cross_x: np.ndarray
    cross_y: np.ndarray


def _frames(polys: Polys, src: np.ndarray, sigma: float) -> _Frames:
    q = np.concatenate(polys).astype(float)
    sigma = max(float(sigma), 1e-6)
    d2 = ((q[:, None, :] - src[None, :, :]) ** 2).sum(2)
    # Subtract the row minimum before exponentiation. Even points far from the
    # skeleton (a tiny dot, an outline cap) retain a meaningful nearest frame.
    d2 -= d2.min(1, keepdims=True)
    w = np.exp(-np.minimum(d2 / (2.0 * sigma ** 2), 60.0))
    w /= w.sum(1, keepdims=True)
    centres = np.einsum("ij,jk->ik", w, src)
    # Weighted centred source coordinates: used to find the best local rotation
    # from source to destination. Cache these; only destinations change per use.
    cx = w * (src[None, :, 0] - centres[:, None, 0])
    cy = w * (src[None, :, 1] - centres[:, None, 1])
    return _Frames(q, [len(p) for p in polys], w, centres, cx, cy)


def _transport(frame: _Frames, src: np.ndarray, dst: np.ndarray) -> Polys:
    """Carry each outline point in a translating/rotating local pen frame.

    The transform deliberately has no local scaling term. Opposite sides of a
    stroke therefore keep their distance much better than with displacement-only
    warping; the original thick and thin parts of the writer's ink survive.
    """
    centre = np.einsum("ij,jk->ik", frame.weights, dst)
    dot = (np.einsum("ij,j->i", frame.cross_x, dst[:, 0]) +
           np.einsum("ij,j->i", frame.cross_y, dst[:, 1]))
    cross = (np.einsum("ij,j->i", frame.cross_x, dst[:, 1]) -
             np.einsum("ij,j->i", frame.cross_y, dst[:, 0]))
    theta = np.arctan2(cross, dot)
    # With only a dot/tiny skeleton component the fit is ill-conditioned. There
    # is no reliable direction to rotate, so let it follow the displacement.
    theta[np.hypot(dot, cross) < 1e-12] = 0.0
    delta = frame.points - frame.centres
    c, s = np.cos(theta), np.sin(theta)
    q = centre + np.column_stack([c * delta[:, 0] - s * delta[:, 1],
                                  s * delta[:, 0] + c * delta[:, 1]])
    return [p.astype(np.float32) for p in np.split(q, np.cumsum(frame.counts)[:-1])]


def warp(polys: Polys, src: np.ndarray, dst: np.ndarray, sigma: float) -> Polys:
    """Move the original outlines in the local frames of the changed pen path."""
    if not polys or len(src) == 0:
        return [np.array(p, copy=True) for p in polys]
    return _transport(_frames(polys, np.asarray(src), sigma), src, np.asarray(dst))


def _smooth_edges(polys: Polys, size: float) -> Polys:
    """Suppress sub-pen-width tracing ripples without thinning the letters.

    Contour vertices are unevenly spaced, so smoothing by vertex index would
    over-round dense sections and leave sparse sections angular. Interpolate a
    small periodic Gaussian in *arc length* instead. Keep vertex counts and
    winding; cap movement to 0.008 cap heights (about 0.024 mm at the production
    size), and to less for tiny counters. A per-contour area guard protects the
    original ink weight and hole size. The zero-variation path never calls this.
    """
    sigma = 0.020 * size
    offsets = np.linspace(-3 * sigma, 3 * sigma, 19)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    out = []
    for original in polys:
        p = np.asarray(original, dtype=float)
        if len(p) < 12:
            out.append(p.copy())
            continue
        edges = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        d = np.r_[0.0, np.cumsum(edges)]
        area = lambda q: 0.5 * float(np.sum(
            q[:, 0] * np.roll(q[:, 1], -1) -
            q[:, 1] * np.roll(q[:, 0], -1)))
        old_area = area(p)
        if d[-1] < 8 * sigma or abs(old_area) < 1e-9:
            out.append(p.copy())
            continue
        t = (d[:-1, None] + offsets) % d[-1]
        closed = np.vstack([p, p[:1]])
        q = np.column_stack([
            np.sum(np.interp(t.ravel(), d, closed[:, i]).reshape(len(p), -1)
                   * weights, axis=1)
            for i in range(2)])
        delta = q - p
        limit = min(0.008 * size, 0.018 * math.sqrt(abs(old_area)))
        move = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1.0, limit / np.maximum(move, 1e-12))[:, None]
        # Reducing the whole correction preserves its smooth field; clipping
        # individual normal coordinates here would introduce new edge kinks.
        for _ in range(8):
            new_area = area(p + delta)
            if old_area * new_area > 0 and abs(new_area / old_area - 1) <= 0.015:
                break
            delta *= 0.5
        else:
            delta[:] = 0
        out.append((p + delta).astype(np.float32))
    # Close-looking strokes can have a real narrow paper gap. Area alone cannot
    # detect a new loop formed across that gap, so reject the cleanup whenever
    # its nonzero-fill topology changes at the production contour scale.
    if _ink_topology(polys, size) != _ink_topology(out, size):
        return [np.array(p, copy=True) for p in polys]
    return out


def _ink_topology(polys: Polys, size: float) -> tuple:
    """Count visible components/counters with the production nonzero fill rule.

    OpenCV's multi-contour fill is even-odd: overlapping pen strokes can appear
    to cut fake holes out of each other. Scan-line winding handles those joins
    correctly, including self-crossing outlines, without a PDF dependency.
    """
    import cv2
    points = np.concatenate(polys)
    low, high = points.min(0), points.max(0)
    scale = min(320.0 / size, 2040.0 / max(float((high - low).max()), 1e-6))
    low -= 3.0 / scale
    width, height = np.ceil((high - low) * scale + 3).astype(int)
    winding = np.zeros((height, width + 1), np.int16)
    y = low[1] + (np.arange(height) + 0.5) / scale
    for p in polys:
        q = np.asarray(p, dtype=float)
        end = np.roll(q, -1, axis=0)
        dy = end[:, 1] - q[:, 1]
        active = ((y[:, None] >= np.minimum(q[:, 1], end[:, 1])) &
                  (y[:, None] < np.maximum(q[:, 1], end[:, 1])))
        rows, edges = np.nonzero(active)
        if not len(rows):
            continue
        x = (q[edges, 0] + (y[rows] - q[edges, 1]) *
             (end[edges, 0] - q[edges, 0]) / dy[edges])
        columns = np.clip(np.ceil((x - low[0]) * scale - 0.5).astype(int), 0, width)
        np.add.at(winding, (rows, columns), np.where(dy[edges] > 0, 1, -1))
    mask = (np.cumsum(winding[:, :-1], axis=1) != 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, 0
    # Ignore sub-pixel pinholes from raster contact; preserve real paper loops
    # and ink components, each at least .002 square cap heights in area.
    visible = max(3.0, 0.002 * size ** 2 * scale ** 2)
    components = counters = 0
    for contour, entry in zip(contours, hierarchy[0]):
        if cv2.contourArea(contour) >= visible:
            if entry[3] < 0:
                components += 1
            else:
                counters += 1
    return components, counters


@dataclass
class _Prepared:
    strokes: List[np.ndarray]
    source: np.ndarray
    frame: Optional[_Frames]
    size: float


class Varier:
    """Bounded, geometry-aware LRU cache of skeletons and pen frames.

    Keys identify source samples, but a geometry digest also participates in the
    cache key. Reusing a label after resizing or replacing its sample can never
    accidentally use the old sample's skeleton.
    """
    def __init__(self, strength: float = 1.0, points_per_stroke: int = 12,
                 max_cache: int = 256):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("variation strength must be a finite non-negative number")
        self.strength = float(strength)
        self.per = max(4, int(points_per_stroke))
        self.max_cache = max(1, int(max_cache))
        self._prepared: OrderedDict = OrderedDict()
        self.stats = {"prepared": 0, "cache_hits": 0, "fallbacks": 0, "variants": 0}

    @staticmethod
    def _fingerprint(polys: Polys) -> bytes:
        h = hashlib.blake2b(digest_size=12)
        for p in polys:
            a = np.asarray(p, dtype=np.float32)
            h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
            h.update(a.tobytes())
        return h.digest()

    def _prepare(self, key: Optional[Hashable], polys: Polys) -> _Prepared:
        cache_key = (key, self._fingerprint(polys))
        if cache_key in self._prepared:
            self.stats["cache_hits"] += 1
            self._prepared.move_to_end(cache_key)
            return self._prepared[cache_key]
        pts = np.concatenate(polys)
        # Width is deliberately absent: a ten-letter word uses the same pen and
        # the same local deformation radius as a single letter.
        height = float(np.ptp(pts, axis=0)[1])
        size = max(0.25, min(height, 1.05))
        try:
            raw = pen_path(polys)
        except (ValueError, RuntimeError, IndexError):
            raw = []
        strokes = []
        for p in raw:
            length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            n = max(self.per, min(160, int(length / (0.085 * size)) + 1))
            strokes.append(resample(p, n))
        source = np.concatenate(strokes) if strokes else np.empty((0, 2))
        # The paths still come from the actual source ink. Only tiny tracing
        # ripples in the carried outline are cleaned, once per cache entry.
        frame = _frames(_smooth_edges(polys, size), source,
                        sigma=0.19 * size) if len(source) else None
        prepared = _Prepared(strokes, source, frame, size)
        self._prepared[cache_key] = prepared
        self.stats["prepared"] += 1
        if len(self._prepared) > self.max_cache:
            self._prepared.popitem(last=False)
        return prepared

    def path_for(self, key: Hashable, polys: Polys) -> List[np.ndarray]:
        """Compatibility helper for inspecting a sample's cached pen paths."""
        return self._prepare(key, polys).strokes

    def variant(self, polys: Polys, rng: random.Random,
                key: Optional[Hashable] = None,
                strength: Optional[float] = None) -> Polys:
        """The same ink, drawn afresh. Zero strength is an exact, cheap copy."""
        st = self.strength if strength is None else float(strength)
        if not math.isfinite(st) or st < 0:
            raise ValueError("variation strength must be a finite non-negative number")
        if not polys or st == 0:
            return [np.array(p, copy=True) for p in polys]
        prepared = self._prepare(key, polys)
        if prepared.frame is None:
            self.stats["fallbacks"] += 1
            return [np.array(p, copy=True) for p in polys]
        dst = np.concatenate([perturb(s, rng, st, prepared.size)
                              for s in prepared.strokes])
        self.stats["variants"] += 1
        return _transport(prepared.frame, prepared.source, dst)
