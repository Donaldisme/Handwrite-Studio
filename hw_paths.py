"""Recover geometric centre lines from filled ink for bounded variation.

These paths are inferred from outline geometry, not a record of original pen
order. This shared module has no model-training or data-export command.
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import cv2
import numpy as np

PX = 220.0                      # pixels per cap height when rasterising a glyph
# Cap heights between points. About 25 points per letter: dense enough to keep
# the shape, short enough that a model has to remember a few hundred steps for
# a word rather than a few thousand, which is the difference between learning
# to write and learning to scribble.
STEP = 0.09


def raster(polys: List[np.ndarray], px: float = PX) -> Tuple[np.ndarray, np.ndarray]:
    """Fill the outlines into a bitmap. Returns (mask, offset in em)."""
    pts = np.concatenate(polys)
    mn = pts.min(0) - 0.08
    mx = pts.max(0) + 0.08
    size = np.maximum(((mx - mn) * px).astype(int) + 1, 3)
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round((p - mn) * px).astype(np.int32) for p in polys], 1)
    return img, mn


def skeleton(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: peel the ink down to a one-pixel centre line.

    Written out rather than taken from cv2.ximgproc, which this OpenCV build does
    not carry. Vectorised, so a glyph thins in milliseconds.
    """
    img = (mask > 0).astype(np.uint8)
    while True:
        before = img.sum()
        for step in (0, 1):
            p = np.pad(img, 1)
            P2, P3 = p[:-2, 1:-1], p[:-2, 2:]
            P4, P5 = p[1:-1, 2:], p[2:, 2:]
            P6, P7 = p[2:, 1:-1], p[2:, :-2]
            P8, P9 = p[1:-1, :-2], p[:-2, :-2]
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            B = sum(seq[:-1])
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c1, c2 = P2 * P4 * P6, P4 * P6 * P8
            else:
                c1, c2 = P2 * P4 * P8, P2 * P6 * P8
            kill = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (c1 == 0) & (c2 == 0)
            img[kill] = 0
        if img.sum() == before:
            return img.astype(bool)


def neighbours(p: Tuple[int, int], sk: np.ndarray) -> List[Tuple[int, int]]:
    y, x = p
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            j, i = y + dy, x + dx
            if 0 <= j < sk.shape[0] and 0 <= i < sk.shape[1] and sk[j, i]:
                out.append((j, i))
    return out


def walk(sk: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Trace the skeleton into strokes, the way a hand would draw them.

    Start at the highest, leftmost loose end; at a junction carry straight on;
    when a stroke runs out, start the next one at whatever loose end is nearest
    to where the pen just stopped -- which is what makes the pen lifts short.
    """
    sk = sk.copy()
    used = np.zeros_like(sk, bool)
    strokes: List[List[Tuple[int, int]]] = []
    at: Optional[Tuple[int, int]] = None

    def ends():
        ys, xs = np.nonzero(sk & ~used)
        pts = list(zip(ys.tolist(), xs.tolist()))
        loose = [p for p in pts if len(free(p)) == 1]
        return pts, loose

    def free(p):
        return [q for q in neighbours(p, sk) if not used[q]]

    while True:
        pts, loose = ends()
        if not pts:
            break
        pool = loose or pts
        if at is None:
            start = min(pool, key=lambda p: (p[0] * 1.5 + p[1]))       # top, then left
        else:
            start = min(pool, key=lambda p: (p[0] - at[0]) ** 2 + (p[1] - at[1]) ** 2)
        stroke = [start]
        used[start] = True
        while True:
            nxt = free(stroke[-1])
            if not nxt:
                break
            if len(stroke) >= 2 and len(nxt) > 1:
                # A junction: keep the direction the pen was already going.
                dy = stroke[-1][0] - stroke[-2][0]
                dx = stroke[-1][1] - stroke[-2][1]
                nxt.sort(key=lambda q: -((q[0] - stroke[-1][0]) * dy + (q[1] - stroke[-1][1]) * dx))
            step = nxt[0]
            used[step] = True
            stroke.append(step)
        if len(stroke) > 2:
            strokes.append(stroke)
            at = stroke[-1]
    return strokes


def resample(stroke: List[Tuple[int, int]], mn: np.ndarray, px: float,
             step: float = STEP) -> np.ndarray:
    """Pixels -> cap-height units, at an even spacing along the stroke."""
    p = np.array([[x, y] for y, x in stroke], float) / px + mn
    if len(p) < 2:
        return p
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if d[-1] < step:
        return p[[0, -1]]
    n = max(2, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], 1)


def to_strokes(polys: List[np.ndarray], px: float = PX) -> List[np.ndarray]:
    mask, mn = raster(polys, px)
    sk = skeleton(mask)
    out = [resample(s, mn, px) for s in walk(sk) if len(s) > 2]
    return stitch(out)


def stitch(strokes: List[np.ndarray], gap: float = 0.07) -> List[np.ndarray]:
    """Join consecutive pieces the pen would not have lifted between.

    The skeleton breaks at every junction, so one drawn stroke comes back as
    several; where one piece ends within a whisker of the next one starting, it
    was one movement."""
    out: List[np.ndarray] = []
    for s in strokes:
        if out and len(out[-1]) and np.hypot(*(s[0] - out[-1][-1])) < gap:
            out[-1] = np.vstack([out[-1], s])
        else:
            out.append(s)
    return out
