#!/usr/bin/env python3
"""Manufacture training data: many writings of many words, from the writer's own strokes.

The model needs thousands of (text, pen path) pairs; the writer produced a few
hundred. This composes new ones out of their own letter trajectories -- placed by
the same optical spacing the page composer uses, joined with the same connecting
strokes, and distorted a little differently every time -- so the model sees the
whole vocabulary in their hand instead of the hundred words they happened to write.

    python3 make_synth.py --n 40000            # -> synth_strokes.npz

What this can and cannot do: it can teach the shapes, the spacing and the rhythm,
and it can put them behind words nobody has written. It cannot invent a letterform
the writer never wrote -- the real samples remain the ceiling on style, which is
why they are mixed in and oversampled at training time.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
STROKES = os.path.join(ROOT, "strokes_own.npz")

# Words worth being able to write: what homework is made of, then ordinary English.
HOMEWORK = """answer result value total error method reason therefore hence because
since thus finally velocity distance time speed mass force energy equation formula
function graph curve slope line derivative integral limit domain range tangent normal
uncertainty significant figures round estimate calculate substitute simplify solve
differentiate constant variable gradient maximum minimum measure reading average
sample repeated experiment assume given required shown below above where when which
first second third final initial change increase decrease positive negative zero
point units metres seconds kilograms newtons joules watts volts amperes ohms
therefore note that this gives and the for with from have been were both each other
same such only also then than there their these those into over under between"""


def load_bank(path: str = STROKES) -> Tuple[Dict[str, List[List[np.ndarray]]], dict]:
    z = np.load(path)
    pts, s_n = z["points"], z["stroke_pt_n"]
    start = np.concatenate([[0], np.cumsum(s_n)[:-1]])
    bank: Dict[str, List[List[np.ndarray]]] = defaultdict(list)
    for lab, g0, gn in zip(z["labels"], z["glyph_stroke_start"], z["glyph_stroke_n"]):
        bank[str(lab)].append([pts[start[i]:start[i] + s_n[i]].astype(np.float64)
                               for i in range(g0, g0 + gn)])
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return bank, meta


# ------------------------------------------------------------------- shaping --
def vary(strokes: List[np.ndarray], rng: random.Random, strength: float = 1.0
         ) -> List[np.ndarray]:
    """One writing of a glyph: never twice the same size, lean or waver."""
    sx, sy = 1 + rng.gauss(0, 0.05 * strength), 1 + rng.gauss(0, 0.05 * strength)
    shear = rng.gauss(0, 0.05 * strength)
    th = math.radians(rng.gauss(0, 1.8 * strength))
    amp = abs(rng.gauss(0, 0.012 * strength))
    fx, fy = rng.uniform(0.6, 1.8), rng.uniform(0.6, 1.8)
    px, py = rng.uniform(0, math.tau), rng.uniform(0, math.tau)
    out = []
    for s in strokes:
        x, y = s[:, 0] * sx, s[:, 1] * sy
        x = x - y * shear
        xr = x * math.cos(th) - y * math.sin(th)
        yr = x * math.sin(th) + y * math.cos(th)
        xr = xr + amp * np.sin(px + fx * math.tau * y)
        yr = yr + amp * np.sin(py + fy * math.tau * x)
        out.append(np.stack([xr, yr], 1))
    x0 = min(float(s[:, 0].min()) for s in out)
    return [s - np.array([x0, 0.0]) for s in out]


def profile(strokes: Sequence[np.ndarray], bands: int = 14):
    a = np.concatenate(strokes)
    top, bot = float(a[:, 1].min()), float(a[:, 1].max())
    h = max(bot - top, 1e-6) / bands
    idx = np.clip(((a[:, 1] - top) / h).astype(int), 0, bands - 1)
    left = np.full(bands, np.inf)
    right = np.full(bands, -np.inf)
    np.minimum.at(left, idx, a[:, 0])
    np.maximum.at(right, idx, a[:, 0])
    return top, h, left, right


def advance(prev: Sequence[np.ndarray], cur: Sequence[np.ndarray], gap: float) -> float:
    """Where the next glyph starts: ink to ink, not box to box."""
    ta, ha, _, ra = profile(prev)
    tb, hb, lb, _ = profile(cur)
    width = float(np.concatenate(prev)[:, 0].max())
    need = -np.inf
    for i, r in enumerate(ra):
        if not np.isfinite(r):
            continue
        y0, y1 = ta + i * ha, ta + (i + 1) * ha
        for j in range(max(int((y0 - tb) / hb), 0), min(int((y1 - tb) / hb) + 1, len(lb))):
            if np.isfinite(lb[j]):
                need = max(need, r + gap - lb[j])
    if not np.isfinite(need):
        return width + gap
    return float(max(min(need, width + gap), 0.5 * width))


def join(prev: Sequence[np.ndarray], px: float, cur: Sequence[np.ndarray], cx: float,
         rng: random.Random) -> Optional[np.ndarray]:
    """The connecting stroke, when the pen would not have been lifted."""
    a = np.concatenate(prev)
    b = np.concatenate(cur)
    la = a[(a[:, 1] > -0.24) & (a[:, 1] < 0.10)]
    lb = b[(b[:, 1] > -0.24) & (b[:, 1] < 0.10)]
    if len(la) < 2 or len(lb) < 2:
        return None
    p0 = la[np.argmax(la[:, 0])] + np.array([px, 0.0])
    p1 = lb[np.argmin(lb[:, 0])] + np.array([cx, 0.0])
    gap = p1[0] - p0[0]
    if not (0.01 < gap < 0.5) or abs(p1[1] - p0[1]) > 0.4:
        return None
    sag = min(0.02 + 0.03 * gap, 0.06) + abs(rng.gauss(0, 0.01))
    mid = (p0 + p1) / 2 + np.array([0.0, sag])
    t = np.linspace(0, 1, max(3, int(gap / 0.09)))[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1


NOJOIN_AFTER = set("bcovwBCOVW")


def compose(text: str, bank: Dict[str, List[List[np.ndarray]]], rng: random.Random
            ) -> Optional[List[np.ndarray]]:
    """Write `text` from the bank: whole word if it is there, else letter by letter."""
    whole = bank.get(text)
    if whole and rng.random() < 0.75:
        return vary(rng.choice(whole), rng)
    out: List[np.ndarray] = []
    x, prev, prev_x = 0.0, None, 0.0
    drift = 0.0
    for ch in text:
        if ch == " ":
            x += 1.15 + rng.gauss(0, 0.12)
            prev = None
            continue
        samples = bank.get(ch)
        if not samples:
            return None
        g = vary(rng.choice(samples), rng)
        drift = 0.75 * drift + rng.gauss(0, 0.02)
        if prev is None:
            place = x
        else:
            gap = 0.08 + abs(rng.gauss(0, 0.03))
            place = prev_x + advance(prev, g, gap)
            if prev_ch not in NOJOIN_AFTER and ch.isalpha() and prev_ch.isalpha() \
                    and ch.islower() and prev_ch.islower():
                j = join(prev, prev_x, g, place, rng)
                if j is not None:
                    out.append(j + np.array([0.0, drift]))
        out += [s + np.array([place, drift]) for s in g]
        prev, prev_x, prev_ch = g, place, ch
        x = place + float(np.concatenate(g)[:, 0].max())
    if not out:
        return None
    a = np.concatenate(out)
    return [s - np.array([float(a[:, 0].min()), 0.0]) for s in out]


# --------------------------------------------------------------------- corpus --
def vocabulary(bank, extra_words: int = 4000) -> List[str]:
    """What to write: the writer's own words, homework vocabulary, ordinary English,
    and the numbers and short formulas that fill a maths page."""
    have = set("".join(ch for ch in bank if len(ch) == 1))
    words = [w for w in bank if len(w) > 1]
    words += HOMEWORK.split()
    sysdict = "/usr/share/dict/words"
    if os.path.exists(sysdict):
        pool = [w.strip().lower() for w in open(sysdict, encoding="utf-8", errors="ignore")]
        pool = [w for w in pool if 2 <= len(w) <= 12 and w.isalpha()]
        random.Random(11).shuffle(pool)
        words += pool[:extra_words]
    words = [w for w in words if all(c in have for c in w)]
    nums = [f"{random.Random(i).randint(0, 999) / (10 ** random.Random(i).randint(0, 2)):g}"
            for i in range(400)]
    words += [n for n in nums if all(c in have for c in n)]
    words += [w for w in bank if len(w) > 1] * 6          # his own, oversampled
    return words


def build(n: int, out_path: str, seed: int = 0) -> dict:
    bank, meta = load_bank()
    words = vocabulary(bank)
    rng = random.Random(seed)
    labels, g_start, g_n, p_n, pts = [], [], [], [], []
    made = tried = 0
    while made < n and tried < n * 4:
        tried += 1
        text = rng.choice(words)
        if rng.random() < 0.12:                            # the odd two-word phrase
            text = text + " " + rng.choice(words)
        strokes = compose(text, bank, rng)
        if not strokes or sum(len(s) for s in strokes) > 300:
            continue
        labels.append(text)
        g_start.append(len(p_n)); g_n.append(len(strokes))
        for s in strokes:
            p_n.append(len(s)); pts.append(s.astype(np.float32))
        made += 1
    meta = {**meta, "source": "synthesised from the writer's own letter strokes",
            "kind": "trajectory"}
    np.savez_compressed(out_path, labels=np.array(labels),
                        glyph_stroke_start=np.array(g_start, np.int32),
                        glyph_stroke_n=np.array(g_n, np.int32),
                        stroke_pt_n=np.array(p_n, np.int32),
                        points=np.concatenate(pts), meta=np.array(json.dumps(meta)))
    return {"file": out_path, "samples": made, "distinct_texts": len(set(labels)),
            "points": int(sum(p_n)), "vocabulary": len(set(words))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--out", default=os.path.join(ROOT, "synth_strokes.npz"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(build(a.n, a.out, a.seed), indent=1))


if __name__ == "__main__":
    main()
