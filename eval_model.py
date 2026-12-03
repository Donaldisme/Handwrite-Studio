#!/usr/bin/env python3
"""Put the trained hand next to the real one, and next to the glyph bank.

For each word: what the writer actually wrote (when they wrote it), what the
composer assembles from stored ink, and three fresh samples from the model. The
question the picture answers is the one that matters -- does the model vary the
way a hand varies, and does the variation still look like him.

    python3 eval_model.py                       # -> model_own/compare.png
    python3 eval_model.py --words answer result
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WORDS = ["the", "answer", "result", "velocity", "figures", "small"]


def real_strokes(word: str) -> Optional[List[np.ndarray]]:
    z = np.load(os.path.join(ROOT, "strokes_own.npz"))
    pts, s_n = z["points"], z["stroke_pt_n"]
    start = np.concatenate([[0], np.cumsum(s_n)[:-1]])
    for lab, g0, gn in zip(z["labels"], z["glyph_stroke_start"], z["glyph_stroke_n"]):
        if str(lab) == word:
            return [pts[start[i]:start[i] + s_n[i]] for i in range(g0, g0 + gn)]
    return None


def composed(word: str, seed: int = 3) -> List[np.ndarray]:
    """What the glyph bank produces, as outlines -- drawn filled for comparison."""
    import hw_compose as hc
    bank = hc.GlyphBank.for_homework(seed=seed)
    box = hc.Typesetter(bank, seed=seed).set(r"\text{%s}" % word)
    return [np.asarray(p) for p in (box.fills + box.strokes)]


def draw(panel, strokes, filled: bool, scale: float, origin, colour=(25, 25, 25)):
    if not strokes:
        return
    pts = np.concatenate(strokes)
    off = np.asarray(origin, float) - pts.min(0) * scale
    if filled:
        cv2.fillPoly(panel, [np.round(np.asarray(p) * scale + off).astype(np.int32)
                             for p in strokes if len(p) >= 3], colour)
        return
    for s in strokes:
        q = np.round(np.asarray(s) * scale + off).astype(np.int32)
        for i in range(len(q) - 1):
            cv2.line(panel, tuple(q[i]), tuple(q[i + 1]), colour, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--words", nargs="*", default=DEFAULT_WORDS)
    ap.add_argument("--ckpt", default="model_own")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--out", default=os.path.join(ROOT, "model_own", "compare.png"))
    a = ap.parse_args()

    from hwgen_write import Handwriter
    hw = Handwriter(a.ckpt)
    print(f"checkpoint from epoch {hw.epoch} (validation {hw.valid:.3f})")
    samples = {w: [hw.words([w] * 3, temp=a.temp, seed=100 + i) for i in range(1)][0]
               for i, w in enumerate(a.words)}

    cell_w, cell_h, scale = 330, 150, 105.0
    rows = ["his own", "glyph bank", "model", "model", "model"]
    img = np.full((cell_h * len(rows) + 40, cell_w * len(a.words) + 130, 3), 255, np.uint8)
    for r, name in enumerate(rows):
        cv2.putText(img, name, (10, 40 + r * cell_h + cell_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 40, 40), 1)
    for c, w in enumerate(a.words):
        x = 130 + c * cell_w
        cv2.putText(img, w, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
        real = real_strokes(w)
        draw(img, real or [], False, scale, (x, 40 + 30))
        draw(img, composed(w), True, scale, (x, 40 + cell_h + 30))
        for k in range(3):
            st = samples[w][k] if k < len(samples[w]) else []
            draw(img, st, False, scale, (x, 40 + (2 + k) * cell_h + 30))
    cv2.imwrite(a.out, img)
    print(a.out)


if __name__ == "__main__":
    main()
