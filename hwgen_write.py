#!/usr/bin/env python3
"""Write with the trained model: text in, pen strokes out.

This is the other ink source hw_compose knows about. The glyph bank replays ink
the writer actually made; this draws a fresh trajectory for whatever it is given,
so a repeated letter comes out differently every time and a word nobody has ever
written still comes out in their hand.

    from hwgen_write import Handwriter
    hw = Handwriter("model_own")
    strokes = hw.strokes("answer")        # [(N,2) arrays], cap heights, baseline at 0

Sampling is stochastic; `seed` makes one line reproducible.
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch

import hw_model as hm

ROOT = os.path.dirname(os.path.abspath(__file__))


class Handwriter:
    """A trained hand. Loads once, writes many times."""

    def __init__(self, ckpt_dir: str = "model_own", device: Optional[str] = None):
        d = ckpt_dir if os.path.isabs(ckpt_dir) else os.path.join(ROOT, ckpt_dir)
        ck = torch.load(os.path.join(d, "best.pt"), map_location="cpu")
        self.cfg = hm.ModelConfig(**ck["cfg"])
        self.tok = hm.Tokenizer.load(os.path.join(d, "tokenizer.json"))
        self.scale = float(ck.get("scale", 15.0))
        self.model = hm.HandwritingModel(self.cfg)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.device = torch.device(device) if device else torch.device("cpu")
        self.model.to(self.device)
        self.valid = float(ck.get("valid", float("nan")))
        self.epoch = int(ck.get("epoch", -1))

    def strokes(self, label: str, temp: float = 0.75, seed: Optional[int] = None,
                tries: int = 3) -> List[np.ndarray]:
        """One writing of `label`, as strokes in cap heights with the baseline at 0.

        Retries a few times: sampling occasionally wanders off or stops early, and
        a caller that gets an empty list has no way to tell that from "cannot".
        """
        ids = torch.tensor([self.tok.encode(label, max_len=self.cfg.max_label)],
                           dtype=torch.long, device=self.device)
        best: List[np.ndarray] = []
        for k in range(max(tries, 1)):
            if seed is not None:
                torch.manual_seed(seed + k)
            with torch.no_grad():
                seq = hm.sample(self.model, ids, max_len=self.cfg.max_seq, temp=temp,
                                device=self.device)
            st = hm.deltas_to_strokes(np.asarray(seq) / self.scale)
            st = [s for s in st if len(s) > 1]
            if not st:
                continue
            if sum(len(s) for s in st) > sum(len(s) for s in best):
                best = st
            if _plausible(st, label):
                break
        return _on_baseline(best)


    def words(self, labels: List[str], temp: float = 0.75,
              seed: Optional[int] = None, pen_temp: float = 0.5) -> List[List[np.ndarray]]:
        """Write several things at once -- one pass for the whole page."""
        if not labels:
            return []
        if seed is not None:
            torch.manual_seed(seed)
        ids = [self.tok.encode(w, max_len=self.cfg.max_label) for w in labels]
        L = max(len(i) for i in ids)
        tok = torch.zeros(len(ids), L, dtype=torch.long)
        for i, row in enumerate(ids):
            tok[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        seqs = hm.sample_batch(self.model, tok, max_len=self.cfg.max_seq, temp=temp,
                               pen_temp=pen_temp, device=self.device)
        out = []
        for s in seqs:
            st = [x for x in hm.deltas_to_strokes(np.asarray(s) / self.scale) if len(x) > 1]
            out.append(_on_baseline(st))
        return out


def _plausible(strokes: List[np.ndarray], label: str) -> bool:
    """A quick sanity check on a sample: about the right size for the text."""
    if not strokes:
        return False
    pts = np.concatenate(strokes)
    w, h = np.ptp(pts, 0)
    return 0.2 * len(label) < w < 2.2 * len(label) + 1.5 and 0.25 < h < 3.0


def _on_baseline(strokes: List[np.ndarray]) -> List[np.ndarray]:
    """Put the sample where the composer expects it: x from 0, baseline at y=0.

    The baseline is taken as the bottom of the body, ignoring descenders, so a
    'g' hangs below the line instead of sitting on it."""
    if not strokes:
        return []
    pts = np.concatenate(strokes)
    x0 = float(pts[:, 0].min())
    ys = np.sort(pts[:, 1])
    base = float(ys[int(0.90 * (len(ys) - 1))])        # 90th percentile of y, not the max
    return [np.stack([s[:, 0] - x0, s[:, 1] - base], 1).astype(np.float32) for s in strokes]
