#!/usr/bin/env python3
"""Train a model to write in the writer's hand, from their own recovered strokes.

Not a glyph bank: this learns the pen's motion for a piece of text and samples a
fresh trajectory every time, so the same letter comes out differently on every
line -- the thing assembling stored outlines can never do.

    python3 train_own.py --epochs 40                 # train, writing checkpoints
    python3 train_own.py --sample the answer is      # write with the last checkpoint

The set is small (a few hundred samples of one hand), so everything here is
aimed at not memorising it: a small model, heavy augmentation, and a held-out
tenth watched for the moment validation stops following training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import hw_model as hm

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "model_own")
SCALE = 15.0                      # cap heights -> model units
MAX_SEQ = 320      # about 25 points a letter, so a word is a few hundred steps


def load_many(paths: Sequence[str]) -> List[List[Tuple[str, List[np.ndarray]]]]:
    return [load(p) for p in paths if os.path.exists(p)]


def load(path: str) -> List[Tuple[str, List[np.ndarray]]]:
    z = np.load(path)
    pts, s_n = z["points"], z["stroke_pt_n"]
    start = np.concatenate([[0], np.cumsum(s_n)[:-1]])
    out = []
    for lab, g0, gn in zip(z["labels"], z["glyph_stroke_start"], z["glyph_stroke_n"]):
        strokes = [pts[start[i]:start[i] + s_n[i]].astype(np.float64)
                   for i in range(g0, g0 + gn)]
        if sum(len(s) for s in strokes) + 1 <= MAX_SEQ:
            out.append((str(lab), strokes))
    return out


def augment(strokes: List[np.ndarray], rng: random.Random) -> List[np.ndarray]:
    """One writing of the same thing: nobody writes a word twice the same way.

    Size, lean, a slow waver along the line and a little tremble -- the
    variation a hand has anyway. Without it a few hundred samples are memorised
    in minutes and the model writes them back verbatim.
    """
    sx, sy = 1 + rng.gauss(0, 0.06), 1 + rng.gauss(0, 0.06)
    shear = rng.gauss(0, 0.07)
    th = math.radians(rng.gauss(0, 2.2))
    amp = abs(rng.gauss(0, 0.012))
    fx, fy = rng.uniform(0.6, 1.8), rng.uniform(0.6, 1.8)
    px, py = rng.uniform(0, math.tau), rng.uniform(0, math.tau)
    tremble = abs(rng.gauss(0, 0.004))
    out = []
    for s in strokes:
        x, y = s[:, 0] * sx, s[:, 1] * sy
        x = x - y * shear
        xr = x * math.cos(th) - y * math.sin(th)
        yr = x * math.sin(th) + y * math.cos(th)
        xr = xr + amp * np.sin(px + fx * math.tau * y)
        yr = yr + amp * np.sin(py + fy * math.tau * x)
        if tremble:
            xr = xr + np.random.normal(0, tremble, len(xr))
            yr = yr + np.random.normal(0, tremble, len(yr))
        out.append(np.stack([xr, yr], 1))
    return out


class OwnInk(Dataset):
    def __init__(self, items, tok: hm.Tokenizer, cfg: hm.ModelConfig,
                 repeats: int = 1, train: bool = True):
        self.items, self.tok, self.cfg = items, tok, cfg
        self.repeats, self.train = repeats, train

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, i):
        label, strokes = self.items[i % len(self.items)]
        rng = random.Random((i * 7919) ^ (0 if not self.train else random.randrange(1 << 30)))
        if self.train:
            strokes = augment(strokes, rng)

        origin = strokes[0][0]
        seq = hm.strokes_to_deltas(strokes, scale=SCALE, offset=tuple(origin))
        ids = self.tok.encode(label, max_len=self.cfg.max_label)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(seq[: self.cfg.max_seq], dtype=torch.float32))


def collate(batch):
    toks = [b[0] for b in batch]
    seqs = [b[1] for b in batch]
    L = max(len(t) for t in toks)
    T = max(len(s) for s in seqs)
    tok = torch.zeros(len(batch), L, dtype=torch.long)
    seq = torch.zeros(len(batch), T, 5)
    mask = torch.zeros(len(batch), T, dtype=torch.bool)       # True where padded
    for i, (t, s) in enumerate(zip(toks, seqs)):
        tok[i, : len(t)] = t
        seq[i, : len(s)] = s
        mask[i, len(s):] = True
    return tok, seq, mask


class LengthBatches(torch.utils.data.Sampler):
    """Batches drawn from length-sorted pools, the pools themselves shuffled."""

    def __init__(self, lengths: Sequence[int], batch: int, pool: int = 40):
        self.order = np.argsort(np.asarray(lengths, dtype=np.int64))
        self.batch, self.pool = batch, pool * batch

    def __iter__(self):
        chunks = [self.order[i:i + self.pool] for i in range(0, len(self.order), self.pool)]
        random.shuffle(chunks)
        batches = []
        for c in chunks:
            c = np.random.permutation(c)
            batches += [c[i:i + self.batch].tolist()
                        for i in range(0, len(c) - self.batch + 1, self.batch)]
        random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.order) // self.batch


def build(items, seed: int = 0):
    labels = [lab for lab, _ in items]
    tok = hm.Tokenizer.build(labels)
    cfg = hm.ModelConfig(vocab_size=len(tok), d_model=192, n_head=6, n_enc=2, n_dec=4,
                         d_ff=768, dropout=0.15, n_mix=20, max_seq=MAX_SEQ, max_label=48)
    torch.manual_seed(seed)
    return tok, cfg, hm.HandwritingModel(cfg)


def run(args):
    # His own writing is the target; the synthesised set is what makes the mapping
    # from text to pen path learnable at all. Validation is on held-out REAL
    # samples only -- doing well on more synthetic data proves nothing.
    real = load(os.path.join(ROOT, "strokes_own.npz"))
    synth = load(os.path.join(ROOT, "synth_strokes.npz")) if args.synth else []
    rng = random.Random(7)
    rng.shuffle(real)
    n_val = max(8, len(real) // 10)
    val_items, real_train = real[:n_val], real[n_val:]
    train_items = synth + real_train * args.real_repeat
    rng.shuffle(train_items)
    tok, cfg, model = build(train_items + val_items)
    print(f"synthetic {len(synth)} + real {len(real_train)}x{args.real_repeat}"
          f" = {len(train_items)} training samples")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{len(val_items)} held out (real) | vocab {len(tok)} | "
          f"{n_par/1e6:.2f}M parameters | device {dev}")

    # Batches of similar length. Padding every batch to its longest sample was
    # most of the compute: a 60-point word in a batch with a 600-point phrase is
    # ten times the work it needs.
    train_ds = OwnInk(train_items, tok, cfg, repeats=args.repeats, train=True)
    lens = [sum(len(s) for s in st) for _, st in train_items] * args.repeats
    tr = DataLoader(train_ds, batch_sampler=LengthBatches(lens, args.batch),
                    collate_fn=collate)
    va = DataLoader(OwnInk(val_items, tok, cfg, repeats=4, train=False),
                    batch_size=args.batch, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1),
                                                pct_start=0.15)
    os.makedirs(OUT, exist_ok=True)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(args.epochs):
        model.train()
        tot = n = 0.0
        for tokens, seq, pad in tr:
            tokens, seq, pad = tokens.to(dev), seq.to(dev), pad.to(dev)
            params = model(tokens, seq[:, :-1], seq_pad=pad[:, :-1])
            loss, nll, pen = hm.mdn_loss(model, params, seq[:, 1:], mask=~pad[:, 1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss); n += 1
        model.eval()
        vtot = vn = 0.0
        with torch.no_grad():
            for tokens, seq, pad in va:
                tokens, seq, pad = tokens.to(dev), seq.to(dev), pad.to(dev)
                params = model(tokens, seq[:, :-1], seq_pad=pad[:, :-1])
                loss, _, _ = hm.mdn_loss(model, params, seq[:, 1:], mask=~pad[:, 1:])
                vtot += float(loss); vn += 1
        tr_l, va_l = tot / max(n, 1), vtot / max(vn, 1)
        hist.append({"epoch": ep, "train": tr_l, "valid": va_l})
        mark = ""
        if va_l < best:
            best = va_l
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "scale": SCALE, "epoch": ep, "valid": va_l},
                       os.path.join(OUT, "best.pt"))
            mark = "  <- saved"
        print(f"epoch {ep+1:3d}/{args.epochs}  train {tr_l:8.3f}  valid {va_l:8.3f}"
              f"  {time.time()-t0:5.0f}s{mark}", flush=True)
        json.dump(hist, open(os.path.join(OUT, "history.json"), "w"), indent=1)
    print(f"best validation {best:.3f}; checkpoint in {OUT}")


def write(words: List[str], out_png: str, temp: float = 0.75, seed: int = 0):
    """Sample each word from the trained model and draw them side by side."""
    import cv2
    ck = torch.load(os.path.join(OUT, "best.pt"), map_location="cpu")
    cfg = hm.ModelConfig(**ck["cfg"])
    tok = hm.Tokenizer.load(os.path.join(OUT, "tokenizer.json"))
    model = hm.HandwritingModel(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(seed)
    cell, scale = 320, 150.0
    img = np.full((cell, cell * max(len(words), 1), 3), 255, np.uint8)
    for k, w in enumerate(words):
        ids = torch.tensor([tok.encode(w, max_len=cfg.max_label)], dtype=torch.long)
        with torch.no_grad():
            seq = hm.sample(model, ids, max_len=cfg.max_seq, temp=temp)
        strokes = hm.deltas_to_strokes(np.asarray(seq) / ck.get("scale", SCALE))
        if not strokes:
            continue
        pts = np.concatenate(strokes)
        mn = pts.min(0)
        off = np.array([k * cell + 30, 60]) - mn * scale
        for s in strokes:
            q = np.round(s * scale + off).astype(np.int32)
            for i in range(len(q) - 1):
                cv2.line(img, tuple(q[i]), tuple(q[i + 1]), (25, 25, 25), 3)
        cv2.putText(img, w, (k * cell + 8, cell - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (160, 40, 40), 1)
    cv2.imwrite(out_png, img)
    return out_png


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--repeats", type=int, default=1, help="augmented copies per sample")
    ap.add_argument("--real-repeat", type=int, default=30, dest="real_repeat",
                    help="how many times his own samples are repeated per epoch")
    ap.add_argument("--no-synth", dest="synth", action="store_false",
                    help="train on his own samples alone")
    ap.add_argument("--sample", nargs="*", help="write these with the saved checkpoint")
    ap.add_argument("--temp", type=float, default=0.75)
    a = ap.parse_args()
    if a.sample:
        print(write(a.sample, os.path.join(OUT, "samples.png"), temp=a.temp))
    else:
        run(a)


if __name__ == "__main__":
    main()
