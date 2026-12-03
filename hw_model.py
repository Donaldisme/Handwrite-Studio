# === tokenizer + stroke encoding ============================================
from __future__ import annotations
import json, math, os, re, time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

MODEL_VERSION = "hwgen-mdn-1"

# Order matters: longest-first, so "\frac" never splits into "\f" + "rac".
_TOKEN_RE = re.compile(r"""
      \\[a-zA-Z]+          # a LaTeX control word
    | \\.                  # an escaped single character
    | \s+                  # runs of whitespace collapse to one token
    | .                    # anything else, one character at a time
""", re.X)

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


def tokenize_label(s: str) -> List[str]:
    out = []
    for m in _TOKEN_RE.finditer(s or ""):
        t = m.group(0)
        out.append(" " if t.isspace() else t)
    return out


class Tokenizer:
    def __init__(self, vocab: List[str]):
        self.itos = list(vocab)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, labels, min_count: int = 1, max_size: int = 4096) -> "Tokenizer":
        from collections import Counter
        c = Counter(t for lab in labels for t in tokenize_label(lab))
        keep = [t for t, n in c.most_common() if n >= min_count][: max_size - len(SPECIALS)]
        return cls(SPECIALS + keep)

    def __len__(self):
        return len(self.itos)

    def encode(self, s: str, max_len: Optional[int] = None) -> List[int]:
        unk = self.stoi[UNK]
        ids = [self.stoi[BOS]] + [self.stoi.get(t, unk) for t in tokenize_label(s)] + [self.stoi[EOS]]
        return ids[:max_len] if max_len else ids

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids
                       if 0 <= i < len(self.itos) and self.itos[i] not in SPECIALS)

    def coverage(self, labels) -> float:
        """Fraction of tokens that are NOT <unk> — a vocab that silently drops half
        the LaTeX would train a model that cannot represent the prompt."""
        tot = unk = 0
        for lab in labels:
            for t in tokenize_label(lab):
                tot += 1
                unk += (t not in self.stoi)
        return 1.0 - (unk / tot if tot else 0.0)

    def save(self, path):
        json.dump({"version": MODEL_VERSION, "itos": self.itos}, open(path, "w"))

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path))["itos"])


# ------------------------------- stroke <-> sequence -------------------------
def strokes_to_deltas(strokes: List[np.ndarray], scale: float = 1.0,
                      offset: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """(N,3) arrays -> (T,5) of (dx, dy, p_draw, p_lift, p_end).

    Deltas, not absolute coordinates: position is unbounded, motion is not, and a
    model that predicts motion generalises across the page.

    The pen state is a 3-way one-hot rather than a single lift flag, because the
    model needs to say "the drawing is finished" as something other than "the pen
    is up" -- otherwise sampling has no stopping rule and runs to max_seq every
    time, scribbling past the end of the glyph.
    """
    pts, lift = [], []
    for st in strokes:
        if st.shape[0] == 0:
            continue
        xy = (st[:, :2].astype(np.float64) - np.asarray(offset)) * scale
        pts.append(xy)
        f = np.zeros(len(xy)); f[-1] = 1.0
        lift.append(f)
    if not pts:
        return np.zeros((0, 5), dtype=np.float32)
    xy = np.concatenate(pts, 0)
    lift = np.concatenate(lift, 0)
    d = np.zeros_like(xy)
    d[1:] = xy[1:] - xy[:-1]          # the first delta is 0: the sequence starts in place
    T = len(xy)
    out = np.zeros((T + 1, 5), dtype=np.float32)
    out[:T, 0:2] = d
    out[:T, 2] = 1.0 - lift           # p_draw
    out[:T, 3] = lift                 # p_lift
    out[T, 4] = 1.0                   # p_end, one final row
    return out


def deltas_to_strokes(seq: np.ndarray) -> List[np.ndarray]:
    """Inverse of strokes_to_deltas, up to the dropped absolute origin."""
    if len(seq) == 0:
        return []
    end = np.flatnonzero(seq[:, 4] > 0.5)
    seq = seq[: end[0]] if len(end) else seq
    if len(seq) == 0:
        return []
    xy = np.cumsum(seq[:, :2].astype(np.float64), 0)
    out, start = [], 0
    for i in np.flatnonzero(seq[:, 3] > 0.5):
        if i + 1 > start:
            out.append(xy[start:i + 1].astype(np.float32))
        start = i + 1
    if start < len(xy):
        out.append(xy[start:].astype(np.float32))
    return [s for s in out if len(s) > 0]


# === model ===================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_head: int = 8
    n_enc: int = 3            # layers over the label
    n_dec: int = 6            # layers over the pen trajectory
    d_ff: int = 1024
    dropout: float = 0.1
    n_mix: int = 20           # bivariate Gaussians in the mixture
    max_label: int = 192
    max_seq: int = 1024
    # Floor on the Gaussian spread. Without one the density term is unbounded
    # below: the optimiser drives it to -inf by shrinking sigma and stops paying
    # attention to the pen head, which then never learns to end the glyph.
    sigma_min: float = 0.02


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class HandwritingModel(nn.Module):
    """Predicts the NEXT pen movement as a mixture of bivariate Gaussians,
    conditioned on the label through cross-attention.

    A mixture, not a single point: at any moment a stroke can plausibly continue
    several ways, and a model trained with plain MSE averages them into a mushy
    line through the middle. The mixture keeps the alternatives separate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos = PositionalEncoding(cfg.d_model, max(cfg.max_seq, cfg.max_label) + 8)
        self.inp = nn.Linear(5, cfg.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_head, cfg.d_ff, cfg.dropout,
            batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, cfg.n_enc)
        dec_layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.n_head, cfg.d_ff, cfg.dropout,
            batch_first=True, norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.n_dec)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 6 * cfg.n_mix + 3)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def encode_label(self, tokens):
        pad = tokens.eq(0)
        h = self.pos(self.tok_emb(tokens) * math.sqrt(self.cfg.d_model))
        return self.encoder(h, src_key_padding_mask=pad), pad

    def forward(self, tokens, seq, seq_pad=None):
        """tokens (B,L) int64; seq (B,T,5) float -> params (B,T,6M+3)."""
        mem, mem_pad = self.encode_label(tokens)
        h = self.pos(self.inp(seq))
        T = seq.size(1)
        causal = torch.triu(torch.ones(T, T, device=seq.device, dtype=torch.bool), 1)
        h = self.decoder(h, mem, tgt_mask=causal,
                         tgt_key_padding_mask=seq_pad,
                         memory_key_padding_mask=mem_pad)
        return self.head(self.norm(h))

    def split_params(self, p):
        M = self.cfg.n_mix
        pi, mu1, mu2, s1, s2, rho = torch.split(p[..., :6 * M], M, dim=-1)
        pen = p[..., 6 * M:]        # 3 logits: draw / lift / end
        log_pi = F.log_softmax(pi, dim=-1)
        # clamped before exp: an unbounded sigma collapses the likelihood to NaN
        smin = self.cfg.sigma_min
        s1 = torch.exp(s1.clamp(-7, 7)) + smin
        s2 = torch.exp(s2.clamp(-7, 7)) + smin
        rho = torch.tanh(rho) * 0.999
        return log_pi, mu1, mu2, s1, s2, rho, pen


# pen_weight defaults to 3.0, not 1.0, and that is not a knob to leave alone: the
# density term is unbounded below, so at weight 1.0 the optimiser buys loss by
# sharpening sigma and abandons the pen head. Measured on a single overfit glyph,
# p(end) at the correct step went 0.17 -> 0.78 and sampling started terminating.
#
# A glyph is ~300 "keep drawing" steps, ~5 lifts and exactly 1 end. Unweighted,
# the cheapest thing the pen head can do is answer "keep drawing" every time --
# which it does, and then sampling never terminates. These weights buy the rare
# events enough gradient to be learned; they were chosen by watching the pen
# cross-entropy actually fall instead of plateauing at the always-draw floor.
PEN_CLASS_WEIGHT = (1.0, 8.0, 20.0)      # draw, lift, end


def mdn_loss(model, params, target, mask=None, pen_weight: float = 3.0,
             pen_class_weight=PEN_CLASS_WEIGHT):
    """Negative log-likelihood of the next (dx, dy) plus weighted pen-state CE."""
    log_pi, mu1, mu2, s1, s2, rho, pen = model.split_params(params)
    x = target[..., 0:1]
    y = target[..., 1:2]
    z1 = (x - mu1) / s1
    z2 = (y - mu2) / s2
    one_m = 1 - rho ** 2
    Z = z1 ** 2 + z2 ** 2 - 2 * rho * z1 * z2
    log_n = (-Z / (2 * one_m) - math.log(2 * math.pi)
             - torch.log(s1) - torch.log(s2) - 0.5 * torch.log(one_m))
    nll = -torch.logsumexp(log_pi + log_n, dim=-1)
    # cross-entropy over the 3 pen states, against the one-hot target
    logp = F.log_softmax(pen, dim=-1)
    if pen_class_weight is not None:
        w = torch.as_tensor(pen_class_weight, device=pen.device, dtype=pen.dtype)
        bce = -((logp * target[..., 2:5]) * w).sum(-1)
    else:
        bce = -(logp * target[..., 2:5]).sum(-1)
    loss = nll + pen_weight * bce
    if mask is not None:
        loss = loss * mask
        denom = mask.sum().clamp(min=1)
        return loss.sum() / denom, (nll * mask).sum() / denom, (bce * mask).sum() / denom
    return loss.mean(), nll.mean(), bce.mean()


@torch.no_grad()
def sample(model, tokens, max_len: int = 600, temp: float = 0.8,
           pen_temp: Optional[float] = None, greedy_pen: bool = False,
           device=None) -> np.ndarray:
    """Autoregressively draw one sequence. Returns (T,5).

    `temp` scales the Gaussian spread AND flattens the mixture weights; below 1 it
    makes the hand steadier, above 1 shakier. The pen state gets its own
    temperature because the same setting rarely suits both.
    """
    model.eval()
    device = device or next(model.parameters()).device
    pen_temp = temp if pen_temp is None else pen_temp
    tokens = tokens.to(device)
    if tokens.dim() == 1:
        tokens = tokens[None]
    seq = torch.zeros(1, 1, 5, device=device)
    seq[0, 0, 2] = 1.0                       # start with the pen down, at rest
    out = []
    for _ in range(max_len):
        p = model(tokens, seq[:, -model.cfg.max_seq:])
        log_pi, mu1, mu2, s1, s2, rho, pen = model.split_params(p[:, -1])
        k = torch.distributions.Categorical(logits=log_pi / max(temp, 1e-6)).sample()
        g = lambda t: t.gather(-1, k[:, None]).squeeze(-1)
        m1, m2, sd1, sd2, r = g(mu1), g(mu2), g(s1) * temp, g(s2) * temp, g(rho)
        z1, z2 = torch.randn_like(m1), torch.randn_like(m2)
        dx = m1 + sd1 * z1
        dy = m2 + sd2 * (r * z1 + math.sqrt(1.0) * (1 - r ** 2).clamp(min=1e-6).sqrt() * z2)
        state = (pen.argmax(-1) if greedy_pen else
                 torch.distributions.Categorical(logits=pen / max(pen_temp, 1e-6)).sample())
        step = torch.zeros(1, 1, 5, device=device)
        step[0, 0, 0], step[0, 0, 1] = dx, dy
        step[0, 0, 2 + int(state.item())] = 1.0
        out.append(step[0, 0].cpu().numpy().copy())
        seq = torch.cat([seq, step], 1)
        if int(state.item()) == 2:           # p_end: the model says the glyph is finished
            break
    return np.asarray(out, dtype=np.float32) if out else np.zeros((0, 5), np.float32)


@torch.no_grad()
def sample_batch(model, tokens, max_len: int = 600, temp: float = 0.8,
                 pen_temp: Optional[float] = None, device=None,
                 greedy_pen: bool = False) -> List[np.ndarray]:
    """Draw a whole batch of sequences at once, each stopping on its own.

    Sampling is autoregressive, so a word costs one forward pass per point --
    twenty seconds on a CPU. A page has a hundred words; drawn one at a time that
    is half an hour of waiting, and drawn together it is one.
    """
    model.eval()
    device = device or next(model.parameters()).device
    pen_temp = temp if pen_temp is None else pen_temp
    tokens = tokens.to(device)
    B = tokens.size(0)
    seq = torch.zeros(B, 1, 5, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    out = [[] for _ in range(B)]
    for _ in range(max_len):
        p = model(tokens, seq[:, -model.cfg.max_seq:])
        log_pi, mu1, mu2, s1, s2, rho, pen = model.split_params(p[:, -1])
        k = torch.distributions.Categorical(logits=log_pi / max(temp, 1e-6)).sample()
        g = lambda t: t.gather(-1, k[:, None]).squeeze(-1)
        m1, m2, sd1, sd2, r = g(mu1), g(mu2), g(s1) * temp, g(s2) * temp, g(rho)
        z1, z2 = torch.randn_like(m1), torch.randn_like(m2)
        dx = m1 + sd1 * z1
        dy = m2 + sd2 * (r * z1 + (1 - r ** 2).clamp(min=1e-6).sqrt() * z2)
        state = (pen.argmax(-1) if greedy_pen else
                 torch.distributions.Categorical(logits=pen / max(pen_temp, 1e-6)).sample())
        step = torch.zeros(B, 1, 5, device=device)
        step[:, 0, 0], step[:, 0, 1] = dx, dy
        step[torch.arange(B, device=device), 0, 2 + state] = 1.0
        cpu = step[:, 0].cpu().numpy()
        for i in range(B):
            if not bool(done[i]):
                out[i].append(cpu[i].copy())
        done = done | state.eq(2)
        if bool(done.all()):
            break
        seq = torch.cat([seq, step], 1)
    return [np.asarray(o, dtype=np.float32) if o else np.zeros((0, 5), np.float32)
            for o in out]


# === dataset =================================================================
# pyarrow is imported where it is used: the Parquet corpus is one way to train,
# and a checkpoint trained from a stroke bank should not need the reader for it.
from torch.utils.data import Dataset, DataLoader

DATA_COLS = ["id", "source", "split", "content_type", "label", "label_normalized",
             "writer_id", "n_points", "stroke_offsets", "points_xyt",
             "norm_offset_x", "norm_offset_y", "norm_scale"]


def shard_paths(root: str, sources=None, splits=None) -> List[str]:
    import glob
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*", "*"))):
        src, sp = d.split(os.sep)[-2:]
        if (sources and src not in sources) or (splits and sp not in splits):
            continue
        if os.path.exists(os.path.join(d, "_SUCCESS.json")):
            out += sorted(glob.glob(os.path.join(d, "part-*.parquet")))
    return out


class InkDataset(Dataset):
    """Parquet shards -> (label ids, delta sequence).

    Normalisation comes from the columns notebook 01 already computed, so training
    and the corpus agree by construction instead of by a re-derived guess.
    """

    def __init__(self, files: List[str], tokenizer: Tokenizer, cfg: ModelConfig,
                 max_points: int = 900, min_points: int = 8, rdp_epsilon: float = 0.0,
                 limit: Optional[int] = None, use_normalized_label: bool = True):
        import pyarrow.parquet as pq
        self.tok, self.cfg = tokenizer, cfg
        self.rdp = rdp_epsilon
        self.rows: List[Dict[str, Any]] = []
        for f in files:
            have = set(pq.read_schema(f).names)
            t = pq.read_table(f, columns=[c for c in DATA_COLS if c in have])
            for r in t.to_pylist():
                n = r.get("n_points") or 0
                if not (min_points <= n <= max_points):
                    continue
                lab = (r.get("label_normalized") if use_normalized_label else None) or r.get("label")
                if not lab:
                    continue
                self.rows.append({"label": lab, "pts": r["points_xyt"],
                                  "off": r["stroke_offsets"],
                                  "ox": r["norm_offset_x"], "oy": r["norm_offset_y"],
                                  "sc": r["norm_scale"], "id": r["id"]})
                if limit and len(self.rows) >= limit:
                    break
            if limit and len(self.rows) >= limit:
                break

    def __len__(self):
        return len(self.rows)

    def labels(self):
        return [r["label"] for r in self.rows]

    def __getitem__(self, i):
        r = self.rows[i]
        pts = np.asarray(r["pts"], dtype=np.float32).reshape(-1, 3)
        off = np.asarray(r["off"], dtype=np.int64)
        strokes = [pts[off[k]:off[k + 1]] for k in range(len(off) - 1)]
        if self.rdp > 0:
            from core import rdp_simplify
            strokes = [rdp_simplify(s, self.rdp) for s in strokes if len(s)]
        seq = strokes_to_deltas(strokes, scale=float(r["sc"]),
                                offset=(float(r["ox"]), float(r["oy"])))
        seq = seq[: self.cfg.max_seq]
        ids = self.tok.encode(r["label"], self.cfg.max_label)
        return torch.tensor(ids), torch.tensor(seq)


def collate(batch):
    """Right-pad both sides and return the masks the model and loss need."""
    ids, seqs = zip(*batch)
    L = max(len(i) for i in ids)
    T = max(len(s) for s in seqs)
    B = len(batch)
    tok = torch.zeros(B, L, dtype=torch.long)
    seq = torch.zeros(B, T, 5)
    pad = torch.ones(B, T, dtype=torch.bool)
    for b, (i, s) in enumerate(zip(ids, seqs)):
        tok[b, : len(i)] = i
        seq[b, : len(s)] = s
        pad[b, : len(s)] = False
    return tok, seq, pad


# === training ================================================================
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_ckpt(path, model, opt, sched, step, epoch, cfg: ModelConfig, tok: Tokenizer,
              best: float, history: List[Dict[str, Any]]):
    """Written to a temp file and renamed, so a disconnect mid-write cannot leave
    a half-file that fails to load on resume."""
    tmp = path + ".tmp"
    torch.save({"version": MODEL_VERSION, "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict() if sched else None,
                "step": step, "epoch": epoch, "cfg": asdict(cfg),
                "itos": tok.itos, "best": best, "history": history}, tmp)
    os.replace(tmp, path)


def load_ckpt(path, map_location=None):
    return torch.load(path, map_location=map_location or "cpu", weights_only=False)


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = 40) -> Dict[str, float]:
    model.eval()
    tot = n = 0.0
    parts = {"nll": 0.0, "pen": 0.0}
    for i, (tokens, seq, pad) in enumerate(loader):
        if i >= max_batches:
            break
        tokens, seq, pad = tokens.to(device), seq.to(device), pad.to(device)
        p = model(tokens, seq[:, :-1], pad[:, :-1])
        loss, nll, pen = mdn_loss(model, p, seq[:, 1:], (~pad[:, 1:]).float())
        tot += loss.item(); parts["nll"] += nll.item(); parts["pen"] += pen.item(); n += 1
    n = max(n, 1)
    return {"loss": tot / n, "nll": parts["nll"] / n, "pen": parts["pen"] / n}


def train(model, train_loader, valid_loader, *, device, epochs=10, lr=3e-4,
          weight_decay=0.01, warmup=500, grad_clip=1.0, ckpt_dir=".",
          tokenizer=None, log_every=50, eval_every=500, resume=True,
          max_steps=None, log=print):
    """Resumable training loop. Re-running after a disconnect continues from the
    last checkpoint rather than starting over."""
    os.makedirs(ckpt_dir, exist_ok=True)
    last_p = os.path.join(ckpt_dir, "last.pt")
    best_p = os.path.join(ckpt_dir, "best.pt")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                            betas=(0.9, 0.95))
    total = max_steps or (epochs * max(1, len(train_loader)))

    def lr_at(s):
        if s < warmup:
            return (s + 1) / max(1, warmup)
        t = (s - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    step, start_epoch, best, history = 0, 0, float("inf"), []
    if resume and os.path.exists(last_p):
        try:
            ck = load_ckpt(last_p, device)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            if ck.get("sched"):
                sched.load_state_dict(ck["sched"])
            step, start_epoch = ck["step"], ck["epoch"]
            best, history = ck.get("best", float("inf")), ck.get("history", [])
            log(f"[resume] step {step:,}, epoch {start_epoch}, best {best:.4f}")
        except Exception as e:
            log(f"[resume] checkpoint unusable ({e}) — starting fresh")

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        for tokens, seq, pad in train_loader:
            tokens, seq, pad = tokens.to(device), seq.to(device), pad.to(device)
            p = model(tokens, seq[:, :-1], pad[:, :-1])
            loss, nll, pen = mdn_loss(model, p, seq[:, 1:], (~pad[:, 1:]).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step(); sched.step(); step += 1

            if step % log_every == 0:
                log(f"  ep{epoch} step {step:>6,}  loss {loss.item():8.3f}  "
                    f"nll {nll.item():8.3f}  pen {pen.item():.3f}  "
                    f"|g| {float(gn):5.2f}  lr {sched.get_last_lr()[0]:.2e}  "
                    f"{(time.time()-t0)/60:.1f}m")
            if step % eval_every == 0:
                m = evaluate(model, valid_loader, device)
                history.append({"step": step, **m})
                log(f"  [eval] step {step:,}  loss {m['loss']:.4f}  nll {m['nll']:.4f}  "
                    f"pen {m['pen']:.4f}" + ("   <- best" if m["loss"] < best else ""))
                if m["loss"] < best:
                    best = m["loss"]
                    save_ckpt(best_p, model, opt, sched, step, epoch, model.cfg,
                              tokenizer, best, history)
                save_ckpt(last_p, model, opt, sched, step, epoch, model.cfg,
                          tokenizer, best, history)
                model.train()
            if max_steps and step >= max_steps:
                return _finish(model, opt, sched, step, epoch, tokenizer, best, history,
                               valid_loader, device, last_p, best_p, log,
                               f"reached max_steps={max_steps}")
        save_ckpt(last_p, model, opt, sched, step, epoch + 1, model.cfg,
                  tokenizer, best, history)
    return _finish(model, opt, sched, step, epochs, tokenizer, best, history,
                   valid_loader, device, last_p, best_p, log, "training complete")


def _finish(model, opt, sched, step, epoch, tokenizer, best, history,
            valid_loader, device, last_p, best_p, log, why):
    """Always evaluate and checkpoint on the way out.

    Without this, a run shorter than one `eval_every` window ends having written no
    `best.pt` at all, and the summary reports "not trained yet" for a model that
    did train. Short runs are the normal case on a Colab session that got cut off.
    """
    m = evaluate(model, valid_loader, device)
    history.append({"step": step, **m, "final": True})
    log(f"  [final] step {step:,}  loss {m['loss']:.4f}  nll {m['nll']:.4f}  "
        f"pen {m['pen']:.4f}   ({why})")
    if m["loss"] < best:
        best = m["loss"]
        save_ckpt(best_p, model, opt, sched, step, epoch, model.cfg, tokenizer,
                  best, history)
    save_ckpt(last_p, model, opt, sched, step, epoch, model.cfg, tokenizer,
              best, history)
    return {"step": step, "best": best, "history": history}
