"""
hw_compose — put handwriting onto a page.

Takes a label ("x^{3}=\\frac{p}{q}", "pack a rock") and a box on a page, and
produces pen strokes laid out inside that box, sitting on a baseline, at a size
that fits. Two sources of ink:

  * GlyphBank    glyphs assembled one by one. GlyphBank.default() loads the
                 bundled public bank -- MathWriting's most typical samples, ~7 per
                 glyph across 229 symbols (CC BY-NC-SA 4.0, non-commercial).
                 GlyphBank("path/to/own") loads your own captured InkML instead.
  * ModelSource  the trained checkpoint from notebook 02 (optional); writes a
                 whole label in one pass, including characters you never wrote.

For answers, GlyphBank.for_homework() is the one-liner: the writer's own letters,
digits (evened to one height) and whole words -- they join their letters, so a
word they wrote is kept in one piece -- with CleanSymbols for operators, relations
and arrows (constructed, legible by design) and the public bank behind that for
anything neither source has.

Layout is a small TeX-like box model: every piece has a width, an ascent above
the baseline and a descent below it, and boxes combine horizontally (runs),
vertically (fractions) and with scaling (super/subscripts). Coordinates are
y-DOWN throughout, matching the corpus: "above the baseline" is negative y.

Units: 1 em = cap height. Box coordinates on a page are whatever the page uses
(millimetres by default).
"""
from __future__ import annotations

import math
import os
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Strokes = List[np.ndarray]           # each (N, 2), y-down

# --------------------------------------------------------------- tokenising --
_TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|\s+|.")


def tokens(s: str) -> List[str]:
    # Common pasted mathematical Unicode has exactly the same semantics as its
    # control-word spelling. A trailing space separates the macro from a letter.
    mapping = {"−": "-", "–": "-", "×": r"\times ", "÷": r"\div ",
               "≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "≈": r"\approx ",
               "±": r"\pm ", "→": r"\rightarrow ", "⇒": r"\Rightarrow ",
               "∞": r"\infty ", "α": r"\alpha ", "β": r"\beta ",
               "θ": r"\theta ", "π": r"\pi ", "μ": r"\mu ",
               "ω": r"\omega ", "Δ": r"\Delta ", "’": "'", "‘": "'"}
    text = "".join(mapping.get(c, c) for c in (s or ""))
    return [(" " if t.isspace() else t) for t in _TOKEN_RE.findall(text)]


# ------------------------------------------------------------ glyph metrics --
# Where a glyph sits relative to the baseline, in em. (top, bottom) with y-down:
# top is negative (above the baseline), bottom 0 or positive (a descender).
ASCENDER = set("bdfhiklt") | set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set("0123456789")
XHEIGHT = set("acemnorsuvwxz")
DESCENDER = set("gjpqy")
GREEK_ASC = {r"\beta", r"\delta", r"\zeta", r"\theta", r"\lambda", r"\xi"}
GREEK_DESC = {r"\beta", r"\gamma", r"\zeta", r"\eta", r"\mu", r"\xi", r"\rho",
              r"\phi", r"\chi", r"\psi"}
TALL = {"(", ")", "[", "]", r"\{", r"\}", "|", "/", r"\int", r"\sum", r"\prod"}
OPERATOR = {"+", "-", "=", "<", ">", r"\times", r"\div", r"\pm", r"\leq", r"\geq",
            r"\neq", r"\approx", r"\cdot", r"\to", r"\in", r"\notin", r"\cup",
            r"\cap", r"\subset", r"\subseteq", r"\Rightarrow", r"\Leftrightarrow",
            r"\wedge", r"\vee", r"\neg"}
SMALL_PUNCT = {".", ",", ";", ":"}

# An answer may spell a symbol one way and the ink source another. MathWriting,
# for example, stores \leq as \le and \to as \rightarrow. Lookup goes through
# this table, so either spelling finds the glyph.
ALIASES = {r"\leq": r"\le", r"\geq": r"\ge", r"\neq": r"\ne", r"\to": r"\rightarrow",
           r"\sqrt{}": r"\sqrt", r"\gets": r"\leftarrow", r"\ldots": ".", "*": r"\cdot",
           r"\lt": "<", r"\gt": ">", r"\colon": ":", "'": r"\prime"}
OPERATOR |= {r"\le", r"\ge", r"\ne", r"\rightarrow", r"\leftarrow", r"\mp", r"\equiv",
             r"\Leftarrow", r"\implies", r"\longrightarrow", r"\hookrightarrow",
             r"\sim", r"\simeq", r"\cong", r"\propto", r"\ll", r"\gg", r"\iff",
             r"\mapsto", r"\leftrightarrow"}
RELATION = {"=", "<", ">", r"\le", r"\ge", r"\ne", r"\leq", r"\geq", r"\neq", r"\approx",
            r"\equiv", r"\sim", r"\simeq", r"\cong", r"\propto", r"\to", r"\rightarrow",
            r"\leftarrow", r"\Rightarrow", r"\Leftrightarrow", r"\iff", r"\mapsto",
            r"\in", r"\notin", r"\subset", r"\subseteq", r"\ll", r"\gg"}
# Function names: \sin, \ln, \lim ... Written as their own letters, set tight
# against each other and with a thin space after, the way a hand writes "sin x"
# rather than "s i n x". Without these a trigonometry page is unwritable: spelling
# them as bare letters puts maths spacing between every one.
FUNCTIONS = {r"\sin", r"\cos", r"\tan", r"\sec", r"\csc", r"\cot",
             r"\arcsin", r"\arccos", r"\arctan", r"\sinh", r"\cosh", r"\tanh",
             r"\ln", r"\log", r"\exp", r"\lim", r"\max", r"\min", r"\det",
             r"\deg", r"\gcd", r"\dim"}
FUNC_GAP = 0.18                      # em after a function name, before its argument
FUNC_TIGHT = 0.06                    # em between the letters of one

MATH_AXIS = -0.32                    # where operators centre, like TeX's axis
NATURAL_CAP = 5.2                    # mm: cap height of ordinary handwriting on A4
TARGET_SLANT = math.radians(6)       # a mild right lean, the most common hand
OPERATOR_WIDTH = 0.58                # kept for reference; sizing now uses OPERATOR_SIZE
OPERATOR_MAX_H = 0.62
# Operators are sized by their LONGEST side, not their width: an arrow is 2.8x wider
# than tall, so fitting it to the width of an '=' left it a fifth of a letter tall --
# a dash with a dot that nobody could read.
OPERATOR_SIZE = 0.66                 # the longest side of = + < \le \ne \approx ...
ARROW_LEN = 1.2                      # arrows are long: about one and a quarter letters
# Relations built from an '=' or a chevron are read by those bars, so they must be
# about as wide as '='. Written narrow, '\ne' read as a dagger and '\ge' as a colon.
NARROW_REL = {r"\le", r"\ge", r"\ne", r"\leq", r"\geq", r"\neq", "<", ">", r"\equiv"}
REL_MIN_W = 0.52
ARROWS = {r"\rightarrow", r"\leftarrow", r"\Rightarrow", r"\Leftarrow", r"\leftrightarrow",
          r"\Leftrightarrow", r"\to", r"\gets", r"\iff", r"\implies", r"\mapsto",
          r"\longrightarrow", r"\longleftarrow", r"\hookrightarrow", r"\rightleftharpoons"}


DIGIT_H = 1.0                        # em: an evened-out own digit, centre line


BIG_OPS = {r"\int": (-1.30, 0.45), r"\oint": (-1.30, 0.45), r"\iint": (-1.30, 0.45),
           r"\sum": (-1.10, 0.20), r"\prod": (-1.10, 0.20)}


def metric(tok: str) -> Tuple[float, float]:
    """(top, bottom) in em for a single token. y-down, baseline at 0."""
    if tok in BIG_OPS:
        return BIG_OPS[tok]
    if tok in XHEIGHT:
        return -0.58, 0.0
    if tok in DESCENDER:
        return -0.58, 0.34
    if tok in ASCENDER:
        return -1.0, 0.0
    if tok in TALL:
        return -1.05, 0.28
    if tok in OPERATOR:
        return MATH_AXIS - 0.27, MATH_AXIS + 0.27
    if tok in (":", ";"):
        # Two marks stacked, not one: with the full-stop's metric a colon came
        # out as a single dot on the line.
        return -0.55, 0.16 if tok == ";" else 0.0
    if tok in SMALL_PUNCT:
        return -0.14, 0.12 if tok == "," else 0.0
    if tok.startswith("\\") and tok[1:2].isupper():       # \Sigma, \Lambda …
        return -1.0, 0.0
    if tok.startswith("\\"):                               # lowercase greek etc.
        top = -1.0 if tok in GREEK_ASC else -0.6
        bot = 0.3 if tok in GREEK_DESC else 0.0
        return top, bot
    if tok == "?" or tok == "!":
        return -1.0, 0.0
    return -0.8, 0.0


# -------------------------------------------------------------- box model ----
@dataclass
class Box:
    """A laid-out piece. Strokes are positioned with the box's origin at the
    left end of its baseline; ascent/descent are the extents above/below it."""
    width: float
    ascent: float                     # >= 0, extends to y = -ascent
    descent: float                    # >= 0, extends to y = +descent
    strokes: Strokes = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    ph: Strokes = field(default_factory=list)    # placeholder outlines, never ink
    fills: Strokes = field(default_factory=list) # ink that is already an outline shape
    op: bool = False                              # a binary operator or relation
    rel: bool = False                             # a relation: = < \le -- wider spacing
    tok: str = ""                                 # the token, when the box is one glyph

    def shifted(self, dx: float, dy: float) -> Strokes:
        return [s + np.array([dx, dy], dtype=np.float32) for s in self.strokes]

    def shifted_ph(self, dx: float, dy: float) -> Strokes:
        return [s + np.array([dx, dy], dtype=np.float32) for s in self.ph]

    def shifted_fills(self, dx: float, dy: float) -> Strokes:
        return [s + np.array([dx, dy], dtype=np.float32) for s in self.fills]

    def has_content(self) -> bool:
        return bool(self.strokes or self.ph or self.fills)

    def profile(self, bands: int = 24) -> Optional[Tuple[float, float, np.ndarray, np.ndarray]]:
        """Where this box's ink starts and ends across its height.

        (top, band height, leftmost x per band, rightmost x per band). Used to set
        the gap between two glyphs by the ink itself rather than by the boxes:
        a 'y' whose loop hangs away to the left should sit closer than its box
        says, which is what stops assembled words from looking spaced out."""
        pts = [p for p in (self.strokes + self.fills) if len(p)]
        if not pts:
            return None
        a = np.concatenate(pts)
        top, bot = float(a[:, 1].min()), float(a[:, 1].max())
        h = max(bot - top, 1e-6) / bands
        idx = np.clip(((a[:, 1] - top) / h).astype(int), 0, bands - 1)
        left = np.full(bands, np.inf)
        right = np.full(bands, -np.inf)
        np.minimum.at(left, idx, a[:, 0])
        np.maximum.at(right, idx, a[:, 0])
        # A sparse straight stroke still passes through every intervening band.
        # Vertices alone missed those crossings and allowed neighbours to collide.
        segments = [np.stack([p[:-1], p[1:]], axis=1) for p in pts if len(p) > 1]
        if segments:
            seg = np.concatenate(segments)
            lo = seg[:, :, 1].min(axis=1)
            hi = seg[:, :, 1].max(axis=1)
            delta = seg[:, 1] - seg[:, 0]
            for j in range(bands):
                mask = (lo <= top + (j + 1) * h) & (hi >= top + j * h)
                if not np.any(mask):
                    continue
                ys = np.clip([top + j * h, top + (j + 1) * h], lo[mask, None], hi[mask, None])
                dy = delta[mask, 1, None]
                ratio = np.divide(ys - seg[mask, 0, 1, None], dy, out=np.zeros_like(ys), where=np.abs(dy) > 1e-9)
                xs = seg[mask, 0, 0, None] + delta[mask, 0, None] * ratio
                left[j] = min(left[j], float(xs.min()))
                right[j] = max(right[j], float(xs.max()))
        return top, h, left, right

    def scaled(self, k: float) -> "Box":
        # Keywords, not positions: fields have been added over time, and a
        # positional call silently shifted `op` into `fills` when one was.
        return Box(self.width * k, self.ascent * k, self.descent * k,
                   strokes=[s * k for s in self.strokes], missing=list(self.missing),
                   ph=[s * k for s in self.ph], fills=[s * k for s in self.fills],
                   op=self.op, rel=self.rel, tok=self.tok)


def _edge(b: Box, band: Tuple[float, float], right: bool) -> Optional[np.ndarray]:
    """Where a glyph's ink ends (or starts) within a band of heights."""
    pts = [p for p in (b.strokes + b.fills) if len(p)]
    if not pts:
        return None
    a = np.concatenate(pts)
    sel = a[(a[:, 1] > band[0]) & (a[:, 1] < band[1])]
    if len(sel) < 2:
        return None
    i = int(np.argmax(sel[:, 0])) if right else int(np.argmin(sel[:, 0]))
    return sel[i]


def hbox(boxes: Sequence[Box], gap: float = 0.0) -> Box:
    x, out, ph, fl, miss = 0.0, [], [], [], []
    asc = desc = 0.0
    for i, b in enumerate(boxes):
        if i:
            x += gap
        out += b.shifted(x, 0.0); ph += b.shifted_ph(x, 0.0); fl += b.shifted_fills(x, 0.0)
        miss += b.missing
        asc, desc = max(asc, b.ascent), max(desc, b.descent)
        x += b.width
    return Box(x, asc, desc, out, miss, ph, fills=fl)


def empty(width: float) -> Box:
    return Box(width, 0.0, 0.0)


def offset_outline(p: np.ndarray, d: float) -> np.ndarray:
    """Grow a closed outline outward by d (shrink if d < 0), vertex by vertex.

    Shrinking a filled pen-stroke outline shrinks its pen width with it: a
    superscript at 62% comes out drawn with a 62%-width pen, which no one does.
    Offsetting the outline back out restores the writer's real stroke width.
    """
    q = p[:-1] if len(p) > 3 and np.allclose(p[0], p[-1]) else p
    if len(q) < 3 or d == 0:
        return p
    q = q.astype(np.float64)
    area = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    e = np.roll(q, -1, axis=0) - q
    L = np.hypot(e[:, 0], e[:, 1]) + 1e-12
    en = np.stack([e[:, 1], -e[:, 0]], 1) / L[:, None]
    vn = en + np.roll(en, 1, axis=0)
    vn /= np.hypot(vn[:, 0], vn[:, 1])[:, None] + 1e-12
    # Miter: at a corner, moving d along the averaged normal lands only d*cos(a/2)
    # from each edge. Divide by that -- clamped, so a needle-sharp corner cannot spike.
    cos_half = np.clip(np.sum(vn * en, axis=1), 0.5, 1.0)
    out = q + vn * (d / cos_half)[:, None] * (1.0 if area > 0 else -1.0)
    return out.astype(np.float32)


def outline_pen_width(polys: Strokes) -> float:
    """Area/perimeter estimate of a thin filled stroke, including its counters."""
    area = sum(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                            - p[:, 1] * np.roll(p[:, 0], -1))) / 2 for p in polys)
    perimeter = sum(float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum()) for p in polys)
    return 2 * abs(area) / max(perimeter, 1e-8)


def offset_ink(polys: Strokes, distance: float) -> Strokes:
    """Offset filled ink, with the reverse offset on opposite-winding holes."""
    areas = [float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))) for p in polys]
    outer_sign = np.sign(areas[int(np.argmax(np.abs(areas)))])
    return [offset_outline(p, distance if np.sign(a) == outer_sign else -distance)
            for p, a in zip(polys, areas)]


def match_personal_function(polys: Strokes, name: str,
                            reference_height: Optional[float] = None,
                            reference_pen: Optional[float] = None) -> Strokes:
    """Keep captured whole-word shapes while matching ordinary personal ink."""
    pts = np.concatenate(polys)
    height = max(float(np.ptp(pts[:, 1])), .1)
    target = {'cos': .80, 'sin': .96, 'sec': .80, 'tan': 1.05,
              'cot': 1.05, 'ln': 1.06}.get(name, height)
    sy = min(1.5, max(.8, target / (reference_height or height)))
    sx = max(sy, min(sy * 1.35, .42 * len(name) / max(float(np.ptp(pts[:, 0])), .1)))
    scaled = [(p - [pts[:, 0].min(), pts[:, 1].max()]) * [sx, sy] for p in polys]
    # Opposite-winding counters shrink as ink grows. Growing every contour
    # outward would enlarge white holes and split thin stems instead.
    measured_pen = outline_pen_width(scaled)
    # One scale per label preserves differences between complete captures.
    # Match a broad session window while retaining each source's thick/thin
    # residual; this is an ink-width proxy, never recovered physical pressure.
    pen_target = float(np.clip(.105 + .35 * (measured_pen - (reference_pen or measured_pen)), .095, .118))
    delta = max(-.012, min(.025, (pen_target - measured_pen) / 2))
    out = offset_ink(scaled, delta)
    pts = np.concatenate(out)
    return [(p - [pts[:, 0].min(), pts[:, 1].max()]).astype(np.float32) for p in out]


def hand_line(x0: float, x1: float, y: float, rng: random.Random,
              wobble: float = 0.012) -> np.ndarray:
    """A drawn horizontal rule — fraction bars, radical overbars. Slightly
    uneven, because a ruler-straight line is the first thing that reads as fake."""
    n = max(6, int((x1 - x0) / 0.05))
    xs = np.linspace(x0, x1, n)
    phase = rng.uniform(0, math.tau)
    ys = y + wobble * np.sin(np.linspace(0, math.pi * rng.uniform(1.2, 2.2), n) + phase)
    ys += np.linspace(0, rng.uniform(-0.015, 0.015), n)   # a faint overall slant
    return np.stack([xs, ys], 1).astype(np.float32)


# ------------------------------------------------------------- ink sources ---
def estimate_slant(strokes: Strokes) -> Optional[float]:
    """Lean of the glyph's near-vertical strokes, in radians (+ = leaning right).

    Only segments within 30 degrees of vertical vote: the diagonals of x, k or v
    are the letter's shape, not the writer's slant. None when a glyph has too few
    upright strokes to say (o, s, e ...), and those are left alone.
    """
    num = den = tot = 0.0
    for st in strokes:
        if len(st) < 2:
            continue
        d = np.diff(st[:, :2].astype(np.float64), axis=0)
        L = np.hypot(d[:, 0], d[:, 1]); tot += L.sum()
        m = L > 0
        d, L = d[m], L[m]
        sgn = np.where(d[:, 1] < 0, -1.0, 1.0)           # orient every segment downward
        ang = np.arctan2(d[:, 0] * sgn, d[:, 1] * sgn)   # y-down: <0 means top-right lean
        near = np.abs(ang) < math.radians(30)
        num += float(np.sum(ang[near] * L[near])); den += float(np.sum(L[near]))
    if tot <= 0 or den < 0.2 * tot:
        return None
    return -num / den


TAIL_FLOOR = 0.30                    # em below the baseline: past here is the tail


def _advance(pts: np.ndarray) -> float:
    """How far the pen moves on, which is not the same as how far the ink reaches.

    His 'y' finishes with a long tail that swings out to the right and well below
    the line. Counting that as width pushes whatever comes next clear of the
    tail, and on a page of implicit differentiation every 'y' then sits in its
    own island -- 'x^{3} y + 2x y^{3}' came out spread across twice the room it
    needs. A hand does the opposite: the tail sweeps underneath the next symbol.
    So the width is measured from the body, and the tail is allowed to overhang.
    """
    body = pts[pts[:, 1] <= TAIL_FLOOR]
    if len(body) < 3:
        body = pts
    return max(float(body[:, 0].max()), 0.06)


class GlyphBank:
    """Your captured single glyphs, indexed by label.

    Each sample is normalised to its metric class so an 'a' you wrote large and a
    'k' you wrote small still sit on one baseline at consistent proportions.
    Repeated letters draw different samples where you have more than one.
    """

    def __init__(self, own_root: Optional[str] = None, seed: int = 0):
        self.rng = random.Random(seed)
        self.glyphs: Dict[str, List[Strokes]] = {}
        self.strays_removed = 0
        self.source = own_root or ""
        self._cursor: Dict[str, int] = {}
        self._bags: Dict[str, List[int]] = {}
        self._last: Dict[str, int] = {}
        self._compat_pen = None
        self._feature_cache = {}
        self.chunk_banks = []
        self.chunk_uses = {}
        self.variation = 1.0
        self.variation_failures = 0
        # "stroke": centre lines, inked by the pen model.
        # "outline": filled shapes with the writer's real pen width baked in
        #            (what an iPad PDF export contains) -- drawn exactly as-is.
        self.kind = "stroke"
        self.fallback: Optional["GlyphBank"] = None
        self.natural_mm: Optional[float] = None     # the writer's own cap height
        self.pen_mm: Optional[float] = None         # the writer's own pen width
        self.spacing: Optional[Dict[str, List[float]]] = None   # measured gaps, p25/p50/p75
        self.word_gap: Optional[List[float]] = None            # measured space between words
        # When set, only these labels come from this bank's own ink; everything else
        # goes to the fallback. Lets a writer keep their digits (which look like
        # them) while symbols and letters come from a cleaner, more legible hand.
        self.own_only: Optional[set] = None
        # Resize each own digit to one height, and sit dots on the line. A real hand
        # writes a 0 at three quarters of the height of its 9; next to neat letters
        # that reads as careless. The shapes stay the writer's own.
        self.even_size = False
        self.varier = None           # set by for_homework: rewrites each glyph's strokes
        self.carved: set = set()     # labels cut out of whole words (see carved_letters)
        # Reviewed intact mathematical words preserve the writer's own letter
        # rhythm. Separate banks retain real/synthetic provenance and pen widths.
        self.function_banks: List["GlyphBank"] = []
        self.sample_origin = "own"
        self.function_uses: Dict[str, int] = {}
        self.layout_profile: dict = {}
        if own_root is None:
            return
        for dp, dns, fns in os.walk(own_root):
            dns[:] = [d for d in dns if not d.startswith("._")]
            for fn in sorted(fns):
                if fn.endswith(".inkml") and not fn.startswith("._"):
                    lab, st = _read_inkml(os.path.join(dp, fn))
                    if lab is not None and st:
                        st, dropped = clean_strays(st)
                        self.strays_removed += len(dropped)
                        self.glyphs.setdefault(lab, []).append(st)

    @classmethod
    def default(cls, seed: int = 0) -> "GlyphBank":
        """The isolated independent generated inventory."""
        return cls.for_homework(seed=seed, style="generated")

    @classmethod
    def neat(cls, seed: int = 0, top_k: int = 2, clean_symbols: bool = True) -> "GlyphBank":
        """Compatibility spelling for the independent generated inventory."""
        return cls.for_homework(seed=seed, style="generated")

    @classmethod
    def from_npz(cls, path: str, seed: int = 0, top_k: Optional[int] = None) -> "GlyphBank":
        """Load a bank written by build_bank.py (MathWriting's most typical glyphs)."""
        z = np.load(path)
        b = cls(None, seed=seed)
        b.source = path
        if "kind" in z.files:
            b.kind = str(z["kind"])
        if "meta" in z.files:
            import json as _json
            m = _json.loads(str(z["meta"]))
            b.natural_mm, b.pen_mm = m.get("natural_cap_mm"), m.get("pen_mm")
            sp = m.get("spacing_em_p25_p50_p75")
            b.spacing = sp if sp else None
            b.word_gap = m.get("word_gap_em_p25_p50_p75")
        pts = z["points"].astype(np.float32)
        s_n = z["stroke_pt_n"]
        s_start = np.concatenate([[0], np.cumsum(s_n)[:-1]])
        scores = z["scores"] if "scores" in z.files else np.ones(len(z["labels"]))
        for lab, g0, gn, sc in zip(z["labels"], z["glyph_stroke_start"], z["glyph_stroke_n"], scores):
            st = [pts[s_start[i]:s_start[i] + s_n[i]] for i in range(g0, g0 + gn)]
            b.glyphs.setdefault(str(lab), []).append((float(sc), st))
        for lab in b.glyphs:
            ranked = sorted(b.glyphs[lab], key=lambda t: -t[0])
            b.glyphs[lab] = [st for _, st in (ranked[:top_k] if top_k else ranked)]
        return b

    def with_fallback(self, other: "GlyphBank") -> "GlyphBank":
        """Characters this bank lacks are borrowed from `other`. compose() reports
        every borrowed character, so a mixed page is never passed off as all yours."""
        self.fallback = other
        return self

    def key(self, tok: str) -> Optional[str]:
        """The label this bank stores `tok` under, or None (own glyphs only)."""
        k = tok if tok in self.glyphs else ALIASES.get(tok)
        if k not in self.glyphs:
            return None
        if self.own_only is not None and tok not in self.own_only and k not in self.own_only:
            return None
        return k

    def use_own_for(self, labels, even_size: bool = False) -> "GlyphBank":
        """Use this bank's own ink only for `labels`; the fallback writes the rest.
        even_size=True writes every own digit at one height (see __init__)."""
        self.own_only = set(labels)
        self.even_size = even_size
        return self

    def keep_typical(self, labels=None, frac: float = 0.5, min_keep: int = 3) -> "GlyphBank":
        """Keep only each label's most typical samples: those closest to the
        trimmed average of all of them. The outliers of a real hand are the ones
        that misread -- a '1' with a hook reads as '(', a long-tailed '9' as 'g'."""
        for lab in (labels if labels is not None else list(self.glyphs)):
            cands = self.glyphs.get(lab) or []
            if lab in LOOPED:
                # A 0 is read by its closed loop. Written quickly it is often left
                # open or spiralled in, and enlarged that reads as J, c or a slashed o.
                closed = [st for st in cands if _has_hole(st, self.kind.startswith("outline"))]
                cands = closed if len(closed) >= min_keep else cands
                self.glyphs[lab] = cands
            if len(cands) <= min_keep:
                continue
            imgs = np.stack([_glyph_image(st, filled=self.kind.startswith("outline"))
                             for st in cands])
            # Overlap with the average shape, both ways: a glyph that MISSES part
            # of it (an 'A' with no crossbar, which reads as a caret) scores low
            # even though every stroke it does have is in the right place.
            def score(m):
                inter = np.minimum(imgs, m).sum(1)
                return 2 * inter / (imgs.sum(1) + m.sum() + 1e-9)
            s = score(imgs.mean(0))
            core = np.argsort(-s)[:max(min_keep, len(cands) // 2)]
            s = score(imgs[core].mean(0))                # trimmed: outliers don't vote
            n = max(min_keep, int(math.ceil(frac * len(cands))))
            order = np.argsort(-s)[:n]
            # Only samples that agree with the best one: where a label has one
            # good form and one odd one, variety is not worth the odd one.
            self.glyphs[lab] = [cands[i] for i in order if s[i] >= 0.90 * s[order[0]]]
        return self

    @classmethod
    def for_homework(cls, seed: int = 0, variation: float = 1.0,
                     style: str = "generated") -> "GlyphBank":
        """One reviewed inventory, with no borrowing outside its own folder."""
        from hw_profiles import load_profile
        from hw_vary import Varier
        if not math.isfinite(variation) or not 0 <= variation <= 1.6:
            raise ValueError("variation must be between 0 and 1.6")
        profile = load_profile(style)
        bank = cls(None, seed=seed)
        bank.kind = "outline_true"
        bank.source = str(profile.directory)
        bank.profile_name = profile.name
        bank.profile_files = [str(record.path) for record in profile.banks]
        bank.sample_origins = {}
        bank.variation = float(variation)
        bank.natural_mm = profile.config["natural_cap_mm"]
        bank.pen_mm = profile.config["pen_mm"]
        bank.spacing = profile.config.get("spacing")
        bank.word_gap = profile.config.get("word_gap")
        bank.layout_profile = dict(profile.config.get("layout_profile", {}))
        bank.varier = Varier()
        bank.even_size = profile.name == "personal"
        for record in profile.banks:
            glyphs = record.load_glyphs()
            if record.role == "functions":
                words = cls(None, seed=seed)
                words.kind = "outline_true"
                words.glyphs = glyphs
                words.source = str(record.path)
                words.sample_origin = record.origin
                words.natural_mm, words.pen_mm = bank.natural_mm, bank.pen_mm
                words.variation = float(variation)
                words.varier = Varier()
                words.coherence_parent = bank
                if record.metadata.get('context_chunk_bank'):
                    bank.chunk_banks.append(words)
                else:
                    bank.function_banks.append(words)
                continue
            for label, samples in glyphs.items():
                if record.merge in ("base", "replace"):
                    bank.glyphs[label] = samples
                    bank.sample_origins[label] = [record.origin] * len(samples)
                else:
                    bank.glyphs.setdefault(label, []).extend(samples)
                    bank.sample_origins.setdefault(label, []).extend([record.origin] * len(samples))
            if "carved" in record.path.name:
                bank.carved |= set(glyphs)
                bank.carved.discard("i")
        if profile.name == "generated":
            # Independent print specimens have separate letters. Inventing
            # cursive joins would alter their intended writing style.
            bank.carved |= {k for k in bank.glyphs if len(k) == 1 and k.isalpha()}
        else:
            for words in bank.function_banks:
                for name, samples in words.glyphs.items():
                    heights = [float(np.ptp(np.concatenate(s)[:, 1])) for s in samples]
                    median_height = float(np.median(heights))
                    scale = {'cos': .8, 'sin': .96, 'ln': 1.06,
                             'sec': .8, 'tan': 1.05, 'cot': 1.05}.get(name, median_height) / median_height
                    median_pen = float(np.median([outline_pen_width(s) for s in samples])) * scale
                    words.glyphs[name] = [match_personal_function(s, name, median_height, median_pen) for s in samples]
            # Correct only strong source-size outliers in the synthetic
            # expansion. Original source banks and real local pen profiles stay.
            for label, samples in bank.glyphs.items():
                for i, (s, origin) in enumerate(zip(samples, bank.sample_origins[label])):
                    if origin == 'personal_derived_synthetic':
                        delta = float(np.clip((.102 - outline_pen_width(s)) / 2, -.012, .035))
                        samples[i] = offset_ink(s, delta)
            for words in bank.chunk_banks:
                words.glyphs = {label: [offset_ink(s, float(np.clip((.102 - outline_pen_width(s))/2, -.012, .035)))
                                       for s in samples] for label, samples in words.glyphs.items()}
        # Missing samples stay visible and are reported. There is deliberately
        # no public, personal, generated, or filesystem-search fallback.
        return bank

    def getstate(self) -> dict:
        """Cheap random-state snapshot for speculative layout, excluding ink caches."""
        return {"rng": self.rng.getstate(), "cursor": self._cursor.copy(),
                "bags": {k: list(v) for k, v in self._bags.items()},
                "last": self._last.copy(), "failures": self.variation_failures,
                "compat_pen": self._compat_pen,
                "functions": [b.getstate() for b in self.function_banks],
                "chunks": [b.getstate() for b in self.chunk_banks],
                "chunk_uses": self.chunk_uses.copy(),
                "function_uses": self.function_uses.copy(),
                "fallback": self.fallback.getstate() if self.fallback else None}

    def setstate(self, state: dict) -> None:
        self.rng.setstate(state["rng"])
        self._cursor = state["cursor"].copy()
        self._bags = {k: list(v) for k, v in state["bags"].items()}
        self._last = state["last"].copy()
        self.variation_failures = state["failures"]
        self._compat_pen = state.get('compat_pen')
        self.chunk_uses = state.get('chunk_uses', {}).copy()
        self.function_uses = state.get("function_uses", {}).copy()
        for bank, snapshot in zip(self.function_banks, state.get("functions", [])):
            bank.setstate(snapshot)
        for bank, snapshot in zip(self.chunk_banks, state.get('chunks', [])):
            bank.setstate(snapshot)
        if self.fallback is not None and state["fallback"] is not None:
            self.fallback.setstate(state["fallback"])

    def _sample_index(self, key: str, count: int) -> int:
        """Shuffle real samples without a fixed repeated cycle or boundary repeats."""
        if self.variation == 0:
            return 0
        bag = self._bags.get(key)
        if not bag:
            bag = list(range(count))
            self.rng.shuffle(bag)
            if count > 1 and bag[-1] == self._last.get(key):
                bag[0], bag[-1] = bag[-1], bag[0]
            self._bags[key] = bag
        parent = getattr(self, 'coherence_parent', self)
        if key in self.glyphs and getattr(parent, 'profile_name', None) == 'personal' and len(bag) > 1:
            if key not in self._feature_cache:
                self._feature_cache[key] = [max(.025, outline_pen_width(s)) for s in self.glyphs[key]]
            pens = self._feature_cache[key]
            target = parent._compat_pen or float(np.median(pens))
            eligible = [j for j, index in enumerate(bag) if index != self._last.get(key)] or list(range(len(bag)))
            # Neighbor compatibility ranks valid exemplars; a small stochastic
            # residual avoids a fixed sequence. Every approved bag item remains
            # eligible, but abrupt pen changes are postponed when alternatives fit.
            costs = [abs(math.log(pens[bag[j]] / target)) + self.rng.uniform(0, .22) for j in eligible]
            i = bag.pop(eligible[int(np.argmin(costs))])
            parent._compat_pen = .75 * target + .25 * pens[i]
        else:
            i = bag.pop()
        self._last[key] = i
        self._cursor[key] = i
        return i

    def carved_letters(self, path: str) -> set:
        """Replace single letters with the ones cut out of this writer's own words.

        A letter written on its own is not the letter they write inside a word --
        their isolated 't' has no crossbar, so 'part' came out 'parl' -- and there
        is only ever one of it, so every instance on a page is the same picture.
        The carved ones are real writing and there are several of each, which is
        their own variation rather than a warp standing in for it. See
        own_handwriting/harvest_letters.py. Returns the labels it replaced.
        """
        if not os.path.exists(path):
            return set()
        try:
            z = np.load(path, allow_pickle=True)
            s_n = z["stroke_pt_n"]
            start = np.concatenate([[0], np.cumsum(s_n)[:-1]])
            pts = z["points"].astype(np.float32)
            got = {}
            for lab, g0, gn in zip(z["labels"], z["glyph_stroke_start"], z["glyph_stroke_n"]):
                got.setdefault(str(lab), []).append(
                    [pts[start[i]:start[i] + s_n[i]] for i in range(g0, g0 + gn)])
        except Exception:
            return set()
        # Whole words stay as they were written; only single letters are replaced.
        done = set()
        for lab, samples in got.items():
            if len(lab) == 1 and samples:
                self.glyphs[lab] = samples
                done.add(lab)
        self.carved |= done
        return done

    def _restroke(self, placed: Strokes, label: str, index: int) -> Strokes:
        """Rewrite the glyph's own strokes: see hw_vary.

        Skipped silently if the pen path cannot be recovered -- a glyph that
        cannot be skeletonised still gets the ordinary variation below."""
        if self.varier is None or self.variation == 0:
            return placed
        try:
            # A word has more strokes than a letter and so more places to differ;
            # it also repeats on a page more often, where sameness shows most.
            strength = (1.10 if len(label) > 1 else 1.0) * self.variation
            if len(label) == 1 and label.isdigit():
                strength *= .25
            elif label == 'd':
                strength *= .4
            return self.varier.variant(placed, self.rng, key=(label, index),
                                       strength=strength)
        except Exception:
            self.variation_failures += 1
            return placed

    def _vary(self, placed: Strokes) -> Strokes:
        """A small, fresh distortion each time a glyph is used.

        Most letters here exist as a single sample, so without this every 'e' on
        the page is the same 'e' -- the one thing that reads as printed rather
        than written, however good the shape is. The amounts are the size of the
        difference between two of anyone's own letters: a degree of lean, a
        couple of per cent of size, and a slow waver along the stroke.
        """
        rng = self.rng
        v = self.variation
        if v == 0:
            return placed
        th = math.radians(max(-2.4, min(2.4, rng.gauss(0, 0.8))) * v)
        sh = max(-0.035, min(0.035, rng.gauss(0, 0.012))) * v
        kx, ky = 1 + v * rng.uniform(-0.025, 0.025), 1 + v * rng.uniform(-0.02, 0.02)
        allp = np.concatenate(placed)
        cx = float((allp[:, 0].min() + allp[:, 0].max()) / 2)
        # Structural restroking already changes the outline. Stacking the old
        # high-frequency wobble on top fattens corners and closes tiny counters.
        amp = (0.0 if self.varier is not None else 0.005) * v
        fx, fy = rng.uniform(1.1, 2.0), rng.uniform(1.1, 2.0)
        px, py = rng.uniform(0, math.tau), rng.uniform(0, math.tau)
        w = max(float(allp[:, 0].max() - allp[:, 0].min()), 0.2)
        h = max(float(allp[:, 1].max() - allp[:, 1].min()), 0.2)
        out = []
        for a in placed:
            x, y = (a[:, 0] - cx) * kx, a[:, 1] * ky          # about the baseline centre
            x = x - y * sh
            xr = x * math.cos(th) - y * math.sin(th)
            yr = x * math.sin(th) + y * math.cos(th)
            xr = xr + amp * np.sin(py + fy * math.tau * (a[:, 1] / h))
            yr = yr + amp * np.sin(px + fx * math.tau * ((a[:, 0] - cx) / w))
            out.append(np.stack([xr + cx, yr], 1).astype(np.float32))
        x0 = min(float(a[:, 0].min()) for a in out)
        return [a - np.array([x0, 0], np.float32) for a in out]

    def _even(self, placed: Strokes, tok: str) -> Strokes:
        """Own outline ink resized to a standard digit height, pen width kept."""
        allp = np.concatenate(placed)
        top, bot = float(allp[:, 1].min()), float(allp[:, 1].max())
        pen = (self.pen_mm / self.natural_mm) if self.pen_mm and self.natural_mm else 0.0
        if tok in (".", ","):
            # Dots floated a fifth of a letter above the line on the writer's pages
            # (a decimal point written mid-air); here they rest on it.
            lift = bot - (0.0 if tok == "." else 0.12)
            return [a - np.array([0.0, lift], np.float32) for a in placed]
        if not (len(tok) == 1 and tok.isdigit()):
            return placed
        # Measured ABOVE the baseline only: this writer's 9 drops a long tail, and
        # scaling its whole height to one digit left the loop half size.
        if tok != '9':
            placed = [a - np.array([0., bot], np.float32) for a in placed]
            top -= bot
        centre_h = max(-top - pen / 2, 0.2)
        k = DIGIT_H * (1 + self.variation * self.rng.uniform(-0.008, 0.008)) / centre_h
        # Within reason: blown up further, the overlap where a loop closes opens
        # up or spikes. Balanced mode uses a reference 0 because the user's
        # small closed zeros cannot reach full height within this safe limit.
        k = min(max(k, 0.6), 1.85 if tok == '0' else 1.45)
        d = (1 - k) * pen / 2                         # keep the pen width, not scale it
        out = offset_ink([(a * k).astype(np.float32) for a in placed], d)
        allp = np.concatenate(out)
        # Only sideways: scaling about the writer's own baseline already puts every
        # digit's top on one line and leaves a 9's tail hanging below it.
        shift = np.array([-float(allp[:, 0].min()),
                          -float(allp[:, 1].max()) if tok != '9' else 0.0], np.float32)
        return [a + shift for a in out]

    def source_of(self, tok: str) -> Optional[str]:
        """'own' | 'fallback' | None -- where `tok` would come from."""
        if self.key(tok) is not None:
            return "own"
        if self.fallback is not None and tok in self.fallback:
            return "fallback"
        return None

    def __contains__(self, tok: str) -> bool:
        return self.source_of(tok) is not None

    def labels(self):
        return sorted(self.glyphs)

    def word_box(self, word: str) -> Optional[Box]:
        """This writer's own ink for a whole word, when they wrote that word.

        They join their letters, so a word they actually wrote is the only
        sample of it that looks like them; assembled letter by letter it reads
        as someone printing. Words they never wrote fall back to letters."""
        if len(word) < 2 or self.key(word) is None:
            return None
        return self.box(word)

    def function_box(self, name: str) -> Optional[Box]:
        """Reviewed intact function word, with its original internal spacing."""
        available = [b for b in self.function_banks if b.key(name) is not None]
        if available:
            # Authentic words remain the primary hand. Reviewed derived words
            # provide occasional alternate captures, rather than silently
            # replacing the whole function alphabet with a second font.
            selected = 1 if len(available) > 1 and self.variation > 0 and self.rng.random() < .25 else 0
            bank = available[selected]
            box = bank.box(name)
            key = bank.sample_origin + ":" + name
            self.function_uses[key] = self.function_uses.get(key, 0) + 1
            return box
        return self.word_box(name)

    def chunk_box(self, text: str) -> Optional[Box]:
        """A reviewed differential or decimal, kept as one coherent specimen."""
        for bank in self.chunk_banks:
            if bank.key(text) is not None:
                box = bank.box(text)
                box.tok = text
                key = bank.sample_origin + ':' + text
                self.chunk_uses[key] = self.chunk_uses.get(key, 0) + 1
                return box
        return None

    def pick(self, tok: str) -> Optional[Strokes]:
        """One sample for `tok`, rotating so a repeated glyph varies."""
        k = self.key(tok)
        cands = self.glyphs.get(k) if k else None
        if not cands:
            return self.fallback.pick(tok) if self.fallback is not None else None
        i = self._sample_index(k, len(cands))
        return cands[i]

    def box(self, tok: str) -> Optional[Box]:
        k = self.key(tok)
        cands = self.glyphs.get(k) if k else None
        if not cands:
            return self.fallback.box(tok) if self.fallback is not None else None
        tok = k if k in OPERATOR or k.startswith("\\") else tok
        i = self._sample_index(k, len(cands))
        st = cands[i]
        if self.kind == "outline_true":
            # Already in cap-heights, relative to the glyph's baseline, at the size
            # the writer wrote it. No resizing (it would resize the baked-in pen
            # stroke too) and no re-slanting (it is the writer's own lean).
            placed = [a.astype(np.float32) for a in st]
            placed = self._restroke(placed, k, i)
            if self.even_size:
                placed = self._even(placed, tok)
            # Two stages, and the order matters. First the letter is written again
            # -- its strokes bowed and carried differently, which is what stops a
            # repeated word being the same picture twice. Then the whole thing is
            # sized and leaned, which is what a hand does on top of that.
            placed = self._vary(placed)
            allp = np.concatenate(placed)
            return Box(_advance(allp), max(0.0, -float(allp[:, 1].min())),
                       max(0.0, float(allp[:, 1].max())), [], op=(tok in OPERATOR),
                       rel=(tok in RELATION), fills=placed, tok=tok)
        pts = np.concatenate(st)
        xmin, ymin = pts.min(0)
        xmax, ymax = pts.max(0)
        top, bottom = metric(tok)
        h = max(ymax - ymin, 1e-6)
        w_raw = max(xmax - xmin, 1e-6)
        if tok in OPERATOR or tok in ARROWS:
            # Sized by the longest side and centred on the math axis. A fixed height
            # would stretch a flat '=' into a long dash; a fixed width crushed arrows.
            target = ARROW_LEN if tok in ARROWS else OPERATOR_SIZE
            k = target / max(w_raw, h)
            y0 = MATH_AXIS - (h * k) / 2
            kx = max(k, REL_MIN_W / w_raw) if tok in NARROW_REL else k
        else:
            k = (bottom - top) / h
            y0 = top
            kx = k
        placed = [np.stack([(s[:, 0] - xmin) * kx, (s[:, 1] - ymin) * k + y0], 1)
                  .astype(np.float32) for s in st]
        # One hand, not thirty: shear every glyph to the same lean. Mixing writers
        # reads as a ransom note mostly because each letter leans its own way.
        sl = estimate_slant(placed) if tok not in OPERATOR else None
        if sl is not None and abs(sl) < math.radians(35):
            shear = math.tan(TARGET_SLANT) - math.tan(sl)
            shear = max(-0.35, min(0.35, shear))
            placed = [np.stack([a[:, 0] - a[:, 1] * shear, a[:, 1]], 1).astype(np.float32)
                      for a in placed]
            x0 = min(float(a[:, 0].min()) for a in placed)
            placed = [a - np.array([x0, 0], np.float32) for a in placed]
            w_now = max(float(a[:, 0].max()) for a in placed)
        else:
            w_now = None
        w = (xmax - xmin) * kx if w_now is None else w_now
        ptsn = np.concatenate(placed)
        asc_, desc_ = max(0.0, -ptsn[:, 1].min()), max(0.0, ptsn[:, 1].max())
        if self.kind == "outline":
            return Box(max(w, 0.06), asc_, desc_, [], op=(tok in OPERATOR),
                       rel=(tok in RELATION), fills=placed, tok=tok)
        return Box(max(w, 0.06), asc_, desc_, placed, op=(tok in OPERATOR),
                   rel=(tok in RELATION), tok=tok)


def _glyph_image(st: Strokes, filled: bool, n: int = 24, blur: bool = True) -> np.ndarray:
    """A glyph as a small, blurred, flattened image, scaled to fit with its
    proportions kept -- enough to compare shapes, nothing more."""
    pts = np.concatenate(st).astype(np.float64)
    mn = pts.min(0)
    s = (n - 3) / max(float(np.ptp(pts, 0).max()), 1e-6)
    off = (n - 1 - np.ptp(pts, 0) * s) / 2
    img = np.zeros((n, n))
    if filled:
        # Crossing-number test of every pixel centre against every outline.
        # Inner contours have opposite winding. Unioning each contour would
        # paint a traced loop's hole black and make quality checks reject it.
        winding = np.zeros((n,n), dtype=np.int16)
        yy, xx = np.mgrid[0:n, 0:n] + 0.5
        for q in st:
            if len(q) < 3:
                continue
            v = (q.astype(np.float64) - mn) * s + off
            a, b = v, np.roll(v, -1, axis=0)
            inside = np.zeros((n, n), bool)
            for (x1, y1), (x2, y2) in zip(a, b):
                if y1 == y2:
                    continue
                cross = ((y1 > yy) != (y2 > yy)) & (xx < (x2 - x1) * (yy - y1) / (y2 - y1) + x1)
                inside ^= cross
            area = np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))
            winding += inside.astype(np.int16) * (1 if area >= 0 else -1)
        img = (winding != 0).astype(float)
    else:
        for q in st:
            v = (q.astype(np.float64) - mn) * s + off
            for a, b in zip(v[:-1], v[1:]) if len(v) > 1 else [(v[0], v[0])]:
                for t in np.linspace(0, 1, 8):
                    x, y = (a + (b - a) * t).astype(int)
                    img[min(max(y, 0), n - 1), min(max(x, 0), n - 1)] = 1
    if blur:
        p = np.pad(img, 1)
        img = sum(p[i:i + n, j:j + n] for i in range(3) for j in range(3)) / 9
    return img.ravel()


class _Smooth(list):
    """A curve's control points. The hand's wobble moves these, and the stroke
    is then drawn smoothly through them; jittering every point of a finely
    sampled curve would draw a tremor instead."""


def _catmull(p: np.ndarray, step: float) -> np.ndarray:
    q = np.vstack([p[:1], p, p[-1:]])
    out = []
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1], q[i], q[i + 1], q[i + 2]
        n = max(4, int(np.hypot(*(p2 - p1)) / step))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.concatenate(out + [p[-1:]])


LOOPED = set("0689")                  # digits whose closed loop is what you read


def _has_hole(st: Strokes, filled: bool, n: int = 32) -> bool:
    """Whether the glyph encloses paper: background the page edge cannot reach."""
    ink = _glyph_image(st, filled, n=n, blur=False).reshape(n, n) > 0
    reach = np.zeros((n, n), bool)
    reach[0, :] = reach[-1, :] = reach[:, 0] = reach[:, -1] = True
    reach &= ~ink
    while True:
        p = np.pad(reach, 1)
        grown = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~ink
        if (grown == reach).all():
            break
        reach = grown
    # A small loop still counts: this writer's 6 and 9 enclose barely 2% of their
    # box, and at 3% every one of them was thrown away.
    return int((~ink & ~reach).sum()) >= 0.012 * n * n


def _tilde(x0: float, x1: float, y: float, amp: float = 0.055) -> _Smooth:
    q = (x1 - x0) / 4
    return _Smooth([(x0, y + amp * 0.3), (x0 + q, y - amp), (x0 + 2 * q, y),
                    (x0 + 3 * q, y + amp), (x1, y - amp * 0.3)])


def _clean_shapes() -> Dict[str, List[List[Tuple[float, float]]]]:
    """Centre lines in em, y-down, baseline 0, centred on the math axis. Each is
    drawn in the order and direction a hand draws it (bars left to right, the
    chevron of '>' in one stroke, an arrowhead as one stroke)."""
    # Sized to the writer's own: their '=' is 0.65 em wide, '+' and 'x' 0.8-1.0 em.
    A, W, G = MATH_AXIS, 0.62, 0.15          # axis, '=' width, half the '=' gap
    C, H = 0.50, 0.25                         # chevron width and half-height
    L, LL, D = 1.10, 1.50, 0.10               # arrow, long arrow, half double-shaft gap
    P = 0.64                                  # width of + - \div \pm
    bar = lambda x0, x1, y: [(x0, y), (x1, y)]
    dot = lambda x, y: [(x, y)]
    head_r = lambda x, y, s=0.19, h=0.15: [(x - s, y - h), (x, y), (x - s, y + h)]
    head_l = lambda x, y, s=0.19, h=0.15: [(x + s, y - h), (x, y), (x + s, y + h)]
    S: Dict[str, List[List[Tuple[float, float]]]] = {}
    S["="] = [bar(0, W, A - G), bar(0, W, A + G)]
    S["-"] = [bar(0, P, A)]
    S["+"] = [[(P / 2, A - P / 2), (P / 2, A + P / 2)], bar(0, P, A)]
    S[r"\times"] = [[(0, A - 0.25), (0.50, A + 0.25)], [(0.50, A - 0.25), (0, A + 0.25)]]
    S[r"\div"] = [bar(0, P, A), dot(P / 2, A - 0.21), dot(P / 2, A + 0.21)]
    S[r"\pm"] = [[(P / 2, A - 0.40), (P / 2, A + 0.10)], bar(0, P, A - 0.15),
                 bar(0, P, A + 0.30)]
    S[r"\mp"] = [bar(0, P, A - 0.30), [(P / 2, A - 0.10), (P / 2, A + 0.40)],
                 bar(0, P, A + 0.15)]
    S[r"\cdot"] = [dot(0.03, A)]
    S["<"] = [[(C, A - H), (0, A), (C, A + H)]]
    S[">"] = [[(0, A - H), (C, A), (0, A + H)]]
    S[r"\le"] = [[(C, A - 0.37), (0, A - 0.14), (C, A + 0.09)], bar(0, C, A + 0.29)]
    S[r"\ge"] = [[(0, A - 0.37), (C, A - 0.14), (0, A + 0.09)], bar(0, C, A + 0.29)]
    S[r"\ne"] = S["="] + [[(0.42, A - 0.35), (0.20, A + 0.35)]]
    S[r"\approx"] = [_tilde(0, W, A - 0.12, 0.065), _tilde(0, W, A + 0.12, 0.065)]
    S[r"\sim"] = [_tilde(0, W, A, 0.065)]
    S[r"\equiv"] = [bar(0, W, A - 0.19), bar(0, W, A), bar(0, W, A + 0.19)]
    S[r"\rightarrow"] = [bar(0, L, A), head_r(L, A)]
    S[r"\leftarrow"] = [bar(0, L, A), head_l(0, A)]
    S[r"\leftrightarrow"] = [bar(0, L, A), head_l(0, A), head_r(L, A)]
    S[r"\longrightarrow"] = [bar(0, LL, A), head_r(LL, A)]
    S[r"\longleftarrow"] = [bar(0, LL, A), head_l(0, A)]
    S[r"\mapsto"] = [[(0, A - 0.12), (0, A + 0.12)], bar(0, L, A), head_r(L, A)]
    S[r"\Rightarrow"] = [bar(0, L - 0.08, A - D), bar(0, L - 0.08, A + D),
                         head_r(L, A, 0.24, 0.27)]
    S[r"\Leftarrow"] = [bar(0.08, L, A - D), bar(0.08, L, A + D), head_l(0, A, 0.24, 0.27)]
    S[r"\Leftrightarrow"] = [bar(0.08, L - 0.08, A - D), bar(0.08, L - 0.08, A + D),
                             head_l(0, A, 0.24, 0.27), head_r(L, A, 0.24, 0.27)]
    S[r"\implies"] = [bar(0, LL - 0.08, A - D), bar(0, LL - 0.08, A + D),
                      head_r(LL, A, 0.24, 0.27)]
    S[r"\iff"] = [bar(0.08, LL - 0.08, A - D), bar(0.08, LL - 0.08, A + D),
                  head_l(0, A, 0.24, 0.27), head_r(LL, A, 0.24, 0.27)]
    # Two letters as well. The crowd's alpha is a flat fish that reads as
    # '\propto'; this one has a round loop and tails crossing clear of it.
    # Their mu was a stub; this one has a clear descender and bowl.
    S[r"\alpha"] = [_Smooth([(0.62, -0.57), (0.45, -0.31), (0.30, -0.06), (0.16, -0.01),
                              (0.03, -0.15), (0.05, -0.42), (0.20, -0.57), (0.34, -0.50),
                              (0.45, -0.28), (0.54, -0.07), (0.64, 0.0)])]
    S[r"\mu"] = [[(0.07, -0.57), (0.03, 0.30)],
                 _Smooth([(0.05, -0.20), (0.12, -0.04), (0.26, 0.0), (0.40, -0.10),
                          (0.47, -0.30), (0.48, -0.57)]),
                 _Smooth([(0.48, -0.57), (0.49, -0.20), (0.52, -0.03), (0.60, 0.0)])]
    # The crowd's Delta, sheared to the common lean, read as a right triangle.
    S[r"\Delta"] = [[(0.02, 0.0), (0.37, -1.0), (0.72, 0.0), (0.0, 0.0)]]
    # The two most typical public 's' both have a sharp top corner and read as '5'
    # -- fatal in 'm s^{-1}'. This one is round at both turns.
    # A full stop / decimal point: a short dab, round at the writer's pen width.
    # Theirs were often flicks, which read as '-' in 7.66 and after a sentence.
    S["."] = [[(0.03, -0.08), (0.09, -0.05)]]
    # A 0 at full digit height, closed with a small overlap at the top, as written.
    S["0"] = [_Smooth([(0.30, -1.0), (0.11, -0.90), (0.03, -0.55), (0.08, -0.15),
                       (0.26, 0.0), (0.45, -0.12), (0.53, -0.50), (0.47, -0.88),
                       (0.30, -1.0), (0.19, -0.95)])]
    S["s"] = [_Smooth([(0.40, -0.50), (0.26, -0.58), (0.10, -0.54), (0.06, -0.42),
                       (0.20, -0.31), (0.36, -0.22), (0.39, -0.09), (0.25, 0.0),
                       (0.08, -0.02), (0.0, -0.08)])]
    return S


CLEAN_LETTERS = {r"\alpha", r"\mu", r"\Delta", "s", ".", "0"}   # not operators


class CleanSymbols(GlyphBank):
    """Operators, relations and arrows drawn from clean geometry, then roughened
    the way a hand roughens them: corners overshoot, bars bow and tilt a little,
    and the pen slows into every corner.

    These are the glyphs whose meaning lives in their proportions -- two bars the
    width of an '=' make a '\\ne' a '\\ne' -- and crowd-sourced samples get those
    wrong often enough to be unreadable ('\\ne' as a dagger, '\\ge' as a colon, an
    arrow as a dash with a dot). Everything else goes to the fallback.
    """

    SHAPES = _clean_shapes()

    def __init__(self, seed: int = 0):
        super().__init__(None, seed=seed)
        self.kind = "stroke"
        self.source = "constructed"
        # key() looks labels up here; the shapes are generated fresh on each use.
        self.glyphs = {k: [] for k in self.SHAPES}

    def _instance(self, k: str) -> Strokes:
        rng = self.rng
        if self.variation == 0:
            return [(_catmull(np.asarray(p, float), 0.025) if isinstance(p, _Smooth)
                     else np.asarray(p, np.float32)) for p in self.SHAPES[k]]
        strokes = [self._hand(p, rng) for p in self.SHAPES[k]]
        # The whole glyph: a little bigger or smaller, turned a degree or two, and
        # leaning with the rest of the hand (about the axis, so it stays centred).
        sx, sy = 1 + rng.gauss(0, 0.035), 1 + rng.gauss(0, 0.035)
        th = math.radians(rng.gauss(0, 1.2))
        shear = math.tan(TARGET_SLANT) * (1.0 if k in CLEAN_LETTERS else 0.6)
        cx = float(np.concatenate(strokes)[:, 0].mean())
        pivot = 0.0 if k in CLEAN_LETTERS else MATH_AXIS   # letters keep their baseline
        out = []
        for s in strokes:
            x, y = (s[:, 0] - cx) * sx, (s[:, 1] - pivot) * sy
            x, y = x * math.cos(th) - y * math.sin(th), x * math.sin(th) + y * math.cos(th)
            x = x - y * shear
            out.append(np.stack([x, y + pivot], 1))
        x0 = min(float(s[:, 0].min()) for s in out)
        return [(s - np.array([x0, 0.0])).astype(np.float32) for s in out]

    @staticmethod
    def _hand(poly, rng: random.Random, step: float = 0.025) -> np.ndarray:
        smooth = isinstance(poly, _Smooth)
        p = np.asarray(poly, np.float64)
        if len(p) == 1:                                # a dot: a very short dab
            a = rng.uniform(0, math.tau)
            return np.array([p[0], p[0] + 0.018 * np.array([math.cos(a), math.sin(a)])])
        p = p + np.array([[rng.gauss(0, 0.012 if not smooth else 0.008),
                           rng.gauss(0, 0.012 if not smooth else 0.008)] for _ in p])
        if smooth:
            q = _catmull(p, step)
        else:
            seg = []
            for a, b in zip(p[:-1], p[1:]):
                n = max(3, int(np.hypot(*(b - a)) / step))
                # Eased: points bunch at both ends, so the pen model (which reads
                # point spacing as speed) inks corners and ends a touch heavier.
                u = (1 - np.cos(np.pi * np.linspace(0, 1, n, endpoint=False))) / 2
                seg.append(a + (b - a) * u[:, None])
            q = np.concatenate(seg + [p[-1:]])
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        t = arc / max(arc[-1], 1e-9)
        d = q[-1] - q[0]
        nrm = (np.array([-d[1], d[0]]) / np.hypot(*d)) if np.hypot(*d) > 1e-6 else np.array([0.0, 1.0])
        bow = rng.gauss(0, 0.010) * 4 * t * (1 - t)
        wob = 0.004 * np.sin(rng.uniform(0, math.tau) + rng.uniform(1.0, 2.2) * math.tau * t)
        return q + nrm * (bow + wob)[:, None]

    def box(self, tok: str) -> Optional[Box]:
        k = self.key(tok)
        if k is None:
            return self.fallback.box(tok) if self.fallback is not None else None
        st = self._instance(k)
        pts = np.concatenate(st)
        return Box(max(float(pts[:, 0].max()), 0.06), max(0.0, -float(pts[:, 1].min())),
                   max(0.0, float(pts[:, 1].max())), st, op=k not in CLEAN_LETTERS,
                   rel=(k in RELATION or tok in RELATION or k in ARROWS), tok=k)

    def pick(self, tok: str) -> Optional[Strokes]:
        k = self.key(tok)
        if k is None:
            return self.fallback.pick(tok) if self.fallback is not None else None
        return self._instance(k)




def clean_strays(strokes: Strokes, small_frac: float = 0.25, side_frac: float = 0.6,
                 far_frac: float = 3.5, min_pts: int = 4) -> Tuple[Strokes, List[int]]:
    """Drop stray marks: a pen touching the glass for an instant beside a glyph.

    A stray is invisible when drawn, but it inflates the bounding box (a single
    point 240 px from an 'x' made the box 10x too wide), which shrinks the glyph
    and opens a gap beside it.

    A mark is dropped only if it is SMALL and either
      * off to the SIDE of the glyph -- horizontally outside the body by more
        than side_frac of the glyph's size, or
      * absurdly far in any direction (more than far_frac x the glyph's size).

    Dots are why it is shaped like this. The dot of an i or j, the dot under !
    and ?, the dots of a division sign and a semicolon all sit ABOVE or BELOW the
    glyph, inside its width. A first version measured plain distance instead and
    removed the dot from 55% of i's and 68% of semicolons in MathWriting. The
    pen taps actually seen in captured data were all off to the side.
    """
    if len(strokes) <= 1:
        return list(strokes), []
    body = [i for i, st in enumerate(strokes) if len(st) >= min_pts]
    if not body:
        return list(strokes), []          # all tiny, e.g. ':' -- nothing to measure against
    B = np.concatenate([strokes[i] for i in body])[:, :2]
    lo, hi = B.min(0), B.max(0)
    size = max(float(np.max(hi - lo)), 1e-6)
    keep, dropped = [], []
    for i, st in enumerate(strokes):
        if i in body:
            keep.append(i); continue
        ext = float(max(np.ptp(st[:, 0]), np.ptp(st[:, 1]))) if len(st) > 1 else 0.0
        c = st[:, :2].mean(0)
        side = max(0.0, lo[0] - c[0], c[0] - hi[0])            # horizontal overhang
        dist = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi))))
        stray = ext < small_frac * size and (side > side_frac * size or dist > far_frac * size)
        (dropped if stray else keep).append(i)
    return [strokes[i] for i in keep], dropped


def _read_inkml(path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None, []
    ln = lambda t: t.rsplit("}", 1)[-1]
    lab = next(((e.text or "").strip() for e in list(root)
                if ln(e.tag) == "annotation" and e.get("type") == "label"), None)
    st = []
    for tr in root.iter():
        if ln(tr.tag) == "trace":
            pts = [[float(v) for v in c.split()[:2]] for c in (tr.text or "").split(",") if c.strip()]
            if pts:
                st.append(np.asarray(pts, dtype=np.float32))
    return lab, st


# ------------------------------------------------------------------ layout ---
# LaTeX spacing commands: widths in em, as TeX sets them. These are gaps, not glyphs --
# looking them up as symbols drew a red "missing" box where \quad should be space.
SPACING_CMDS = {r"\quad": 1.0, r"\qquad": 2.0, r"\,": 0.17, r"\:": 0.22, r"\;": 0.28,
                r"\!": -0.17, "\\ ": 0.42, r"\enspace": 0.5}
# Wrappers whose contents are simply written out: units are usually \text{cm}.
TEXT_WRAPPERS = {r"\text", r"\mathrm", r"\textrm", r"\mathit", r"\mathbf", r"\textbf",
                 r"\operatorname", r"\mbox"}


class Typesetter:
    """label -> Box, over a GlyphBank.

    Handles the LaTeX a homework answer actually uses: runs of symbols, ^ and _,
    \\frac, \\sqrt, and spaces. A glyph you have not written becomes a visible
    placeholder and is listed in Box.missing — never silently dropped or swapped
    for someone else's handwriting.
    """

    SCRIPT = 0.62                    # size of a super/subscript relative to its base
    GAP = 0.10                       # space between glyphs, in em
    MIN_MATH_INK_GAP = 1.25          # pen-widths between juxtaposed handwriting glyphs
    # Either side of an operator. Relations (= < \le) get more room than binary
    # operators (+ -), as in typeset maths. These are in CAP-HEIGHT ems, which are
    # ~0.7 of a font's em, so they look larger than TeX's 4/18 and 5/18 em.
    GAP_BIN = 0.24
    GAP_REL = 0.34
    SPACE = 0.42                     # width of a typed space
    # This writer joins their letters, so letters assembled into a word they never
    # wrote should at least stand close together rather than read as separate marks.
    GAP_LETTER = 0.08                # between letters of a word, with measured spacing
    WORD_SPACE = 0.70                # cap-height em; distinct from letter gaps
    SPREAD = 0.35                    # share of the measured gap spread that is used

    def __init__(self, bank: GlyphBank, seed: int = 0, jitter: float = 1.0):
        self.bank = bank
        self.rng = random.Random(seed)
        self.jitter = jitter * getattr(bank, "variation", 1.0)
        self.FUNC_GAP = getattr(bank, "layout_profile", {}).get("function_argument_gap_em", FUNC_GAP)
        self.text_depth = 0          # inside \text{...}: prose, not maths
        self._used: Dict[str, int] = {}
        self._seen: Dict[str, int] = {}       # how often each word has been written

    # -- public
    def set(self, label: str) -> Box:
        if not isinstance(label, str):
            raise ValueError("A written line must be text")
        self.toks, self.i = tokens(label), 0
        # Reject malformed structure before any ink is emitted. Missing glyphs
        # remain visible placeholders, but unmatched braces cannot change maths.
        depth = 0
        for t in self.toks:
            if t == "{": depth += 1
            elif t == "}": depth -= 1
            if depth < 0:
                raise ValueError("Unmatched closing brace in line")
        if depth:
            raise ValueError("Unclosed brace in line")
        return self._seq(stop=None)

    # -- recursive descent over the token stream
    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _next(self):
        t = self._peek(); self.i += 1; return t

    def _group(self) -> Box:
        while self._peek() == " ":
            self.i += 1
        if self._peek() == "{":
            self.i += 1
            b = self._seq(stop="}")
            if self._peek() == "}":
                self.i += 1
            return b
        t = self._next()
        if t is None or t in ("}", "^", "_"):
            raise ValueError("A fraction, root or script is missing its argument")
        if t in (r"\frac", r"\dfrac", r"\tfrac"):
            return self._frac(self._group(), self._group())
        if t == r"\sqrt":
            return self._sqrt(self._group())
        if t in FUNCTIONS:
            return self._func(t)
        return self._atom(t)

    def _seq(self, stop) -> Box:
        items: List[Box] = []
        while self._peek() is not None and self._peek() != stop:
            t = self._next()
            if t == "{":
                items.append(self._seq(stop="}"))
                self.i += 1
                continue
            if t == " ":
                # A space straight after a control word ends the command name; it is
                # not a word space. LaTeX drops it, and so must we, or "\delta A"
                # comes out as "δ   A" instead of the "δA" the writer means.
                before = self.toks[self.i - 2] if self.i >= 2 else ""
                if len(before) > 1 and before[0] == "\\" and before[1:].isalpha():
                    continue
                # Beside an operator the operator's own spacing applies; a typed
                # space as well would open "x  =  3" into a gap. So "x=3" and
                # "x = 3" come out the same, as they do in typeset maths.
                nxt = self._peek()
                if not self.text_depth and ((items and items[-1].op)
                                            or (nxt is not None and nxt in OPERATOR)):
                    continue
                if not self.text_depth:
                    # In maths a typed space is not a space. TeX ignores them and
                    # lets the atoms space themselves, and so must we: the spaces
                    # that make "x^{4} y^{2} - x^{3} y" readable as source were
                    # coming out as word gaps, and the line spread over twice the
                    # room it needed with every 'y' sitting on its own island.
                    # \quad and \, still space things deliberately.
                    continue
                # A word space must stand out from the gaps between letters. With a
                # writer's measured spacing, their letter gaps are wide enough that the
                # fixed default barely registered and words ran together; their gap
                # around operators is the closest measured stand-in for a word gap.
                wg = getattr(self.bank, "word_gap", None)
                if wg:
                    lo, mid, hi = wg
                    # Source-page gaps include layout whitespace. Keep its
                    # relative rhythm, but bound the space to a readable word gap.
                    centre = float(np.clip(mid, 0.55, 0.82))
                    spread = self.rng.uniform(lo - mid, hi - mid) / max(mid, 1e-6)
                    space = centre * (1 + self.jitter * self.SPREAD * spread)
                else:
                    space = self.WORD_SPACE if getattr(self.bank, "spacing", None) else self.SPACE
                items.append(empty(space)); continue
            if t in ("\\left", "\\right"):
                continue
            if t in SPACING_CMDS:
                items.append(empty(SPACING_CMDS[t])); continue
            if t in TEXT_WRAPPERS:
                # Inside \text, '-' is a hyphen and '/' a slash: no operator room
                # around them, or a date comes out as '2026 - 09 - 20'.
                self.text_depth += 1
                try:
                    items.append(self._group())
                finally:
                    self.text_depth -= 1
                continue
            if t in (r"\frac", r"\dfrac", r"\tfrac"):
                items.append(self._frac(self._group(), self._group())); continue
            if t == r"\sqrt":
                items.append(self._sqrt(self._group())); continue
            if t in FUNCTIONS:
                items.append(self._func(t)); continue
            if t in ("^", "_"):
                if not items:
                    raise ValueError("A superscript or subscript needs a base")
                base = items.pop()
                script = self._group()
                while self._peek() == " ":
                    self.i += 1
                opposite = "_" if t == "^" else "^"
                if self._peek() == opposite:
                    self.i += 1
                    other = self._group()
                    sup, sub = (script, other) if t == "^" else (other, script)
                    items.append(self._scripts(base, sup, sub))
                else:
                    items.append(self._script(base, script, up=(t == "^")))
                continue
            chunk = self._context_chunk(t)
            if chunk is not None:
                items.append(chunk); continue
            word = self._word_run(t)
            if word is not None:
                items.append(word); continue
            items.append(self._atom(t))
        return self._run(items)

    def _context_chunk(self, first: str) -> Optional[Box]:
        if self.text_depth or not self.bank.chunk_banks:
            return None
        if first == 'd' and self._peek() in ('x', 't', 'y', 'V', 'r', 's'):
            box = self.bank.chunk_box(first + self._peek())
            if box is not None:
                self.i += 1
                return box
        if first.isdigit():
            run = first
            j = self.i
            while j < len(self.toks) and (self.toks[j].isdigit() or self.toks[j] == '.'):
                run += self.toks[j]; j += 1
            if '.' in run:
                box = self.bank.chunk_box(run)
                if box is not None:
                    self.i = j
                    return box
        return None

    def _func(self, tok: str) -> Box:
        """A function name -- sin, ln, lim -- as his own letters, set as one word.

        The letters are his and are spaced the way letters inside a word are, not
        the way two variables multiplied together are; a thin space follows, so
        "sin x" reads as a function applied to x and not as s times i times n
        times x. Keep the token so a limit condition can be centred underneath
        the name while ordinary function scripts remain beside their base.
        """
        name = tok[1:]
        b = self.bank.function_box(name) if hasattr(self.bank, "function_box") else None
        if b is None:
            boxes = []
            for c in name:
                letter = self._atom(c)
                letter.op = letter.rel = False
                boxes.append(letter)
            # Unobserved words still assemble optically, with no invented joins.
            self.text_depth += 1
            try:
                b = self._run(boxes, joins=False)
            finally:
                self.text_depth -= 1
        b.tok = name
        # Whole words retain their captured internal gap; keep a visibly clear
        # argument gap too, especially beside a tall looped l.
        result = hbox([b, empty(self.FUNC_GAP)])
        result.tok = tok
        return result

    def _word_run(self, first: str) -> Optional[Box]:
        """If prose starts here with a word the writer has actually written, take
        the whole word from their hand and step over its letters.

        Longest first, so 'dog.' is preferred over 'dog' when both were written;
        exact case only, because their 'The' is not their 'the'.
        """
        if not self.text_depth or not (first.isalnum() or first in "'"):
            return None
        run, j = [first], self.i
        while j < len(self.toks) and (self.toks[j].isalnum() or self.toks[j] in "'-.,:;!?"):
            run.append(self.toks[j]); j += 1
        # Only a whole word counts, with or without the punctuation that ends it.
        # Matching a prefix would let a stored word be pulled out of the middle of
        # a longer one -- 'NOPQRSTUVWXYZ' came out with '30.6' inside it.
        whole = "".join(run)
        for cand in (whole, whole.rstrip(".,:;!?")):
            if self._repeat_of(cand):
                # Written once already, and only one sample of it exists. Rewriting
                # the same strokes again would still be the same word twice; built
                # out of its letters it is a different construction of it.
                continue
            b = self.bank.word_box(cand)
            if b is not None:
                self._seen[cand] = self._seen.get(cand, 0) + 1
                self.i += len(cand) - 1          # `first` is already consumed
                s = 1 + self.jitter * self.rng.uniform(-0.03, 0.03)
                return b.scaled(s)
        return None

    def _pair_gap(self, prev: Box, cur: Box, unary: bool) -> float:
        pen = (getattr(self.bank, "pen_mm", None) or PEN_MM) / (getattr(self.bank, "natural_mm", None) or NATURAL_CAP)
        if self.text_depth:
            base = self.GAP_LETTER * (0.6 if cur.tok in SMALL_PUNCT else 1.0)
        elif prev.tok in FUNCTIONS:
            return 0.0              # function box already includes argument space
        elif unary:
            base = 0.12
        elif prev.rel or cur.rel:
            base = self.GAP_REL
        elif prev.op or cur.op:
            base = self.GAP_BIN
        elif prev.tok in (")", "]") and cur.tok in ("(", "["):
            base = 0.23
        elif cur.tok in ("(", "["):
            base = 0.20
        elif prev.tok in ("(", "[") or cur.tok in (")", "]"):
            base = 0.11
        elif prev.tok.isdigit() and cur.tok.isdigit():
            base = max(0.16, 1.25 * pen) + 0.025
        elif "." in (prev.tok, cur.tok):
            base = 0.10
        else:
            base = self.GAP
        # Numeric spacing must vary above its safety floor. Previously every
        # draw was clamped to exactly the same gap and read like typesetting.
        spread = self.rng.uniform(-0.10, 0.13)
        return base * (1 + self.jitter * spread)

    def _run(self, items: List[Box], joins: bool = True) -> Box:
        if not items:
            return empty(0)
        x, out, ph, fl, miss, asc, desc = 0.0, [], [], [], [], 0.0, 0.0
        drift, prev_x, prev_dy = 0.0, 0.0, 0.0
        for i, b in enumerate(items):
            if i and b.has_content() and items[i - 1].has_content():
                prev = items[i - 1]
                # A sign is not an operation: the '-' in 10^{-6}, or after '=' or
                # '(', hugs the number that follows instead of taking operator room.
                def unary(j):
                    t = items[j].tok
                    if t not in ("-", "+", r"\pm"):
                        return False
                    return j == 0 or items[j - 1].op or items[j - 1].tok in ("(", "[", "{")
                x += self._pair_gap(prev, b, unary(i - 1))
                if (not self.text_depth and prev.tok.isascii() and prev.tok.isalnum()
                        and b.tok.isascii() and b.tok.isalnum()):
                    # Isolated handwritten variables and digits have broad ink
                    # contours. A nominal typesetting gap can be narrower than
                    # the pen itself, so d t or 10 collapses into one blot.
                    pen = getattr(self.bank, "pen_mm", None) or PEN_MM
                    cap = getattr(self.bank, "natural_mm", None) or NATURAL_CAP
                    floor = self.MIN_MATH_INK_GAP * pen / cap
                    x += max(0.0, floor - (x - prev_x - prev.width))
            # A hand drifts: each letter sits near where the last one did, rather
            # than hopping independently, which reads as mechanical noise.
            drift = 0.82 * drift + self.jitter * self.rng.gauss(0, 0.014)
            dy = drift
            if b.tok.isdigit() or b.tok == '.':
                # Decimal strings share a writing line; they are not a row of
                # independent letters drifting up and down the page.
                numeric_prev = i and (items[i - 1].tok.isdigit() or items[i - 1].tok == '.')
                dy = np.clip((prev_dy if numeric_prev else 0.) +
                             self.jitter * self.rng.uniform(-.003, .003), -.01, .01)
            if i and self.text_depth and b.has_content() and items[i - 1].has_content():
                # Prose only. In maths the space around a symbol is what makes the
                # line readable -- squeezing '(x^2 + 2)^2' shut is how it stops being
                # legible -- and letters there are variables, not words to join.
                x = self._kern(items[i - 1], prev_x, b, x, prev_dy, dy)
                join = self._join(items[i - 1], prev_x, prev_dy, b, x, dy) if joins else None
                if join is not None:
                    out.append(join)
            elif i and not self.text_depth and b.has_content() and items[i - 1].has_content():
                prev = items[i - 1]
                if not (prev.op or b.op) and (prev.tok in ("(", ")", "[", "]") or b.tok in ("(", ")", "[", "]")):
                    x = self._kern(prev, prev_x, b, x, prev_dy, dy)
            out += b.shifted(x, dy); ph += b.shifted_ph(x, dy); fl += b.shifted_fills(x, dy)
            miss += b.missing
            asc, desc = max(asc, b.ascent - dy), max(desc, b.descent + dy)
            prev_x, prev_dy = x, dy
            x += b.width
        return Box(x, asc, desc, out, miss, ph, fills=fl)

    def _repeat_of(self, word: str) -> bool:
        """True when this word has been written before and the bank has only the
        one sample of it, so writing it again would repeat the picture."""
        # The restroker gives a stored cursive word fresh internal geometry.
        # Falling back to isolated letters on occurrence two changes the whole
        # writer's style and makes the second word conspicuously printed.
        if self.bank.varier is not None or self.bank.variation == 0:
            return False
        if self._seen.get(word, 0) == 0:
            return False
        return len(self.bank.glyphs.get(word, ())) < 2


    FUNC_GAP = FUNC_GAP
    FUNC_TIGHT = FUNC_TIGHT

    JOIN_BAND = (-0.24, 0.10)        # em around the baseline where letters join
    JOIN_MAX = 0.55                  # em: further apart than this, the pen lifted
    JOIN_DIP = 0.06                  # em: how far below the line the join may sag

    def _join(self, prev: Box, prev_x: float, prev_dy: float,
              cur: Box, x: float, dy: float) -> Optional[np.ndarray]:
        """The stroke that carries the pen from one letter into the next.

        This writer joins their letters; letters collected one by one do not join
        themselves, and a word assembled from them reads as printing however good
        each letter is. Only bottom joins, only between two ordinary lower-case
        letters, and only when the pen would not have had to jump."""
        if not (len(prev.tok) == 1 and len(cur.tok) == 1):
            return None
        if not (prev.tok.isalpha() and cur.tok.isalpha()):
            return None
        if prev.tok.isupper() or cur.tok.isupper() or prev.tok in "bcovw":
            return None                                  # these join at the top, or not at all
        carved = getattr(self.bank, "carved", ())
        if prev.tok in carved or cur.tok in carved:
            # A letter cut out of one of his words already carries the join he
            # wrote, at both ends. Drawing another one over it joins the pair
            # twice, and 'Tangent' came out reading 'Tounglent'.
            return None
        exit_p = _edge(prev, self.JOIN_BAND, right=True)
        entry = _edge(cur, self.JOIN_BAND, right=False)
        if exit_p is None or entry is None:
            return None
        p0 = np.array([exit_p[0] + prev_x, exit_p[1] + prev_dy])
        p1 = np.array([entry[0] + x, entry[1] + dy])
        gap = p1[0] - p0[0]
        if not (0.01 < gap < self.JOIN_MAX) or abs(p1[1] - p0[1]) > 0.45:
            return None
        if p0[1] < -0.26 or p1[1] < -0.26:
            return None                              # one of them ends high up: no bottom join
        # A shallow sag, the way a pen dips between two letters -- shallow, because
        # a deep one draws a loop that turns 'co' into 'ao'.
        sag = min(0.02 + 0.03 * gap, self.JOIN_DIP)
        mid = (p0 + p1) / 2 + np.array([0.0, sag])
        mid[1] = min(mid[1], max(p0[1], p1[1]) + self.JOIN_DIP)
        t = np.linspace(0, 1, 9)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
        return curve.astype(np.float32)

    def _kern(self, prev: Box, prev_x: float, cur: Box, x: float,
              prev_dy: float = 0.0, cur_dy: float = 0.0) -> float:
        """Close the gap the boxes left open, measuring ink to ink.

        The gap already added is what the writer's own spacing says it should be;
        this only moves the glyph back to where that gap is really open -- measured
        between the two outlines where they actually face each other."""
        pa, pb = prev.profile(), cur.profile()
        if pa is None or pb is None:
            return x
        top_a, ha, _, right_a = pa
        top_b, hb, left_b, _ = pb
        top_a += prev_dy
        top_b += cur_dy
        want = x - (prev_x + prev.width)          # the gap the caller asked for
        # Public letters are centre lines, whereas personal samples are ink
        # outlines. Include the actual pen radius when comparing the two.
        pen = (getattr(self.bank, "pen_mm", None) or PEN_MM) / (getattr(self.bank, "natural_mm", None) or NATURAL_CAP)
        pad = pen * ((0.5 if prev.strokes else 0) + (0.5 if cur.strokes else 0))
        need = -np.inf
        for i, r in enumerate(right_a):
            if not np.isfinite(r):
                continue
            y0, y1 = top_a + i * ha, top_a + (i + 1) * ha
            j0 = int(np.floor((y0 - top_b) / hb))
            j1 = int(np.ceil((y1 - top_b) / hb))
            for j in range(max(j0, 0), min(j1, len(left_b))):
                if np.isfinite(left_b[j]):
                    need = max(need, prev_x + r + want + pad - left_b[j])
        if not np.isfinite(need):
            return x
        # The boxes may overlap -- that is the point, a 'y' tucks its bowl under the
        # letter before it -- but not by more than half, and never further apart
        # than the boxes alone would have put them.
        return float(max(min(x, max(need, prev_x + 0.5 * prev.width)),
                         need if pad else -np.inf))

    def _atom(self, tok: str) -> Box:
        b = self.bank.box(tok)
        if b is not None:
            spread = .008 if tok.isdigit() else .04
            s = 1 + self.jitter * self.rng.uniform(-spread, spread)
            b = b.scaled(s)
            if self.text_depth and tok not in ("=", "+"):
                b.op = b.rel = False
            return b
        top, bottom = metric(tok)
        w = 0.55 if tok.startswith("\\") or tok.isalnum() else 0.4
        # A dashed placeholder: visible, obviously not ink, counted as missing.
        outline = [np.array([[0, top], [w, top], [w, bottom], [0, bottom], [0, top]],
                            dtype=np.float32)]
        return Box(w, -top, max(bottom, 0.0), [], [tok], outline)

    def _repen(self, b: Box, k: float) -> Box:
        """After scaling by k, thicken outline ink back to the writer's pen width."""
        nat, pen = getattr(self.bank, "natural_mm", None), getattr(self.bank, "pen_mm", None)
        if not b.fills or not nat or not pen or k >= 1:
            return b
        d = (1 - k) * (pen / nat) / 2                 # half the width that was lost, in em
        b.fills = offset_ink(b.fills, d)
        return b

    def _script(self, base: Box, s: Box, up: bool) -> Box:
        s = self._repen(s.scaled(self.SCRIPT), self.SCRIPT)
        if not up and base.tok in (r"\lim", r"\max", r"\min"):
            # The condition on a limit belongs below the visible name,
            # centred independently of the trailing argument gap.
            name_width = base.width - self.FUNC_GAP
            content_width = max(name_width, s.width)
            bx = (content_width - name_width) / 2
            sx = (content_width - s.width) / 2
            dy = base.descent + s.ascent + 0.16
            return Box(content_width + self.FUNC_GAP,
                       max(base.ascent, s.ascent - dy),
                       max(base.descent, s.descent + dy),
                       base.shifted(bx, 0) + s.shifted(sx, dy),
                       base.missing + s.missing,
                       base.shifted_ph(bx, 0) + s.shifted_ph(sx, dy),
                       fills=base.shifted_fills(bx, 0) + s.shifted_fills(sx, dy))
        # Over a short letter the script still clears its top: at 0.55 of an
        # x-height the '-' of s^{-1} sat on the s and turned it into a 5.
        dy = -(max(base.ascent, 0.7) * 0.55 + 0.14) if up else (0.18 + s.ascent * 0.35)
        x = base.width + 0.07
        return Box(x + s.width, max(base.ascent, s.ascent - dy), max(base.descent, s.descent + dy),
                   base.strokes + s.shifted(x, dy), base.missing + s.missing,
                   base.ph + s.shifted_ph(x, dy),
                   fills=base.fills + s.shifted_fills(x, dy))

    def _scripts(self, base: Box, sup: Box, sub: Box) -> Box:
        """Both scripts share one attachment column, regardless of input order."""
        sup = self._repen(sup.scaled(self.SCRIPT), self.SCRIPT)
        sub = self._repen(sub.scaled(self.SCRIPT), self.SCRIPT)
        uy = -(max(base.ascent, 0.7) * 0.55 + 0.14)
        dy = 0.18 + sub.ascent * 0.35
        # Preserve a visible gap when scripts themselves contain tall fractions.
        dy = max(dy, uy + sup.descent + sub.ascent + 0.18)
        x = base.width + 0.07
        return Box(x + max(sup.width, sub.width),
                   max(base.ascent, sup.ascent - uy, sub.ascent - dy),
                   max(base.descent, sup.descent + uy, sub.descent + dy),
                   base.strokes + sup.shifted(x, uy) + sub.shifted(x, dy),
                   base.missing + sup.missing + sub.missing,
                   base.ph + sup.shifted_ph(x, uy) + sub.shifted_ph(x, dy),
                   fills=base.fills + sup.shifted_fills(x, uy) + sub.shifted_fills(x, dy))

    def _frac(self, num: Box, den: Box) -> Box:
        # Written fractions keep their parts near full size but tuck them close
        # to the bar. (0.70 made a lone answer like p/q unreadably small; the
        # "fraction too big" it was meant to fix came from filling the box, which
        # natural sizing already cured.)
        num, den = self._repen(num.scaled(0.86), 0.86), self._repen(den.scaled(0.86), 0.86)
        w = max(num.width, den.width) + 0.30       # bars overhang the parts a little
        bar_y = MATH_AXIS
        # Clear of the bar by more than half a pen width: at 0.08 the digits sat
        # on a real-width bar and merged into it.
        pen = getattr(self.bank, "pen_mm", None) or PEN_MM
        cap = getattr(self.bank, "natural_mm", None) or NATURAL_CAP
        # Each side contributes about half a pen width. Preserve clear paper
        # between the fraction bar and the glyphs even after their outlines are
        # scaled down into the numerator and denominator.
        gap = max(0.30, 1.8 * pen / cap)
        ny = bar_y - gap - num.descent
        dy = bar_y + gap + den.ascent
        nx, dx = (w - num.width) / 2, (w - den.width) / 2
        strokes = num.shifted(nx, ny) + den.shifted(dx, dy)
        own_bar = self._own_bar(w, bar_y)
        if own_bar is None:
            strokes = strokes + [hand_line(0.0, w, bar_y, self.rng)]
        return Box(w, -(ny - num.ascent), dy + den.descent, strokes,
                   num.missing + den.missing, num.shifted_ph(nx, ny) + den.shifted_ph(dx, dy),
                   fills=num.shifted_fills(nx, ny) + den.shifted_fills(dx, dy) + (own_bar or []))

    def _own_bar(self, w: float, y: float) -> Optional[Strokes]:
        """A fraction bar in the writer's own pen: their '-' stretched along its
        length only, so its thickness stays exactly what they wrote."""
        if not str(getattr(self.bank, "kind", "")).startswith("outline"):
            return None
        if self.bank.key("-") is None:
            return None
        st = self.bank.pick("-")
        allp = np.concatenate(st)
        x0, x1 = float(allp[:, 0].min()), float(allp[:, 0].max())
        yc = float((allp[:, 1].min() + allp[:, 1].max()) / 2)
        sx = w / max(x1 - x0, 1e-6)
        return [np.stack([(a[:, 0] - x0) * sx, a[:, 1] - yc + y], 1).astype(np.float32)
                for a in st]

    def _sqrt(self, body: Box) -> Box:
        """A handwritten radical is a check mark with its overbar attached. The
        check keeps its natural proportions; only the overbar is stretched to
        cover the radicand. Drawing a second bar on top reads as a mistake."""
        pen = (getattr(self.bank, "pen_mm", None) or PEN_MM) / (getattr(self.bank, "natural_mm", None) or NATURAL_CAP)
        top = -body.ascent - max(0.20, pen / 2 + 0.12)
        bottom = max(body.descent, 0.06)
        H = bottom - top
        st = self.bank.pick(r"\sqrt")
        if st and str(getattr(self.bank, "kind", "")).startswith("outline"):
            # An outline's perimeter is not a pen trajectory. Recover the
            # generated/captured check path before stretching its overbar.
            from hw_vary import pen_path
            st = pen_path(st)
        if st:
            pts = np.concatenate(st)
            xmin, ymin = pts.min(0); xmax, ymax = pts.max(0)
            rw, rh = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
            sy = H / rh
            # Retain the check from the actual sample, up to its upward stroke.
            # Generate a new overbar at the required length: stretching sampled
            # points multiplied small edge and pressure defects in long radicals.
            check = max(st, key=len)
            # Skeleton traversal has no pen direction. Start at the left hook,
            # otherwise an overbar-to-hook traversal keeps the old bar and
            # stretches the descending stem into a tall stray vertical line.
            if check[0, 0] > check[-1, 0]:
                check = check[::-1].copy()
            low = int(np.argmax(check[:, 1]))
            candidates = np.flatnonzero(check[low:, 1] <= ymin + 0.20 * rh)
            end = low + int(candidates[0]) if len(candidates) else len(check) - 1
            elbow_y = float(check[end, 1])
            sy = (bottom - top) / max(float(ymax - elbow_y), rh * .5)
            check = (check[:end + 1] - [xmin, elbow_y]) * sy
            check[:, 1] += top
            elbow = check[-1]
            x_body = float(elbow[0]) + 0.14
            bar_end = x_body + body.width + 0.10
            if self.jitter:
                bar = hand_line(float(elbow[0]), bar_end, float(elbow[1]), self.rng, wobble=0.006 * self.jitter)
            else:
                bar = np.column_stack([np.linspace(float(elbow[0]), bar_end, 32),
                                       np.full(32, float(elbow[1]))])
            # One continuous pen stroke also avoids two dark overlapping caps.
            bar += np.linspace(1, 0, len(bar))[:, None] * (elbow - bar[0])
            rad, missing, width = [np.vstack([check, bar[1:]]).astype(np.float32)], [], bar_end
        else:
            x_body = 0.5
            rad = [np.array([[0, top + H * 0.55], [0.12, top + H * 0.45],
                             [0.24, bottom], [0.42, top]], dtype=np.float32),
                   hand_line(0.42, x_body + body.width + 0.08, top, self.rng)]
            missing, width = [r"\sqrt"], x_body + body.width + 0.08
        rad_points = np.concatenate(rad)
        return Box(width, max(body.ascent, -float(rad_points[:,1].min())),
                   max(body.descent, float(rad_points[:,1].max())), rad + body.shifted(x_body, 0.0),
                   missing + body.missing, body.shifted_ph(x_body, 0.0),
                   fills=body.shifted_fills(x_body, 0.0))


# ---------------------------------------------------------------- pages ------
@dataclass
class Placement:
    label: str
    box: Tuple[float, float, float, float]      # x, y, w, h on the page (y-down)
    align: str = "left"                         # left | center
    max_em: Optional[float] = None              # cap on glyph size, page units


def fit(b: Box, x: float, y: float, w: float, h: float, align="left",
        max_em: Optional[float] = None, pad: float = 0.08,
        natural: Optional[float] = NATURAL_CAP) -> Tuple[Strokes, Strokes, Strokes]:
    """Place a laid-out Box in a page rectangle.

    Writes at NATURAL size -- people do not write bigger because the box is
    bigger -- and only shrinks when the answer would not otherwise fit. The ink
    is centred vertically in the box. Pass natural=None to fill the box instead.
    """
    tot_h = max(b.ascent + b.descent, 1e-6)
    fit_k = min((h * (1 - 2 * pad)) / tot_h, (w * (1 - 2 * pad)) / max(b.width, 1e-6))
    k = fit_k if natural is None else min(natural, fit_k)
    if max_em:
        k = min(k, max_em)
    ox = x + (w - b.width * k) / 2 if align == "center" else x + min(w * pad, 3.0)
    oy = y + h / 2 + (b.ascent - b.descent) * k / 2      # baseline, ink centred
    place = lambda ss: [np.stack([s[:, 0] * k + ox, s[:, 1] * k + oy], 1) for s in ss]
    return place(b.strokes), place(b.ph), place(b.fills)


INK = "#1e2f6b"                      # blue ballpoint
PEN_MM = 0.42                        # a ballpoint line; fixed in mm like a real pen


def pen_outline(st: np.ndarray, base: float, rng: random.Random) -> str:
    """One stroke as an SVG path for the filled ink shape (see pen_polygon)."""
    ring = pen_polygon(st, base, rng)
    if ring is None:
        return ""
    if isinstance(ring, tuple):                       # a dot: centre and radius
        (cx, cy), r = ring
        return (f"M{cx - r:.3f},{cy:.3f} a{r:.3f},{r:.3f} 0 1,0 {2*r:.3f},0 "
                f"a{r:.3f},{r:.3f} 0 1,0 {-2*r:.3f},0Z")
    return "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in ring) + "Z"


def ink_shapes(page_strokes: List[Tuple[Strokes, object]], pen: float = PEN_MM,
               seed: int = 0) -> List[np.ndarray]:
    """Every piece of ink as a closed polygon in page units -- the same shapes
    to_svg fills, for callers that draw into a PDF or a raster instead."""
    rng = random.Random(seed)
    out: List[np.ndarray] = []
    for strokes, kind in page_strokes:
        if kind is True or kind == "ph":
            continue
        for st in strokes:
            if kind == "fill":
                if len(st) >= 3:
                    out.append(np.asarray(st, np.float64))
                continue
            ring = pen_polygon(st, pen, rng)
            if ring is None:
                continue
            if isinstance(ring, tuple):
                (cx, cy), r = ring
                t = np.linspace(0, math.tau, 13)[:-1]
                out.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1))
            else:
                out.append(ring)
    return out


def pen_polygon(st: np.ndarray, base: float, rng: random.Random):
    """One stroke as a filled ink shape rather than a constant-width line.

    A ballpoint deposits less ink when it moves fast and tapers where it lands
    and lifts. Points in this data are sampled at a steady rate, so the spacing
    between consecutive points is the pen's speed -- that drives the width.
    """
    p = np.asarray(st, dtype=np.float64)[:, :2]
    if len(p) > 1:
        keep = np.concatenate([[True], np.hypot(*np.diff(p, axis=0).T) > 1e-6])
        p = p[keep]
    if len(p) == 0:
        return None
    if len(p) == 1:                                   # a dot
        return (tuple(p[0]), base * 0.62)
    seg = np.hypot(*np.diff(p, axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = max(arc[-1], 1e-9)
    local = np.concatenate([[seg[0]], (seg[:-1] + seg[1:]) / 2, [seg[-1]]])
    v = local / max(float(np.median(seg)), 1e-9)
    speed = np.clip(1.0 / (1.0 + 0.30 * np.clip(v - 1.0, 0, None)), 0.72, 1.08)
    t = arc / total
    taper = np.minimum(np.clip(0.55 + 0.45 * t / 0.12, 0, 1),
                       np.clip(0.50 + 0.50 * (1 - t) / 0.15, 0, 1))
    phase, freq = rng.uniform(0, math.tau), rng.uniform(1.2, 2.6)
    press = 1.0 + 0.07 * np.sin(phase + freq * math.tau * t)
    w = base * speed * taper * press
    if len(w) >= 3:
        w = np.convolve(np.pad(w, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    tan = np.gradient(p, axis=0)
    tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-9)[:, None]
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    left, right = p + nrm * (w / 2)[:, None], p - nrm * (w / 2)[:, None]
    end, start = p[-1] + tan[-1] * w[-1] / 2, p[0] - tan[0] * w[0] / 2
    return np.concatenate([left, end[None], right[::-1], start[None]])


def to_svg(page_strokes: List[Tuple[Strokes, object]], width: float, height: float,
           unit: str = "mm", ink: str = INK, pen: float = PEN_MM,
           boxes: Optional[List[Tuple[float, float, float, float]]] = None,
           background_href: Optional[str] = None, ruled: Optional[float] = None,
           style: str = "pen", seed: int = 0) -> str:
    """page_strokes: [(strokes, kind)] with kind False/"ink" (centre lines, inked by
    the pen model), True/"ph" (placeholder outline) or "fill" (a filled shape drawn
    exactly as given -- the writer's own pen). Returns a standalone SVG.

    style="pen" draws ballpoint ink (tapered, speed-varied); "line" is the plain
    constant-width trace, which reads as a screen rather than paper.
    """
    rng = random.Random(seed)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}{unit}" '
           f'height="{height}{unit}" viewBox="0 0 {width} {height}">']
    if background_href:
        out.append(f'<image href="{background_href}" x="0" y="0" width="{width}" '
                   f'height="{height}" preserveAspectRatio="none"/>')
    else:
        out.append(f'<rect width="{width}" height="{height}" fill="#fbfaf4"/>')
        if ruled:
            yy = ruled * 2
            while yy < height:
                out.append(f'<line x1="0" y1="{yy:.2f}" x2="{width}" y2="{yy:.2f}" '
                           f'stroke="#c9d6e8" stroke-width="0.18"/>')
                yy += ruled
    for bx in boxes or []:
        out.append(f'<rect x="{bx[0]:.2f}" y="{bx[1]:.2f}" width="{bx[2]:.2f}" '
                   f'height="{bx[3]:.2f}" fill="none" stroke="#b9b4a6" '
                   f'stroke-width="0.22"/>')
    shapes = []
    for strokes, kind in page_strokes:
        ph = kind is True or kind == "ph"
        if kind == "fill":
            # One path with a subpath per outline, not one path each: the nonzero
            # rule only cancels an inner contour against its outer one INSIDE a
            # single path, and drawn separately the hole of an 'o' filled in.
            subs = ["M" + " L".join(f"{q[0]:.3f},{q[1]:.3f}" for q in st) + "Z"
                    for st in strokes if len(st) >= 3]
            if subs:
                shapes.append(" ".join(subs))
            continue
        for st in strokes:
            if len(st) < 1:
                continue
            if ph:
                d = "M " + " L ".join(f"{q[0]:.3f},{q[1]:.3f}" for q in st)
                out.append(f'<path d="{d}" fill="none" stroke="#c0392b" '
                           f'stroke-width="{pen*0.6:.3f}" stroke-dasharray="0.8 0.6"/>')
            elif style == "pen":
                shapes.append(pen_outline(st, pen, rng))
            else:
                d = "M " + " L ".join(f"{q[0]:.3f},{q[1]:.3f}" for q in st)
                out.append(f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="{pen:.3f}" '
                           f'stroke-linecap="round" stroke-linejoin="round"/>')
    if shapes:
        # one group, slightly translucent, so crossing strokes darken like real ink
        out.append(f'<g fill="{ink}" fill-opacity="0.9" fill-rule="nonzero">')
        out += [f'<path d="{d}"/>' for d in shapes]
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def compose(placements: Sequence[Placement], bank: GlyphBank, page=(210.0, 297.0),
            seed: int = 0, jitter: float = 1.0,
            style: str = "pen", ruled: Optional[float] = None, show_boxes: bool = True,
            natural: Optional[float] = None, pen_mm: Optional[float] = None,
            ink: str = INK):
    """Lay every placement out on one page.

    Returns (svg, report). Missing samples remain visible and are reported.
    """
    natural = natural or getattr(bank, "natural_mm", None) or NATURAL_CAP
    pen_mm = pen_mm or getattr(bank, "pen_mm", None) or PEN_MM
    ts = Typesetter(bank, seed=seed, jitter=jitter)
    drawn, report = [], []
    for i, p in enumerate(placements):
        b = ts.set(p.label)
        source = "glyphs"
        x, y, w, h = p.box
        ink, ph, fl = fit(b, x, y, w, h, p.align, p.max_em, natural=natural)
        drawn += [(ink, "ink"), (ph, "ph"), (fl, "fill")]
        struct = {"{", "}", "^", "_", " ", r"\frac", r"\left", r"\right",
              r"\text", r"\quad", r"\qquad", r"\,", r"\;", r"\!"}
        borrowed = sorted({t for t in tokens(p.label) if t not in struct
                           and hasattr(bank, "source_of") and bank.source_of(t) == "fallback"})
        report.append({"label": p.label, "source": source,
                       "missing": sorted(set(b.missing)), "borrowed": borrowed,
                       "strokes": len(ink) + len(fl)})
    svg = to_svg(drawn, page[0], page[1], boxes=[p.box for p in placements] if show_boxes else None,
                 ruled=ruled, style=style, seed=seed, pen=pen_mm, ink=ink)
    return svg, report


def missing_glyphs(labels: Sequence[str], bank: GlyphBank) -> List[str]:
    """Every distinct glyph these labels need that the bank lacks — i.e. what to
    write next in the collector."""
    need = set()
    struct = {"{", "}", "^", "_", " ", r"\frac", r"\left", r"\right",
              r"\text", r"\quad", r"\qquad", r"\,", r"\;", r"\!"}
    for lab in labels:
        for t in tokens(lab):
            if t in struct:
                continue
            if t == r"\sqrt":
                t = r"\sqrt{}"
            if t in FUNCTIONS:
                # Written out of its own letters, so what it needs is those.
                need |= {c for c in t[1:] if c not in bank}
                continue
            if t not in bank:
                need.add(t)
    return sorted(need)
