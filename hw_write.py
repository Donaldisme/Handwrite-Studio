#!/usr/bin/env python3
"""hw_write — write answers onto paper in the writer's own hand.

Two jobs, one command each:

  sheet  Fill answers into a worksheet's blanks, on the worksheet itself.
         python hw_write.py sheet --pdf worksheet.pdf --answers answers.json --out done.pdf

  page   Write a complete answer sheet on blank ruled paper, from the answers
         alone (for a question paper that leaves no room to write on).
         python hw_write.py page --answers answers.json --out done.pdf

  slots  What the sheet mode found and where it would write, as JSON. Run this
         first when an answer lands in the wrong place.
         python hw_write.py slots --pdf worksheet.pdf

Every run prints a JSON report on stdout: which answer went where, at what size,
and every warning (no room, no slot, glyphs not in the writer's hand). A calling
agent should read it rather than assume the page came out right.

The answers file (see --schema for a printable copy):

  {"header": {"name": "...", "id": "...", "course": "...", "date": "..."},
   "items": [{"id": "1(a)", "lines": ["v = \\\\frac{24.8}{3.2} = 7.66 m s^{-1}",
                                      "\\\\text{So the speed is 7.66 m/s.}"]},
             {"id": "1(b)", "lines": ["..."], "slot": 4}]}

`lines` are written one under the other. Each is the small LaTeX dialect
hw_compose understands: fractions, powers, roots, Greek, relations, and
\\text{...} for ordinary sentences. `slot` is optional and forces a position
(the index from `slots`); without it, an id like "1(a)" is matched against the
labels printed on the sheet, and anything unmatched goes to the next free slot
in reading order.

An item may also carry a `figure` -- a graph, a free-body diagram, a sketch --
drawn in the same hand under its working. See hw_draw for what a figure can
contain.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import hw_compose as hc
import hw_draw

PT = 72.0 / 25.4                      # points per millimetre
A4 = (595.276, 841.890)
INK = "#161616"                       # the writer's own black pen


def _rgb(s: str) -> Tuple[float, float, float]:
    if not isinstance(s, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", s):
        raise ValueError("ink must be a six-digit colour, for example #161616")
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ------------------------------------------------------------------ answers --
@dataclass
class Item:
    id: str
    lines: List[str]
    slot: Optional[int] = None
    figure: Optional[dict] = None        # a sketch: see hw_draw


def load_answers(path: str) -> Tuple[Dict[str, str], List[Item]]:
    """Read the answers file. A bare list of strings is accepted as well, so a
    caller with nothing but answers does not have to build the full structure."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("answers must be an object or a list of answer strings")
    header = data.get("header", {})
    if not isinstance(header, dict):
        raise ValueError("header must be an object")
    if any(not isinstance(v, (str, int, float)) or isinstance(v, bool)
           for v in header.values()):
        raise ValueError("header values must be text or numbers")
    raw_items = data.get("items", [])
    if not isinstance(raw_items, list):
        raise ValueError("items must be a list")
    items: List[Item] = []
    for i, it in enumerate(raw_items):
        if isinstance(it, str):
            items.append(Item(id=str(i + 1), lines=[it]))
            continue
        if not isinstance(it, dict):
            raise ValueError(f"items[{i}] must be an answer object or a string")
        lines = it.get("lines")
        if lines is None:
            lines = [it["text"]] if "text" in it else []
        if isinstance(lines, str):
            lines = [lines]
        if not isinstance(lines, list) or not all(isinstance(s, str) for s in lines):
            raise ValueError(f"items[{i}].lines must contain only strings")
        slot = it.get("slot")
        if slot is not None and (type(slot) is not int or slot < 0):
            raise ValueError(f"items[{i}].slot must be a non-negative integer")
        if it.get("figure") is not None:
            try:
                hw_draw.validate_spec(it["figure"])
            except ValueError as exc:
                raise ValueError(f"items[{i}].figure: {exc}") from exc
        items.append(Item(id=str(it.get("id", i + 1)), lines=[str(s) for s in lines],
                          slot=slot, figure=it.get("figure")))
    return header, items


# -------------------------------------------------------------------- slots --
@dataclass
class Slot:
    page: int
    box: Tuple[float, float, float, float]    # x, y, w, h in points, y-down
    kind: str                                  # rule | underscore | box | space
    label: str = ""                            # the question number printed by it
    field: str = ""                            # a header field: name, class, date...
    used_by: Optional[str] = None

    def as_json(self, i: int) -> dict:
        x, y, w, h = self.box
        d = {"slot": i, "page": self.page, "kind": self.kind, "label": self.label,
             "x": round(x, 1), "y": round(y, 1), "w": round(w, 1), "h": round(h, 1)}
        if self.field:
            d["field"] = self.field
        return d


# A question label only counts when it OPENS a printed line: "1.", "(b)", "Q3",
# "A." -- otherwise "24.8 m" in the middle of a sentence reads as question 24.
LABEL_RE = re.compile(r"^\(?(?:Q\.?\s*)?(\d{1,2}|[A-Za-z])\s*[.)]\s*(\([a-z]\)|[a-z]\))?$")
WORD_LABEL_RE = re.compile(r"^(question|problem|exercise|part|q)$", re.I)
SUB_RE = re.compile(r"^\(?([a-z])[.)]$")
# Blanks that belong to the sheet's own header, not to any answer. Matched
# against the whole printed label, longest sense first: "Student Number" is the
# id, "Student Name" the name, and the two sit one above the other.
FIELD_PATTERNS = [
    (re.compile(r"^(student\s*name|name|姓名)\b", re.I), "name"),
    (re.compile(r"^(student\s*(number|no|id)|id|no|number|學號)\b", re.I), "id"),
    (re.compile(r"^(class\s*(number|no)?|section|group|班別)\b", re.I), "class"),
    (re.compile(r"^(date|日期)\b", re.I), "date"),
    (re.compile(r"^(course(?:\s+(?:code|name))?|subject|school)\b", re.I), "course"),
]


def _field_of(text: str) -> str:
    """Which header field a printed label names, or '' for none."""
    text = text.strip().rstrip(":").strip()
    for rx, key in FIELD_PATTERNS:
        if rx.match(text):
            return key
    return ""
LINE_H = 20.0                          # points: a comfortable line of writing
MIN_SLOT_H = 11.0
MIN_SLOT_W = 40.0


def _rows(words) -> List[Tuple[float, float, str, List]]:
    """Printed lines, as (top, bottom, label, words). The label is the question
    number the line opens with, if any."""
    rows: List[List] = []
    for w in sorted(words, key=lambda w: (round(w[1] / 3), w[0])):
        if rows and w[1] < rows[-1][0][1] + 3:
            rows[-1].append(w)
        else:
            rows.append([w])
    out = []
    for r in rows:
        r.sort(key=lambda w: w[0])
        m = LABEL_RE.match(r[0][4])
        label = "".join(p for p in m.groups() if p) if m else ""
        if not label and len(r) >= 2 and WORD_LABEL_RE.match(r[0][4]):
            n = re.match(r"^\(?([0-9]{1,2}|[A-Za-z])[.):]?$", r[1][4])   # "Question 1"
            label = n.group(1) if n else ""
        out.append((min(w[1] for w in r), max(w[3] for w in r), label, r))
    return out


def _label_near(rows, x: float, y: float) -> str:
    """The question this slot belongs to: the label of its own printed line, or
    of the nearest line above it. A sub-label ('(b)') keeps its parent number."""
    best = None
    for i, (top, bot, label, _) in enumerate(rows):
        if bot > y + 8:                                  # below the slot
            continue
        if best is None or bot > rows[best][1]:
            best = i
    if best is None:
        return ""
    for i in range(best, max(-1, best - 10), -1):
        label = rows[i][2]
        # Only as far up as a question heading plausibly sits above its answer.
        if rows[best][1] - rows[i][1] > 140:
            break
        if not label:
            continue
        if SUB_RE.match(rows[i][3][0][4]):               # "(b)" under "3."
            for j in range(i - 1, max(-1, i - 8), -1):
                if rows[j][2] and not SUB_RE.match(rows[j][3][0][4]):
                    return rows[j][2] + label
        return label
    return ""


def _field_near(rows, x: float, y: float) -> str:
    """A printed field name immediately left of the slot: 'Name:', 'Class:'."""
    for top, bot, _, ws in rows:
        if bot < y - 2 or top > y + 14:
            continue
        left = [w for w in ws if w[2] <= x + 2]
        if left:
            # Only the label immediately before this blank counts. Prefix
            # matching "Name: ____ Class:" misidentified the Class blank as
            # another Name field, and then put Class in the Date blank.
            for count in range(min(3, len(left)), 0, -1):
                candidate = " ".join(w[4] for w in left[-count:]).strip().rstrip(":").strip()
                for pattern, field in FIELD_PATTERNS:
                    if pattern.fullmatch(candidate):
                        return field
    return ""


def detect_slots(doc, pages: Optional[Sequence[int]] = None) -> List[Slot]:
    """Where a person would write on this sheet: ruled answer lines, boxes,
    runs of underscores, and the empty space left under a question."""
    out: List[Slot] = []
    for pno in (pages if pages is not None else range(len(doc))):
        page = doc[pno]
        W, H = page.rect.width, page.rect.height
        words = page.get_text("words")
        rows = _rows(words)
        drawings = page.get_drawings()
        taken: List[Tuple[float, float, float, float]] = []

        rules = sorted((d["rect"] for d in drawings
                        if d["rect"].height < 2.0 and d["rect"].width > MIN_SLOT_W),
                       key=lambda r: (round(r.y0, 1), r.x0))
        # A rule is a place to write ON: the room is above it, down to whatever
        # is above (the rule before, or a line of print).
        obstacles = [r.y1 for r in rules] + [w[3] for w in words]
        for r in rules:
            # An underlined heading draws a rule too. If print sits right on it,
            # it underlines that print; it is not a line to write on.
            if any(-3 <= r.y0 - wd[3] <= 6 and min(wd[2], r.x1) - max(wd[0], r.x0)
                   > 0.5 * (wd[2] - wd[0]) for wd in words):
                continue
            above = [y for y in obstacles if y < r.y0 - 2]
            top = max(above) if above else r.y0 - LINE_H
            h = min(max(r.y0 - top, MIN_SLOT_H), LINE_H * 1.6)
            if r.y0 > H - 40 or r.width < MIN_SLOT_W:      # page footer rules
                continue
            out.append(Slot(pno, (r.x0, r.y0 - h, r.width, h), "rule",
                            _label_near(rows, r.x0, r.y0),
                            _field_near(rows, r.x0, r.y0)))
            taken.append((r.x0, r.y0 - h, r.width, h))

        for d in drawings:                                  # boxes to write in
            r = d["rect"]
            if r.height < 18 or r.width < MIN_SLOT_W or r.height > H * 0.5:
                continue
            if any(r.x0 < w[2] and w[0] < r.x1 and r.y0 < w[3] and w[1] < r.y1
                   for w in words):                         # already has print in it
                continue
            out.append(Slot(pno, (r.x0, r.y0, r.width, r.height), "box",
                            _label_near(rows, r.x0, r.y0)))
            taken.append((r.x0, r.y0, r.width, r.height))

        for wx0, wy0, wx1, wy1, txt, *_ in words:           # "answer: ______"
            if len(txt) >= 3 and set(txt) <= {"_"}:
                h = max(wy1 - wy0, MIN_SLOT_H)
                out.append(Slot(pno, (wx0, wy1 - h - 2, wx1 - wx0, h), "underscore",
                                _label_near(rows, wx0, wy1),
                                _field_near(rows, wx0, wy1)))
                taken.append((wx0, wy1 - h - 2, wx1 - wx0, h))

        # "Student Name:" with nothing after it is a blank too, even when the sheet
        # draws no line for it.
        for top, bot, _, ws in rows:
            label = _field_of(" ".join(wd[4] for wd in ws[:2]))
            if not label:
                continue
            n_label = 2 if len(ws) > 1 and not ws[1][4].rstrip(":").isdigit() \
                and _field_of(" ".join(wd[4] for wd in ws[:2])) else 1
            label_end = max(wd[2] for wd in ws[:n_label])
            after = [wd[0] for wd in ws if wd[0] > label_end + 4]
            right = min(after) if after else min(W - 40, label_end + 240)
            if right - label_end < 60:
                continue
            box = (label_end + 6, top, right - label_end - 12, max(bot - top, MIN_SLOT_H))
            # Tested a little inside its own bounds: header rows sit tight against
            # each other, and "Student Name" must not be swallowed by the row above.
            if not _overlaps((box[0], box[1] + 2, box[2], box[3] - 4), taken):
                out.append(Slot(pno, box, "field", "", label))
                taken.append(box)

        out += _gap_slots(page, words, rows, taken, pno)
    out.sort(key=lambda s: (s.page, round(s.box[1], 0), s.box[0]))
    return _dedupe(out)


def _columns(words, W: float) -> List[Tuple[float, float]]:
    """Where the page's text columns are. A worksheet often runs two columns of
    questions; an answer written across both would cover the other column."""
    if not words:
        return [(0.0, W)]
    # How many printed words each vertical line would cut through. The gutter is
    # the widest band that cuts through almost none -- "almost", because one
    # full-width header line ("Course Name: ...") should not hide a real gutter.
    cross = np.zeros(int(W) + 1, int)
    for wd in words:
        cross[int(max(wd[0], 0)) + 1:int(min(wd[2], W))] += 1
    clear = cross <= max(1, int(0.03 * len(words)))
    gaps, x = [], 0
    while x <= int(W):
        if not clear[x]:
            x += 1
            continue
        x2 = x
        while x2 <= int(W) and clear[x2]:
            x2 += 1
        if x2 - x >= 40 and x > W * 0.15 and x2 < W * 0.85:
            gaps.append((x, x2))
        x = x2
    if not gaps:
        return [(0.0, W)]

    def split(gs):
        e = [0.0] + [((a + b) / 2) for a, b in gs] + [W]
        return [(e[i], e[i + 1]) for i in range(len(e) - 1)]

    # A sparse page has white space inside a column as well as between columns:
    # the label/value gap in a "Course Code:   GEST 1004" header runs clear down
    # the whole page. Taken for a gutter it cuts the answer area into strips and
    # the answer gets written down one of them. What gives it away is that the
    # slice it makes holds almost none of the printed text, so the narrowest gap
    # is dropped until every column carries its share.
    while len(gaps) > 1:
        cols = split(gaps)
        share = [sum(1 for wd in words if wd[0] >= a and wd[2] <= b) for a, b in cols]
        if min(share) >= 0.12 * len(words):
            break
        gaps.pop(int(np.argmin([b - a for a, b in gaps])))
    return split(gaps)


def _gap_slots(page, words, rows, taken, pno) -> List[Slot]:
    """Empty bands between printed lines -- where a question leaves room for
    working rather than drawing a line to write on. Done per column, so an
    answer never runs across the question printed beside it."""
    W, H = page.rect.width, page.rect.height
    if not words:
        return _raster_gaps(page, pno)
    cols = _columns(words, W)
    if len(cols) > 1:
        out = []
        for c0, c1 in cols:
            inside = [w for w in words if w[0] >= c0 - 2 and w[2] <= c1 + 2]
            if inside:
                out += _gap_slots_in(page, inside, _rows(inside), taken, pno, c0, c1,
                                     all_words=words)
        return out
    return _gap_slots_in(page, words, rows, taken, pno, 0.0, W, all_words=words)


def _free_band(box, all_words) -> Tuple[float, float, float, float]:
    """The tallest part of `box` with no printed word in it. A column's own rows
    are not the only obstacle: a header line can run across both columns."""
    x, y, w, h = box
    blocking = sorted((wd[1], wd[3]) for wd in all_words
                      if wd[0] < x + w and wd[2] > x and wd[3] > y + 1 and wd[1] < y + h - 1)
    top, best = y, (y, y)
    for b0, b1 in blocking:
        if b0 - top > best[1] - best[0]:
            best = (top, b0)
        top = max(top, b1)
    if y + h - top > best[1] - best[0]:
        best = (top, y + h)
    return (x, best[0] + 2, w, best[1] - best[0] - 4)


def _gap_slots_in(page, words, rows, taken, pno, c0: float, c1: float,
                  all_words=None) -> List[Slot]:
    W, H = c1 - c0, page.rect.height
    bands = [(top, bot) for top, bot, _, _ in rows]
    out = []
    margin = min((w[0] for w in words), default=c0 + 57.0) - c0
    def left_for(above_y):
        default = c0 + margin
        label = _label_near(rows, default, above_y)
        if not label:
            return default, label
        for _, bot, row_label, row_words in reversed(rows):
            if bot > above_y + 8 or above_y - bot > 140:
                continue
            if row_label and label.endswith(row_label):
                # A stray equation can extend left of a question heading.
                # Anchor the answer to its own heading, not that equation.
                return max(default, row_words[0][0]), label
        return default, label
    for (a_top, a_bot), (b_top, _) in zip(bands, bands[1:]):
        gap = b_top - a_bot
        if gap < LINE_H * 1.6:
            continue
        left, label = left_for(a_bot)
        box = _free_band((left, a_bot + 4, c1 - left - 12, gap - 8),
                         all_words if all_words is not None else words)
        if box[3] > LINE_H * 1.4 and not _overlaps(box, taken):
            out.append(Slot(pno, box, "space", label))
    tail = H - 57 - (bands[-1][1] if bands else 57)
    if tail > LINE_H * 2:
        above_y = bands[-1][1]
        left, label = left_for(above_y)
        box = _free_band((left, above_y + 6, c1 - left - 12, tail - 6),
                         all_words if all_words is not None else words)
        if box[3] > LINE_H * 1.4 and not _overlaps(box, taken):
            out.append(Slot(pno, box, "space", label))
    return out


def _raster_gaps(page, pno, dpi: int = 100) -> List[Slot]:
    """A scanned page has no words to measure, so measure the ink itself: rows
    of pixels that are empty across the page are room to write."""
    pm = page.get_pixmap(dpi=dpi, colorspace="csGRAY")
    img = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width)
    ink = img < 160
    scale = page.rect.height / pm.height
    rowsum = ink.sum(1)
    empty = rowsum < max(2, 0.002 * pm.width)
    out, y = [], 0
    while y < len(empty):
        if not empty[y]:
            y += 1
            continue
        y2 = y
        while y2 < len(empty) and empty[y2]:
            y2 += 1
        if (y2 - y) * scale > LINE_H * 1.8 and y * scale > 50 and y2 * scale < page.rect.height - 40:
            out.append(Slot(pno, (57.0, y * scale + 4, page.rect.width - 114,
                                  (y2 - y) * scale - 8), "space"))
        y = y2
    return out


def _overlaps(box, boxes) -> bool:
    x, y, w, h = box
    return any(x < bx + bw and bx < x + w and y < by + bh and by < y + h
               for bx, by, bw, bh in boxes)


def _dedupe(slots: List[Slot]) -> List[Slot]:
    keep: List[Slot] = []
    for s in slots:
        if not any(s.page == k.page and _overlaps(s.box, [k.box]) and
                   _area(s.box) <= _area(k.box) * 1.6 for k in keep):
            keep.append(s)
    return keep


def _area(b) -> float:
    return max(b[2], 1e-6) * max(b[3], 1e-6)


def _norm(label: str) -> str:
    return re.sub(r"[^0-9a-z]", "", (label or "").lower())


# ------------------------------------------------------------------ writing --
@dataclass
class Ink:
    """Ink for one page, as closed polygons in page points."""
    page: int
    polys: List[np.ndarray] = field(default_factory=list)


class Hand:
    """The writer's hand: their glyphs, their pen, their size, in points."""

    def __init__(self, seed: int = 0, ink: str = INK, cap_mm: Optional[float] = None,
                 variation: float = 0.65, style: str = "generated"):
        _rgb(ink)
        if cap_mm is not None and (not math.isfinite(cap_mm) or not 0 < cap_mm <= 20):
            raise ValueError("cap_mm must be a finite number greater than 0 and at most 20")
        if not math.isfinite(variation) or not 0 <= variation <= 1.6:
            raise ValueError("variation must be between 0 and 1.6")
        self.bank = hc.GlyphBank.for_homework(seed=seed, variation=variation, style=style)
        self.seed = seed
        self.ink = ink
        self.variation = variation
        self.style = self.bank.profile_name
        self.natural = (cap_mm or self.bank.layout_profile.get("cap_mm") or self.bank.natural_mm or 3.3) * PT
        self.pen = (self.bank.pen_mm or 0.41) * PT
        self.typesetter = hc.Typesetter(self.bank, seed=seed)
        from hw_rhythm import Rhythm
        self.rhythm = Rhythm(seed, variation, self.style,
                             self.bank.layout_profile.get('rhythm'))
        self._draw_count = 0

    def measure(self, latex: str, commit: bool = True) -> hc.Box:
        """Typeset once; speculative wrapping must not consume the writer's state."""
        if commit:
            return self.typesetter.set(latex)
        bank_state = self.bank.getstate()
        ts = self.typesetter
        state = (ts.rng.getstate(), dict(ts._seen), dict(ts._used),
                 getattr(ts, "toks", []), getattr(ts, "i", 0), ts.text_depth)
        try:
            return ts.set(latex)
        finally:
            self.bank.setstate(bank_state)
            rng, ts._seen, ts._used, ts.toks, ts.i, ts.text_depth = state
            ts.rng.setstate(rng)

    def draw(self, box: hc.Box, x: float, baseline: float, cap: float) -> List[np.ndarray]:
        move = lambda ss: [np.stack([s[:, 0] * cap + x, s[:, 1] * cap + baseline], 1)
                           for s in ss]
        # A missing symbol must remain visible in PDF output, just as it is in SVG.
        # Short disconnected strokes make a dashed placeholder in the chosen ink.
        dashes = []
        for outline in move(box.ph):
            for a, b in zip(outline[:-1], outline[1:]):
                length = float(np.linalg.norm(b - a))
                n = max(1, int(math.ceil(length / 2.6)))
                for j in range(n):
                    dashes.append(np.array([a + (b - a) * (j / n),
                                            a + (b - a) * ((j + 0.55) / n)]))
        seed = self.seed + self._draw_count * 104729
        self._draw_count += 1
        return hc.ink_shapes([(move(box.strokes), "ink"), (move(box.fills), "fill"),
                              (dashes, "ink")],
                             pen=self.pen * cap / self.natural, seed=seed)

    def borrowed(self, latex: str) -> List[str]:
        struct = {"{", "}", "^", "_", " ", r"\frac", r"\left", r"\right"}
        return sorted({t for t in hc.tokens(latex) if t not in struct
                       and self.bank.source_of(t) == "fallback"})

    def line_ink(self, box: hc.Box, cap: float, plan=None,
                 max_width: Optional[float] = None) -> List[np.ndarray]:
        """Generate a line once, then apply its shared, bounded writing gesture.

        Fractions, numbers and functions inherit the same slope and slow bow;
        glyphs do not each receive an unrelated page rotation. Placement and
        collision checking still use the resulting actual ink bounds.
        """
        scale = plan.size_scale if plan is not None else 1.0
        ink = self.draw(box, 0, 0, cap * scale)
        if not ink:
            return ink
        points = np.concatenate(ink)
        left, right = float(points[:, 0].min()), float(points[:, 0].max())
        width = max(right-left, 1e-6)
        if plan is not None:
            centre = (left+right)/2
            transformed = []
            for polygon in ink:
                p = polygon.copy()
                u = (p[:, 0]-left)/width
                p[:, 1] += plan.slope*(p[:, 0]-centre) + plan.bow_em*cap*4*u*(1-u)
                transformed.append(p)
            ink = transformed
        if max_width is not None and width > max_width > 0:
            # A long line can exhaust its space before any natural residual is
            # applied. Clamp the whole gesture uniformly, never squeeze only a
            # numeral or break a fraction's internal alignment.
            ink = [p * (max_width/width) for p in ink]
        return ink

    def diagnostics(self, report: dict) -> None:
        stats = self.bank.varier.stats if self.bank.varier is not None else {}
        failures = self.bank.variation_failures + stats.get("fallbacks", 0)
        supplemental_banks = self.bank.function_banks + self.bank.chunk_banks
        function_stats = [b.varier.stats for b in supplemental_banks if b.varier is not None]
        failures += sum(b.variation_failures for b in supplemental_banks)
        failures += sum(s.get("fallbacks", 0) for s in function_stats)
        report["engine"] = {"method": "reviewed outlines with bounded variation; no trained model",
                            "profile": self.bank.profile_name,
                            "sample_libraries": self.bank.profile_files,
                            "source_isolation": True,
                            "prepared_samples": stats.get("prepared", 0) + sum(s.get("prepared", 0) for s in function_stats),
                            "function_sample_sources": self.bank.function_uses.copy(),
                            "context_chunk_sources": self.bank.chunk_uses.copy(),
                            "neighbor_selection": "bounded adjacent ink-width compatibility within approved sample bags",
                            "rhythm": {"profile": self.rhythm.profile_name,
                                       "source": self.rhythm.config.get('source'),
                                       "rendered_components": ["size", "slope", "bow", "spacing", "margin"],
                                       "pressure_scale_applied": False,
                                       "human_equivalence_established": False},
                            "variation_fallbacks": failures}
        if failures:
            report["warnings"].append("Some samples could not receive structural variation; their original ink was preserved")


MIN_CAP = 2.0 * PT                     # smaller than this stops being readable
PAD = 2.0                              # points kept clear inside a slot


def size_for(hand: Hand, box: hc.Box, w: float, h: float) -> Tuple[float, bool]:
    """Cap height for one line in a w x h space: their natural size unless it
    does not fit, then down to the smallest that still reads. Returns
    (cap, fits) -- fits=False means it was clamped and will overrun."""
    by_h = (h - PAD) / max(box.ascent + box.descent, 1e-6)
    by_w = (w - 2 * PAD) / max(box.width, 1e-6)
    cap = min(hand.natural, by_h, by_w)
    floor = min(hand.natural, MIN_CAP)
    return (max(cap, floor), cap >= floor)


def wrap(hand: Hand, latex: str, width: float, cap: float) -> List[str]:
    """Wrap prose at words and long maths at top-level relations/operations.

    Fractions, scripts, text groups and parenthesised expressions stay intact.
    A continuation keeps its operator, so no term or equality is dropped.
    """
    # Only a single prose group can use word wrapping. A greedy body also
    # matched mixed lines such as \text{Let }r\text{ cm}, then split their
    # braces as words and sent malformed expressions to the typesetter.
    m = re.fullmatch(r"\s*\\text\{([^{}]*)\}\s*", latex, re.S)
    if not m:
        if hand.measure(latex, commit=False).width * cap <= width - 2 * PAD:
            return [latex]
        breaks, brace, paren, bracket = [], 0, 0, 0
        for token in hc._TOKEN_RE.finditer(latex):
            t = token.group()
            if t == "{": brace += 1
            elif t == "}": brace -= 1
            elif not brace:
                if t == "(": paren += 1
                elif t == ")": paren -= 1
                elif t == "[": bracket += 1
                elif t == "]": bracket -= 1
                elif not paren and not bracket and token.start() > 0 and t in hc.RELATION | {"+", "-", r"\pm"}:
                    before = latex[:token.start()].rstrip()
                    # A sign in a script or following another operation is unary.
                    if before and before[-1] not in "^_+-=<>*/":
                        breaks.append(token.start())
        if not breaks:
            return [latex]
        result, start = [], 0
        while start < len(latex):
            prefix = r"\quad " if result else ""
            rest = latex[start:].strip()
            if hand.measure(prefix + rest, commit=False).width * cap <= width - 2 * PAD:
                result.append(prefix + rest)
                break
            candidates = [p for p in breaks if p > start]
            if not candidates:
                result.append(prefix + rest)
                break
            lo, hi, best = 0, len(candidates) - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                trial = prefix + latex[start:candidates[mid]].strip()
                if hand.measure(trial, commit=False).width * cap <= width - 2 * PAD:
                    best, lo = candidates[mid], mid + 1
                else:
                    hi = mid - 1
            # An indivisible first term still receives the normal fit warning.
            cut = best if best is not None else candidates[0]
            result.append(prefix + latex[start:cut].strip())
            start = cut
        return result
    words, out, cur = m.group(1).split(), [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if hand.measure(r"\text{%s}" % trial, commit=False).width * cap <= width - 2 * PAD or not cur:
            cur = trial
        else:
            out.append(r"\text{%s}" % cur)
            cur = word
    if cur:
        out.append(r"\text{%s}" % cur)
    return out


def fill_slot(hand: Hand, slot: Slot, lines: List[str], report: dict,
              top_align: bool = False) -> List[np.ndarray]:
    """Write `lines` inside one slot, stacked, sized so they all fit."""
    x, y, w, h = slot.box
    cap = hand.natural
    # Printed header rules are often much shallower than answer spaces.  Permit
    # a compact but still legible name/id there; answer working retains the
    # normal 2 mm floor.
    floor_cap = min(hand.natural, (1.5 * PT if slot.kind == "field" else MIN_CAP))
    profile = hand.bank.layout_profile
    row_gap_em = profile.get("row_gap_em", .60)
    def indent(piece):
        return (min(profile.get("continuation_indent_pt", 0), w * .08)
                if slot.kind != "field" and piece.lstrip().startswith("=") else 0)
    laid: List[Tuple[str, hc.Box]] = []
    for _ in range(3):                                   # shrink, re-wrap, repeat
        laid, over = [], False
        for line in lines:
            for piece in wrap(hand, line, w-indent(line), cap):
                b = hand.measure(piece, commit=False)
                laid.append((piece, b))
                over |= b.width * cap + indent(piece) > w - 2 * PAD
        need = sum(b.ascent + b.descent for _, b in laid) * cap + (len(laid) - 1) * row_gap_em * cap
        if not over and need <= h - PAD:
            break
        room = (h - PAD) / max(need / cap, 1e-6)
        widest = max((b.width + indent(piece)/cap for piece, b in laid), default=1.0)
        cap = max(floor_cap, min(cap * 0.92, room, (w - 2 * PAD) / widest))
        if cap <= floor_cap:
            break
    if not laid:
        report.update(lines_written=0, used_h=0.0, cap_mm=round(cap / PT, 2))
        return []
    # Commit only the pieces that will actually be written, after wrapping ends.
    laid = [(piece, hand.measure(piece)) for piece, _ in laid]
    widest = max((b.width + indent(piece)/cap for piece, b in laid), default=1.0)
    height = sum(b.ascent + b.descent for _, b in laid) + max(0, len(laid) - 1) * row_gap_em
    cap = max(floor_cap,
              min(cap, (w - 2 * PAD) / max(widest, 1e-6), (h - 2 * PAD) / max(height, 1e-6)))
    # A block carries correlated line style. Fields remain neutral; their tight
    # printed baselines are functional constraints rather than writing rhythm.
    writer = (hand.rhythm.block(["slot", slot.page, slot.label, list(slot.box)])
              if slot.kind != "field" else None)
    plans = [writer.plan(piece, cap, i, row_gap_em*cap,
                         available_slack_x=max(0., w-2*PAD-indent(piece)-b.width*cap)/2)
             if writer is not None else None for i,(piece,b) in enumerate(laid)]
    # Generate each final row once. Only position/scale these same polygons
    # during fitting: a fit retry must not choose different samples or pressure.
    drawn = [(hand.line_ink(b,cap,plan=plan,max_width=w-2*PAD-indent(piece))
              if plan is not None else hand.draw(b,0,0,cap))
             for (piece,b),plan in zip(laid,plans)]
    bounds = []
    for ink in drawn:
        pts = np.concatenate(ink) if ink else np.zeros((1,2))
        bounds.append((pts.min(0), pts.max(0)))
    gaps = [plan.clear_gap_pt if plan is not None else row_gap_em*cap for plan in plans]
    need_h = sum(high[1]-low[1] for low, high in bounds) + sum(gaps[1:])
    factors = [(h-2*PAD)/max(need_h,1e-6)]
    factors += [(w-2*PAD-indent(piece))/max(high[0]-low[0],1e-6)
                for (piece,_),(low,high) in zip(laid,bounds)]
    factor = max(floor_cap/cap, min(1.0, *factors))
    if factor < 1:
        drawn = [[p*factor for p in ink] for ink in drawn]
        bounds = [(low*factor,high*factor) for low,high in bounds]
        gaps = [gap*factor for gap in gaps]
        cap *= factor
    polys: List[np.ndarray] = []
    edge_tolerance = 0.3 if slot.kind == "field" else 0.1
    cursor = y + PAD
    previous_bottom = None
    for i, (piece, b) in enumerate(laid):
        low, high = bounds[i]
        if len(laid) == 1 and not top_align:
            # One line sits on the slot's floor, like writing on a ruled line.
            ink_top = y+h-PAD-(high[1]-low[1])
        else:
            ink_top = cursor if previous_bottom is None else previous_bottom+gaps[i]
        actual_width = high[0]-low[0]
        plan = plans[i]
        residual = plan.dx_pt*factor if plan is not None else 0.
        # Give the block a small margin reserve so negative as well as positive
        # residuals survive, without pushing a line outside its answer region.
        reserve = (min(.22*cap,max(0.,w-2*PAD-indent(piece)-actual_width)/2)
                   if plan is not None and hand.variation else 0.)
        target_left = x+PAD+indent(piece)+reserve+residual
        target_left = max(x+PAD,min(x+w-PAD-actual_width,target_left))
        shift = np.array([target_left-low[0],ink_top-low[1]])
        placed = [p+shift for p in drawn[i]]
        polys += placed
        ink_bottom = ink_top + high[1]-low[1]
        previous_bottom = ink_bottom
        cursor = ink_bottom + gaps[i]
        if plan is not None:
            report.setdefault("rhythm",[]).append({
                "text":piece,"row":i,"plan":plan.as_dict(),
                "ink_bounds":[float(target_left),float(ink_top),
                              float(target_left+actual_width),float(ink_bottom)],
                "actual_clear_gap_pt":float(gaps[i]) if i else None,
                "fit_scale":float(factor)})
        report["used_h"] = float(max(report.get("used_h", 0.0),
                                     ink_bottom-y+PAD))
        if (ink_top < y-edge_tolerance or ink_bottom > y+h+edge_tolerance):
            report.setdefault("warnings", []).append(
                f"{slot.label or slot.kind} slot too short: '{_short(piece)}' extends outside it")
        if high[0]-low[0]+indent(piece) > w-2*PAD+1:
            report.setdefault("warnings", []).append(
                f"{slot.label or slot.kind} slot too narrow: '{_short(piece)}' overruns by "
                f"{b.width * cap - w + 2 * PAD:.0f}pt")
    report["cap_mm"] = round(float(cap) / PT, 2)
    report["lines_written"] = len(laid)
    miss = sorted({m for _, b in laid for m in b.missing})
    if miss:
        report["missing"] = miss
        report.setdefault("warnings", []).append(
            f"cannot draw {', '.join(miss)} -- written as a dashed box")
    return polys


def _short(s: str, n: int = 40) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


# ------------------------------------------------------------- sheet filling --
def assign(slots: List[Slot], items: List[Item]) -> List[Tuple[Item, Optional[Slot]]]:
    """Answer -> slot. An explicit slot index wins; then a printed label that
    matches the answer's id; then the next free slot in reading order."""
    plan: List[Tuple[Item, Optional[Slot]]] = []
    free = [s for s in slots if not s.field]     # the sheet's own Name:/Class: blanks
    for it in items:
        chosen = None
        if it.slot is not None:
            if 0 <= it.slot < len(slots) and slots[it.slot].used_by is None:
                chosen = slots[it.slot]
            else:
                plan.append((it, None))
                continue
        if chosen is None and _norm(it.id):
            chosen = next((s for s in free
                           if s.used_by is None and _norm(s.label) == _norm(it.id)), None)
        if chosen is None:
            chosen = next((s for s in free if s.used_by is None), None)
        if chosen is not None:
            chosen.used_by = it.id
        plan.append((it, chosen))
    return plan




def write_sheet(pdf: str, answers: str, out: str, seed: int = 0, ink: str = INK,
                cap_mm: Optional[float] = None, preview: Optional[str] = None,
                variation: float = 0.65, style: str = "generated") -> dict:
    import fitz
    doc = fitz.open(pdf)
    header, items = load_answers(answers)
    slots = detect_slots(doc)
    hand = Hand(seed=seed, ink=ink, cap_mm=cap_mm, variation=variation, style=style)
    report = {"mode": "sheet", "pdf": os.path.basename(pdf), "pages": len(doc),
              "slots_found": len(slots), "filled": [], "warnings": [],
              "seed": seed, "variation": variation, "style": style}
    per_page: Dict[int, List[np.ndarray]] = {}
    for slot in slots:                         # the sheet's own Name: / Class: blanks
        value = _header_value(header, slot.field)
        if not value:
            continue
        entry = {"id": slot.field, "slot": slots.index(slot), "page": slot.page,
                 "kind": "header"}
        per_page.setdefault(slot.page, []).extend(
            fill_slot(hand, slot, [r"\text{%s}" % value], entry))
        report["warnings"] += [f"{slot.field}: {m}" for m in entry.pop("warnings", [])]
        slot.used_by = slot.field
        report["filled"].append(entry)
    for it, slot in assign(slots, items):
        entry = {"id": it.id, "lines": len(it.lines)}
        if slot is None:
            entry["slot"] = None
            if it.slot is not None:
                report["warnings"].append(
                    f"'{it.id}': requested slot {it.slot} does not exist or is already occupied")
            else:
                report["warnings"].append(f"no room left on the sheet for '{it.id}'")
            report["filled"].append(entry)
            continue
        polys = fill_slot(hand, slot, it.lines, entry, top_align=bool(it.figure)) if it.lines else []
        report["warnings"] += [f"'{it.id}': {m}" for m in entry.pop("warnings", [])]
        if it.figure:
            # Under the working, in what is left of the slot.
            x, y, w, h = slot.box
            used = float(entry.pop("used_h", 0.0)) + (8.0 if polys else PAD)
            if h - used <= 2 * PAD:
                report["warnings"].append(f"'{it.id}': no room remains for the sketch in this slot")
                entry["figure"] = {"skipped": True}
            else:
                area = (x + PAD, y + used, w - 2 * PAD, h - used - PAD)
                fp, finfo = hw_draw.draw(it.figure, hand, area, seed=seed + len(report["filled"]))
                polys += fp
                entry["figure"] = finfo
                report["warnings"] += [f"'{it.id}': {m}" for m in finfo.get("warnings", [])]
                if finfo["scaled"] < 0.55:
                    report["warnings"].append(f"'{it.id}': the sketch was shrunk to "
                                              f"{finfo['scaled']:.0%} to fit the space")
        per_page.setdefault(slot.page, []).extend(polys)
        entry.update(slot=slots.index(slot), page=slot.page, kind=slot.kind,
                     label=slot.label)
        bor = sorted({b for line in it.lines for b in hand.borrowed(line)})
        if bor:
            entry["borrowed"] = bor
        report["filled"].append(entry)
    _stamp(doc, per_page, ink)
    doc.save(out)
    if preview:
        doc[0].get_pixmap(dpi=150).save(preview)
        report["preview"] = preview
    doc.close()
    report["out"] = out
    hand.diagnostics(report)
    return report


def _header_value(header: Dict[str, str], field: str) -> str:
    """What to write on a printed 'Name: ____' -- from the answers file's header."""
    return str(header.get(field, "")) if field else ""


def _stamp(doc, per_page: Dict[int, List[np.ndarray]], ink: str) -> None:
    colour = _rgb(ink)
    for pno, polys in per_page.items():
        shape = doc[pno].new_shape()
        for p in polys:
            if len(p) >= 3:
                shape.draw_polyline([tuple(map(float, q)) for q in p] + [tuple(map(float, p[0]))])
        shape.finish(color=None, fill=colour, fill_opacity=0.92, closePath=True)
        shape.commit()


# --------------------------------------------------------- blank paper mode --
RULE_STEP = 8.0 * PT                   # ruled paper: 8 mm, like the writer's own
MARGIN = 20.0 * PT


def write_page(answers: str, out: str, seed: int = 0, ink: str = INK,
               cap_mm: Optional[float] = None, ruled: bool = True,
               preview: Optional[str] = None,
               variation: float = 0.65, style: str = "generated") -> dict:
    """A full answer sheet on blank paper: header, then every answer under its
    own question number, wrapped and paginated."""
    import fitz
    header, items = load_answers(answers)
    hand = Hand(seed=seed, ink=ink, cap_mm=cap_mm, variation=variation, style=style)
    W, H = A4
    doc = fitz.open()
    pages: List[List[np.ndarray]] = []
    polys: List[np.ndarray] = []
    y = MARGIN + RULE_STEP
    report = {"mode": "page", "items": len(items), "filled": [], "warnings": [],
              "seed": seed, "variation": variation, "style": style}
    bottom = MARGIN
    first_rule = MARGIN + RULE_STEP
    limit = H - MARGIN

    def newpage():
        nonlocal polys, y, bottom
        pages.append(polys)
        polys, y, bottom = [], first_rule, MARGIN

    def on_grid(value):
        if not ruled:
            return value
        return first_rule + max(0, math.ceil((value - first_rule) / RULE_STEP - 1e-8)) * RULE_STEP

    def record_page(entry):
        pno = len(pages)
        if "page" not in entry:
            entry["page"] = pno
        if pno not in entry.setdefault("pages", []):
            entry["pages"].append(pno)
        if pno != entry["page"]:
            entry.setdefault("continued_on", pno)

    def missing(box, entry):
        if box.missing:
            old = set(entry.get("missing", []))
            new = set(box.missing) - old
            entry["missing"] = sorted(old | set(box.missing))
            if new:
                report["warnings"].append(
                    f"'{entry.get('id', 'header')}': cannot draw {', '.join(sorted(new))} -- written as a dashed box")

    def dimensions(box):
        pieces = [p for p in box.strokes + box.fills + box.ph if len(p)]
        if pieces:
            pts = np.concatenate(pieces)
            left = min(0.0, float(pts[:, 0].min()))
            right = max(box.width, float(pts[:, 0].max()))
            ascent = max(box.ascent, -float(pts[:, 1].min()))
            descent = max(box.descent, float(pts[:, 1].max()))
            return left, right, ascent, descent
        return 0.0, box.width, box.ascent, box.descent

    def line_metrics(box, width, label=None, label_cap=0):
        left, right, ascent, descent = dimensions(box)
        # Reserve a pen radius too: the centre line's bounds are not its ink bounds.
        pen_room = hand.pen / hand.natural
        cap = min(hand.natural, (width - 2 * PAD) / max(right - left + pen_room, 1e-6),
                  (limit - MARGIN - RULE_STEP) / max(ascent + descent + pen_room, 1e-6))
        above, below = ascent * cap + PAD, descent * cap + PAD
        if label is not None:
            above = max(above, label.ascent * label_cap + PAD)
            below = max(below, label.descent * label_cap + PAD)
        return left, cap, above, below

    def prepare_line(box, width, text="", writer=None, row=0, label=None, label_cap=0):
        _,cap,_,_ = line_metrics(box,width,label,label_cap)
        plan = (writer.plan(text,cap,row,
                            hand.bank.layout_profile.get("row_gap_em",.60)*cap,
                            available_slack_x=max(0.,width-2*PAD-box.width*cap)/2)
                if writer is not None else None)
        ink = hand.line_ink(box,cap,plan=plan,max_width=width-2*PAD)
        pts = np.concatenate(ink) if ink else np.zeros((1,2))
        low,high = pts.min(0),pts.max(0)
        above,below = max(0.,-float(low[1])),max(0.,float(high[1]))
        if label is not None:
            above=max(above,label.ascent*label_cap+PAD)
            below=max(below,label.descent*label_cap+PAD)
        return {"box":box,"text":text,"cap":cap,"plan":plan,"ink":ink,
                "low":low,"high":high,"above":above,"below":below,
                "gap":plan.clear_gap_pt if plan is not None else hand.natural*.6}

    def line_baseline(start_y,start_bottom,prepared):
        if ruled:
            return max(start_y,on_grid(start_bottom+prepared["above"]+PAD))
        return max(start_y,start_bottom+prepared["above"]+prepared["gap"])

    def put_line(box, x, width, entry, label=None, label_cap=0, text="", prepared=None):
        nonlocal polys, y, bottom
        p = prepared or prepare_line(box,width,text,label=label,label_cap=label_cap)
        cap,above,below = p["cap"],p["above"],p["below"]
        if cap < min(hand.natural, MIN_CAP) - 0.01:
            report["warnings"].append(
                f"'{entry.get('id', 'header')}': a line was reduced to {cap / PT:.2f} mm to fit; split long formulas")
        baseline = line_baseline(y,bottom,p)
        if baseline + below > limit:
            newpage()
            baseline = line_baseline(y,bottom,p)
        if label is not None:
            polys += hand.draw(label, MARGIN, baseline, label_cap)
            missing(label, entry)
        actual_width=float(p["high"][0]-p["low"][0])
        residual=p["plan"].dx_pt if p["plan"] is not None else 0.
        reserve=(min(.22*cap,max(0.,width-2*PAD-actual_width)/2)
                 if p["plan"] is not None and hand.variation else 0.)
        target_left=max(x+PAD,min(x+width-PAD-actual_width,x+PAD+reserve+residual))
        shift=np.array([target_left-p["low"][0],baseline])
        polys += [polygon+shift for polygon in p["ink"]]
        record_page(entry)
        missing(box, entry)
        if p["plan"] is not None:
            entry.setdefault("rhythm",[]).append({
                "text":text,"plan":p["plan"].as_dict(),"baseline_pt":float(baseline),
                "page":len(pages),"ink_bounds":[float(target_left),float(baseline+p["low"][1]),
                float(target_left+actual_width),float(baseline+p["high"][1])],
                "actual_clear_gap_pt":float(baseline+p["low"][1]-bottom)})
        bottom, y = baseline + below, baseline + RULE_STEP if ruled else baseline
        return cap

    head = " ".join(str(header[k]) for k in ("name", "id", "course", "date") if header.get(k))
    if head:
        head_report = {"id": "header", "lines_written": 0}
        for piece in wrap(hand, r"\text{%s}" % head, W - 2 * MARGIN, hand.natural):
            cap = put_line(hand.measure(piece), MARGIN, W - 2 * MARGIN, head_report,text=piece)
            head_report["lines_written"] += 1
            head_report["cap_mm"] = round(cap / PT, 2)
        report["header"] = head_report
        y += RULE_STEP

    for it in items:
        entry = {"id": it.id, "lines_written": 0}
        label = hand.measure(r"\text{%s}" % it.id) if it.id else None
        label_cap = min(hand.natural, (W - 2 * MARGIN) * 0.3 / max(label.width, 1e-6)) if label else 0.0
        indent = MARGIN + (label.width * label_cap + 8 if label else 0)
        width = W - indent - MARGIN
        writer=hand.rhythm.block(["answer",it.id,len(report["filled"])],ruled=ruled)
        pieces=[piece for line in it.lines for piece in wrap(hand,line,width,hand.natural)]
        boxes=[hand.measure(piece) for piece in pieces]
        prepared=[prepare_line(box,width,piece,writer,i,label if i==0 else None,label_cap)
                  for i,(piece,box) in enumerate(zip(pieces,boxes))]

        def item_end(start_y, start_bottom):
            # Keep an answer and its figure together when they fit on one page.
            # These are the actual measured boxes, so the preflight consumes no
            # additional random choices or glyph samples.
            for p in prepared:
                baseline=line_baseline(start_y,start_bottom,p)
                start_bottom,start_y=baseline+p["below"],baseline+RULE_STEP if ruled else baseline
            if it.figure:
                fw, fh = it.figure.get("size", (60.0, 45.0))
                need = min(fh * PT * min(1.0, width / (fw * PT)), limit - first_rule)
                top = max(start_bottom + RULE_STEP * 0.35, start_y - hand.natural)
                if not boxes and label is not None:
                    baseline = max(start_y, on_grid(start_bottom + label.ascent * label_cap + PAD))
                    top = max(top, baseline - label.ascent * label_cap)
                return top + need
            return start_bottom

        if polys and item_end(y, bottom) > limit and item_end(first_rule, MARGIN) <= limit:
            newpage()
        first = True
        for b,piece,p in zip(boxes,pieces,prepared):
            cap = put_line(b, indent, width, entry, label if first else None, label_cap,
                           text=piece,prepared=p)
            first = False
            entry["lines_written"] += 1
            mm = round(float(cap) / PT, 2)
            entry["cap_mm"] = min(entry.get("cap_mm", mm), mm)
        if it.figure:
            fw, fh = it.figure.get("size", (60.0, 45.0))
            width = W - indent - MARGIN
            need = min(fh * PT * min(1.0, width / (fw * PT)), limit - first_rule)
            top = max(bottom + RULE_STEP * 0.35, y - hand.natural)
            if top + need > limit and polys:
                newpage()
                top = first_rule
            if first and label is not None:
                baseline = max(y, on_grid(bottom + label.ascent * label_cap + PAD))
                polys += hand.draw(label, MARGIN, baseline, label_cap)
                missing(label, entry)
                top = max(top, baseline - label.ascent * label_cap)
            fp, finfo = hw_draw.draw(it.figure, hand,
                                     (indent, top, width, max(PAD, min(need, limit - top))),
                                     seed=seed + len(report["filled"]))
            polys += fp
            entry["figure"] = finfo
            record_page(entry)
            report["warnings"] += [f"'{it.id}': {m}" for m in finfo.get("warnings", [])]
            if finfo["scaled"] < 0.55:
                report["warnings"].append(f"'{it.id}': the sketch was shrunk to {finfo['scaled']:.0%} to fit the page")
            bottom = finfo.get("ink_bounds", [0, 0, 0, top + need])[3]
            y = on_grid(bottom + RULE_STEP * 0.5)
            first = False
        if first and label is not None:
            put_line(hc.empty(0), indent, W - indent - MARGIN, entry, label, label_cap)
        entry.setdefault("page", len(pages))
        bor = sorted({t for line in it.lines for t in hand.borrowed(line)})
        if bor:
            entry["borrowed"] = bor
        report["filled"].append(entry)
        y += RULE_STEP                             # a blank line between answers
        if not ruled:
            y=max(y,bottom+hand.natural+RULE_STEP*.6)
    pages.append(polys)

    for page_polys in pages:
        page = doc.new_page(width=W, height=H)
        if ruled:
            shape = page.new_shape()
            yy = MARGIN + RULE_STEP
            while yy < H - MARGIN:
                shape.draw_line((MARGIN * 0.7, yy), (W - MARGIN * 0.7, yy))
                yy += RULE_STEP
            shape.finish(color=(0.79, 0.84, 0.91), width=0.5)
            shape.commit()
    _stamp(doc, dict(enumerate(pages)), ink)
    doc.save(out)
    if preview:
        doc[0].get_pixmap(dpi=150).save(preview)
        report["preview"] = preview
    report["pages"] = len(pages)
    report["out"] = out
    doc.close()
    hand.diagnostics(report)
    return report


# ---------------------------------------------------------------------- CLI --
SCHEMA = {
    "header": {"name": "Lou Sio Tong", "id": "DC12345", "course": "ECEN1008 HW1",
               "date": "2026-09-20"},
    "items": [
        {"id": "1(a)", "lines": [r"v = \frac{24.8}{3.2} = 7.75 m s^{-1}",
                                 r"\text{So the speed is 7.75 m/s.}"]},
        {"id": "1(b)", "lines": [r"E = \frac{1}{2} m v^{2} = 1.2 \times 10^{3} J"],
         "slot": 4},
        {"id": "2", "lines": [r"f^{\prime}(x) = 4x - 3x^{2}"],
         "figure": {"size": [80, 50], "draw": [
             {"axes": {"x": [-1, 2], "y": [-2, 2], "xlabel": "x", "ylabel": "y",
                       "xticks": [1, 2]}},
             {"plot": {"expr": "4*x - 3*x**2", "label": "f'(x)"}},
             {"point": {"at": [0.67, 1.33], "label": "max"}}]}},
        {"id": "3", "lines": [r"\text{Forces on the block:}"],
         "figure": {"size": [70, 50], "draw": [
             {"rect": {"at": [-0.5, -0.5], "size": [1, 1]}},
             {"arrow": {"from": [0, 0], "to": [0, 1.6], "label": "N"}},
             {"arrow": {"from": [0, 0], "to": [0, -1.6], "label": "W"}}]}},
    ],
}


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("mode", choices=["sheet", "page", "slots", "schema"])
    ap.add_argument("--pdf", help="the worksheet (sheet / slots mode)")
    ap.add_argument("--answers", help="answers JSON (see schema mode)")
    ap.add_argument("--out", help="output PDF")
    ap.add_argument("--preview", help="also write a PNG of the first page")
    ap.add_argument("--seed", type=int, default=0, help="varies the hand; same seed, same page")
    ap.add_argument("--variation", type=float, default=0.65,
                    help="handwriting variation from 0 (minimal) to 1.6 (expressive)")
    ap.add_argument("--style", choices=("generated", "personal", "balanced"), default="generated",
                    help="isolated handwriting inventory; balanced is a legacy personal alias")
    ap.add_argument("--ink", default=INK)
    ap.add_argument("--cap-mm", type=float, default=None,
                    help="override the writing size (default: the writer's own)")
    ap.add_argument("--plain", action="store_true", help="page mode: no ruled lines")
    a = ap.parse_args(argv)

    if a.mode == "schema":
        print(json.dumps(SCHEMA, indent=2))
        return 0
    if a.mode == "slots":
        import fitz
        if not a.pdf:
            ap.error("slots needs --pdf")
        with fitz.open(a.pdf) as doc:
            slots = detect_slots(doc)
            print(json.dumps({"pdf": os.path.basename(a.pdf), "pages": len(doc),
                              "slots": [s.as_json(i) for i, s in enumerate(slots)]}, indent=2))
        return 0
    if not a.answers or not a.out:
        ap.error(f"{a.mode} needs --answers and --out")
    if a.mode == "sheet":
        if not a.pdf:
            ap.error("sheet needs --pdf")
        rep = write_sheet(a.pdf, a.answers, a.out, seed=a.seed, ink=a.ink,
                          cap_mm=a.cap_mm, preview=a.preview,
                          variation=a.variation, style=a.style)
    else:
        rep = write_page(a.answers, a.out, seed=a.seed, ink=a.ink, cap_mm=a.cap_mm,
                         ruled=not a.plain, preview=a.preview,
                         variation=a.variation, style=a.style)
    # default=float: sizes come out of numpy, and a report that cannot be printed
    # is worse than one with a float where an int would do.
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=float))
    return 1 if rep.get("warnings") else 0


def main(argv=None) -> int:
    try:
        return _main(argv)
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc), "warnings": []}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
