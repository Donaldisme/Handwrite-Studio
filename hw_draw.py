#!/usr/bin/env python3
"""Hand-drawn figures: the sketches physics and maths questions ask for.

Graphs, axes, vectors, free-body diagrams and plain geometry, drawn with the
same pen as the writing -- lines that bow a little, corners that overshoot, a
circle that does not quite close. Used by hw_write; a figure is described in the
answers file and lands in the same slot an answer would.

A figure is a list of elements in one coordinate system:

  {"size": [60, 45],
   "draw": [{"axes":  {"x": [-1, 3], "y": [-2, 5], "xlabel": "x", "ylabel": "y"}},
            {"plot":  {"expr": "4*x - 3*x**2", "label": "f'(x)"}},
            {"point": {"at": [0.67, 1.33], "label": "max"}},
            {"arrow": {"from": [0, 0], "to": [2, 3], "label": "v"}},
            {"circle": {"at": [1, 1], "r": 0.8}},
            {"text":  {"at": [1, 4], "text": "N"}}]}

With an `axes` element every coordinate is in data units; without one they are
figure units and the drawing is scaled to fit whatever box it is given.
"""
from __future__ import annotations

import ast
import math
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import hw_compose as hc

Poly = np.ndarray

# What a plotted expression may use. No builtins, no attribute access, no calls
# beyond these -- an answers file comes from another agent, not from a person.
SAFE = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "sqrt": math.sqrt,
        "exp": math.exp, "log": math.log, "log10": math.log10, "abs": abs,
        "pi": math.pi, "e": math.e, "asin": math.asin, "acos": math.acos,
        "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
        "floor": math.floor, "ceil": math.ceil, "min": min, "max": max}
EXPR_OK = re.compile(r"^[0-9xX+\-*/(). ,^a-z_]*$")


def _f(expr: str):
    """A one-variable function from a restricted expression."""
    if not isinstance(expr, str) or len(expr) > 500 or not EXPR_OK.fullmatch(expr):
        raise ValueError(f"unsafe expression: {expr!r}")
    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid plot expression: {expr!r}") from exc
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
               ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div,
               ast.Pow, ast.Mod, ast.UAdd, ast.USub)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("plot expressions support arithmetic and named maths functions only")
        if isinstance(node, ast.Name) and node.id not in SAFE and node.id != "x":
            raise ValueError(f"expression may not use {node.id!r}")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                or node.func.id not in SAFE or not callable(SAFE[node.func.id]) or node.keywords):
            raise ValueError("plot expressions may call only the supported maths functions")
        if isinstance(node, ast.Constant) and (not isinstance(node.value, (int, float))
                or isinstance(node.value, bool) or abs(node.value) > 1e100):
            raise ValueError("plot expression constants must be finite numbers")
        # Floating arithmetic prevents huge integer exponentiation from occupying
        # the renderer. Domain errors and overflow simply split the plotted curve.
        if isinstance(node, ast.Constant):
            node.value = float(node.value)
    code = compile(tree, "<plot>", "eval")

    def fn(x):
        try:
            return float(eval(code, {"__builtins__": {}}, {**SAFE, "x": x}))
        except Exception:
            return math.nan
    return fn


KINDS = {"axes", "plot", "arrow", "vector", "segment", "line", "dashed",
         "polygon", "rect", "circle", "point", "angle", "text"}


def _number(value, name: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return float(value)


def _pair(value, name: str, positive: bool = False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    return tuple(_number(v, name, positive) for v in value)


def validate_spec(spec: dict) -> None:
    """Reject incomplete figures with a useful error instead of silently omitting ink."""
    if not isinstance(spec, dict):
        raise ValueError("figure must be an object")
    size = _pair(spec.get("size", [60, 45]), "size", positive=True)
    items = spec.get("draw", [])
    if not isinstance(items, list):
        raise ValueError("draw must be a list")
    axes = [el["axes"] for el in items if isinstance(el, dict) and "axes" in el]
    if spec.get("axes") is not None:
        axes.append(spec["axes"])
    if len(axes) > 1:
        raise ValueError("a figure can contain only one set of axes")
    if spec.get("axes") is not None:
        items = [{"axes": spec["axes"]}] + items
    for i, element in enumerate(items):
        if not isinstance(element, dict) or len(element) != 1:
            raise ValueError(f"draw[{i}] must contain one drawing element")
        kind, arg = next(iter(element.items()))
        if kind not in KINDS:
            raise ValueError(f"unknown drawing element {kind!r}")
        if not isinstance(arg, dict):
            raise ValueError(f"{kind} must be an object")
        required = {"arrow": ["to"], "vector": ["to"], "segment": ["from", "to"],
                    "line": ["from", "to"], "dashed": ["from", "to"],
                    "polygon": ["points"], "point": ["at"], "text": ["at", "text"],
                    "angle": ["from_deg", "to_deg"]}.get(kind, [])
        for key in required:
            if key not in arg:
                raise ValueError(f"{kind} requires {key}")
        for key in ("at", "from", "to"):
            if key in arg and kind != "plot":
                _pair(arg[key], f"{kind}.{key}")
        for key in ("head", "r", "scale"):
            if key in arg:
                _number(arg[key], f"{kind}.{key}", positive=True)
        if "size" in arg:
            _pair(arg["size"], f"{kind}.size", positive=True)
        if arg.get("align", "left") not in ("left", "right", "center"):
            raise ValueError(f"{kind}.align must be left, center, or right")
        for key in ("text", "label", "xlabel", "ylabel"):
            if key in arg and not isinstance(arg[key], str):
                raise ValueError(f"{kind}.{key} must be text")
        if "points" in arg:
            points = arg["points"]
            minimum = 3 if kind == "polygon" else 2
            if not isinstance(points, list) or len(points) < minimum:
                raise ValueError(f"{kind}.points requires at least {minimum} points")
            for point in points:
                _pair(point, f"{kind}.points")
        if kind == "plot":
            if ("expr" in arg) == ("points" in arg):
                raise ValueError("plot requires either expr or points")
            if "expr" in arg:
                _f(arg["expr"])
            for key in ("from", "to"):
                if key in arg:
                    _number(arg[key], f"plot.{key}")
        if kind == "angle":
            _number(arg["from_deg"], "angle.from_deg")
            _number(arg["to_deg"], "angle.to_deg")
        if kind == "axes":
            for key in ("x", "y"):
                lo, hi = _pair(arg.get(key, [0, 1]), f"axes.{key}")
                if lo >= hi:
                    raise ValueError(f"axes.{key} must be an increasing range")
            margin = _number(arg.get("margin", 7), "axes.margin")
            if margin < 0 or margin * 2 >= min(size):
                raise ValueError("axes.margin must leave space inside the figure")
            for key in ("xticks", "yticks"):
                if not isinstance(arg.get(key, []), list):
                    raise ValueError(f"axes.{key} must be a list")
                for tick in arg.get(key, []):
                    _number(tick, f"axes.{key}")


# ------------------------------------------------------------------ strokes --
def hand_path(points: Sequence[Sequence[float]], rng: random.Random,
              step: float = 0.6, wobble: float = 0.09, bow: float = 0.16) -> Poly:
    """A drawn line through `points` (page units, mm-ish): resampled, bowed and
    wobbled the way a hand draws, and slowed into its corners."""
    p = np.asarray(points, float)
    if len(p) < 2:
        return p.reshape(-1, 2)
    p = p + np.array([[rng.gauss(0, wobble * 0.5), rng.gauss(0, wobble * 0.5)]
                      for _ in p])
    seg = []
    for a, b in zip(p[:-1], p[1:]):
        n = max(2, min(2000, int(np.hypot(*(b - a)) / step)))
        u = (1 - np.cos(np.pi * np.linspace(0, 1, n, endpoint=False))) / 2
        seg.append(a + (b - a) * u[:, None])
    q = np.concatenate(seg + [p[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = arc / max(arc[-1], 1e-9)
    d = q[-1] - q[0]
    n = (np.array([-d[1], d[0]]) / np.hypot(*d)) if np.hypot(*d) > 1e-9 else np.array([0.0, 1.0])
    off = rng.gauss(0, bow) * 4 * t * (1 - t) + wobble * 0.5 * np.sin(
        rng.uniform(0, math.tau) + rng.uniform(1.0, 2.4) * math.tau * t)
    return q + n * off[:, None]


def arrow_head(tip, direction, size: float, rng: random.Random) -> List[Poly]:
    d = np.asarray(direction, float)
    d = d / max(np.hypot(*d), 1e-9)
    n = np.array([-d[1], d[0]])
    back = np.asarray(tip, float) - d * size
    return [hand_path([back + n * size * 0.42, tip, back - n * size * 0.42], rng,
                      wobble=0.05, bow=0.05)]


# ------------------------------------------------------------------- figure --
class Figure:
    """Builds one figure's strokes and labels, in figure units (millimetres)."""

    def __init__(self, spec: dict, seed: int = 0):
        validate_spec(spec)
        self.spec = spec or {}
        self.rng = random.Random(seed)
        self.size = tuple(self.spec.get("size", (60.0, 45.0)))
        self.strokes: List[Poly] = []
        self.labels: List[Tuple[str, Tuple[float, float], str, float]] = []
        self.axes: Optional[dict] = None
        self._build()

    # -- coordinates
    def to_fig(self, p) -> np.ndarray:
        """Data coordinates -> figure millimetres (y up in data, y down on paper)."""
        x, y = float(p[0]), float(p[1])
        if not self.axes:
            return np.array([x, self.size[1] - y])
        (x0, x1), (y0, y1) = self.axes["x"], self.axes["y"]
        m = self.axes["margin"]
        w, h = self.size[0] - 2 * m, self.size[1] - 2 * m
        return np.array([m + (x - x0) / max(x1 - x0, 1e-9) * w,
                         self.size[1] - m - (y - y0) / max(y1 - y0, 1e-9) * h])

    def line(self, pts, **kw):
        self.strokes.append(hand_path([self.to_fig(p) for p in pts], self.rng, **kw))

    def label(self, text: str, at, align: str = "left", scale: float = 0.85):
        self.labels.append((text, tuple(self.to_fig(at)), align, scale))

    # -- elements
    def _build(self):
        items = self.spec.get("draw") or []
        for el in items:                      # axes first: everything else needs them
            if "axes" in el:
                self._axes(el["axes"])
        if self.axes is None and self.spec.get("axes"):
            self._axes(self.spec["axes"])
        if self.axes is None:
            # No axes: fit whatever is drawn to the figure, so a free-body diagram
            # in units of "about one" is not drawn a millimetre wide in the corner.
            b = _bounds(items)
            if b:
                (x0, x1), (y0, y1) = b
                pad = 0.12 * max(x1 - x0, y1 - y0, 1e-6)
                x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
                margin = min(4.0, min(self.size) * 0.12)
                # Geometry keeps its proportions: a circle stays a circle even
                # when its figure box is wider than it is tall.
                ratio = (self.size[0] - 2 * margin) / (self.size[1] - 2 * margin)
                if (x1 - x0) / (y1 - y0) < ratio:
                    extra = ((y1 - y0) * ratio - (x1 - x0)) / 2
                    x0, x1 = x0 - extra, x1 + extra
                else:
                    extra = ((x1 - x0) / ratio - (y1 - y0)) / 2
                    y0, y1 = y0 - extra, y1 + extra
                self.axes = {"x": (x0, x1), "y": (y0, y1),
                             "margin": margin, "hidden": True}
        for el in items:
            for kind, arg in el.items():
                fn = getattr(self, "_" + kind, None)
                if kind == "axes" or fn is None:
                    continue
                fn(arg)

    def _axes(self, a: dict):
        m = float(a.get("margin", 7.0))
        self.axes = {"x": tuple(a.get("x", (0, 1))), "y": tuple(a.get("y", (0, 1))),
                     "margin": m}
        (x0, x1), (y0, y1) = self.axes["x"], self.axes["y"]
        ax_y = min(max(0.0, y0), y1) if y0 <= 0 <= y1 else y0     # the x axis sits at y=0
        ax_x = min(max(0.0, x0), x1) if x0 <= 0 <= x1 else x0
        p0, p1 = self.to_fig((x0, ax_y)), self.to_fig((x1, ax_y))
        q0, q1 = self.to_fig((ax_x, y0)), self.to_fig((ax_x, y1))
        over = 2.0
        d = (p1 - p0) / max(np.hypot(*(p1 - p0)), 1e-9)
        self.strokes.append(hand_path([p0 - d * over, p1 + d * over], self.rng, bow=0.10))
        self.strokes += arrow_head(p1 + d * over, d, 2.2, self.rng)
        e = (q1 - q0) / max(np.hypot(*(q1 - q0)), 1e-9)
        self.strokes.append(hand_path([q0 - e * over, q1 + e * over], self.rng, bow=0.10))
        self.strokes += arrow_head(q1 + e * over, e, 2.2, self.rng)
        if a.get("xlabel"):
            self.labels.append((a["xlabel"], tuple(p1 + d * over + np.array([1.5, 3.0])),
                                "left", 0.8))
        if a.get("ylabel"):
            self.labels.append((a["ylabel"], tuple(q1 + e * over + np.array([1.8, -1.0])),
                                "left", 0.8))
        for t in a.get("xticks", []):
            p = self.to_fig((t, ax_y))
            self.strokes.append(hand_path([p + [0, -1.2], p + [0, 1.2]], self.rng,
                                          wobble=0.04, bow=0.03))
            self.labels.append((_num(t), tuple(p + [0, 4.4]), "center", 0.7))
        for t in a.get("yticks", []):
            p = self.to_fig((ax_x, t))
            self.strokes.append(hand_path([p + [-1.2, 0], p + [1.2, 0]], self.rng,
                                          wobble=0.04, bow=0.03))
            self.labels.append((_num(t), tuple(p + [-2.2, 1.0]), "right", 0.7))

    def _plot(self, a: dict):
        (x0, x1) = self.axes["x"] if self.axes else (0, 1)
        (y0, y1) = self.axes["y"] if self.axes else (0, 1)
        if "points" in a:
            runs = [[tuple(p) for p in a["points"]]]
        else:
            fn = _f(a["expr"])
            xs = np.linspace(float(a.get("from", x0)), float(a.get("to", x1)), 240)
            runs, cur = [], []
            span_y = y1 - y0

            def joins(left, right, depth=0):
                """A large y-axis range can hide a pole between two samples.

                Probe inside the interval before joining it. Smooth steep lines
                pass because their midpoint follows the secant; unresolved sharp
                excursions are split after bounded subdivision.
                """
                mx = (left[0] + right[0]) / 2
                my = fn(mx)
                if not math.isfinite(my) or not y0 - .02 * span_y <= my <= y1 + .02 * span_y:
                    return False
                error = abs(my - (left[1] + right[1]) / 2)
                tolerance = max(.002 * span_y, .08 * abs(right[1] - left[1]))
                if error <= tolerance:
                    return True
                if depth >= 6:
                    return False
                mid = (mx, my)
                return joins(left, mid, depth + 1) and joins(mid, right, depth + 1)

            for x in xs:
                y = fn(float(x))
                if math.isnan(y) or math.isinf(y) or not (y0 - 0.02 * (y1 - y0) <= y
                                                          <= y1 + 0.02 * (y1 - y0)):
                    if len(cur) > 1:
                        runs.append(cur)
                    cur = []
                else:
                    if cur and not joins(cur[-1], (float(x), y)):
                        if len(cur) > 1:
                            runs.append(cur)
                        cur = []
                    cur.append((float(x), y))
            if len(cur) > 1:
                runs.append(cur)
        for run in runs:
            pts = [self.to_fig(p) for p in run]
            # A drawn curve is one sweep: no per-point wobble, just a light bow.
            self.strokes.append(hand_path(pts, self.rng, step=1.2, wobble=0.02, bow=0.10))
        if a.get("label") and runs:
            mid = runs[len(runs) // 2][int(len(runs[len(runs) // 2]) * 0.72)]
            self.label(a["label"], (mid[0], mid[1]), "left")

    def _arrow(self, a: dict):
        p0 = self.to_fig(a.get("from", (0, 0)))
        p1 = self.to_fig(a["to"])
        self.strokes.append(hand_path([p0, p1], self.rng, bow=0.08))
        d = p1 - p0
        self.strokes += arrow_head(p1, d, float(a.get("head", 2.6)), self.rng)
        if a.get("label"):
            off = np.array([1.6, -1.2]) if d[0] >= 0 else np.array([-1.6, -1.2])
            self.labels.append((a["label"], tuple(p1 + off),
                                "left" if d[0] >= 0 else "right", 0.8))

    def _vector(self, a: dict):
        self._arrow(a)

    def _segment(self, a: dict):
        self.line([a["from"], a["to"]])
        if a.get("label"):
            mid = (np.asarray(a["from"], float) + np.asarray(a["to"], float)) / 2
            self.label(a["label"], mid, "center", 0.8)

    def _line(self, a: dict):
        self._segment(a)

    def _polygon(self, a: dict):
        pts = [tuple(p) for p in a["points"]]
        self.line(pts + [pts[0]])
        if a.get("label"):
            c = np.mean(np.asarray(pts, float), axis=0)
            self.label(a["label"], c, "center", 0.8)

    def _rect(self, a: dict):
        x, y = a.get("at", (0, 0))
        w, h = a.get("size", (1, 1))
        self._polygon({"points": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                       "label": a.get("label")})

    def _circle(self, a: dict):
        c = np.asarray(a.get("at", (0, 0)), float)
        r = float(a.get("r", 1.0))
        t = np.linspace(0, math.tau * 1.03, 44)        # a little past closing
        pts = [self.to_fig((c[0] + r * math.cos(u), c[1] + r * math.sin(u))) for u in t]
        self.strokes.append(hand_path(pts, self.rng, step=1.2, wobble=0.03, bow=0.05))
        if a.get("label"):
            self.label(a["label"], (c[0], c[1]), "center", 0.8)

    def _point(self, a: dict):
        p = self.to_fig(a["at"])
        r = 0.55
        t = np.linspace(0, math.tau, 12)
        self.strokes.append(np.stack([p[0] + r * np.cos(t), p[1] + r * np.sin(t)], 1))
        if a.get("label"):
            self.labels.append((a["label"], tuple(p + np.array([1.6, -1.6])), "left", 0.75))

    def _angle(self, a: dict):
        """An arc between two rays from a vertex, for 'mark the angle' answers."""
        v = np.asarray(a.get("at", (0, 0)), float)
        a0, a1 = math.radians(float(a["from_deg"])), math.radians(float(a["to_deg"]))
        r = float(a.get("r", 0.6))
        t = np.linspace(a0, a1, 24)
        pts = [self.to_fig((v[0] + r * math.cos(u), v[1] + r * math.sin(u))) for u in t]
        self.strokes.append(hand_path(pts, self.rng, step=1.0, wobble=0.03, bow=0.04))
        if a.get("label"):
            mid = (a0 + a1) / 2
            self.label(a["label"], (v[0] + r * 1.45 * math.cos(mid),
                                    v[1] + r * 1.45 * math.sin(mid)), "center", 0.75)

    def _text(self, a: dict):
        self.label(a["text"], a["at"], a.get("align", "left"), float(a.get("scale", 0.85)))

    def _dashed(self, a: dict):
        p0 = np.asarray(self.to_fig(a["from"]), float)
        p1 = np.asarray(self.to_fig(a["to"]), float)
        d = p1 - p0
        n = max(2, int(np.hypot(*d) / 2.6))
        for i in range(n):
            if i % 2:
                continue
            self.strokes.append(hand_path([p0 + d * (i / n), p0 + d * ((i + 0.75) / n)],
                                          self.rng, wobble=0.03, bow=0.02))


def _bounds(items) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Every coordinate the elements mention, as (x range, y range)."""
    xs: List[float] = []
    ys: List[float] = []

    def add(p, r: float = 0.0):
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            return
        xs.extend([x - r, x + r]); ys.extend([y - r, y + r])

    for el in items:
        for kind, a in el.items():
            if not isinstance(a, dict):
                continue
            for key in ("at", "from", "to"):
                if key in a:
                    add(a[key], float(a.get("r", 0)) if key == "at" else 0.0)
            for p in a.get("points", []):
                add(p)
            if kind == "rect" and "at" in a:
                w, h = a.get("size", (1, 1))
                add((float(a["at"][0]) + float(w), float(a["at"][1]) + float(h)))
    if not xs:
        return None
    if max(xs) - min(xs) < 1e-6:
        xs = [min(xs) - 0.5, max(xs) + 0.5]
    if max(ys) - min(ys) < 1e-6:
        ys = [min(ys) - 0.5, max(ys) + 0.5]
    return (min(xs), max(xs)), (min(ys), max(ys))


def _num(v) -> str:
    s = f"{float(v):g}"
    return s


# ------------------------------------------------------------------ drawing --
def draw(spec: dict, hand, box: Tuple[float, float, float, float], seed: int = 0,
         pt_per_mm: float = 72.0 / 25.4) -> Tuple[List[np.ndarray], dict]:
    """Render `spec` inside `box` (x, y, w, h in points). Returns the ink polygons
    and a small report (size used, how much it was scaled)."""
    if len(box) != 4 or not all(math.isfinite(v) for v in box) or min(box[2:]) <= 0:
        raise ValueError("figure box must have finite coordinates and positive width and height")
    fig = Figure(spec, seed=seed)
    fw, fh = fig.size
    k = min(box[2] / (fw * pt_per_mm), box[3] / (fh * pt_per_mm), 1.0)
    sx = pt_per_mm * k
    ox, oy = box[0], box[1]              # where the writing is: left, and at the top
    polys: List[np.ndarray] = []
    rng = random.Random(seed + 7)
    pen = hand.pen * max(k, 0.7)
    for st in fig.strokes:
        p = np.asarray(st, float) * sx + np.array([ox, oy])
        ring = hc.pen_polygon(p, pen, rng)
        if ring is None:
            continue
        if isinstance(ring, tuple):
            (cx, cy), r = ring
            t = np.linspace(0, math.tau, 13)[:-1]
            polys.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1))
        else:
            polys.append(ring)
    missing, borrowed = set(), set()
    for text, at, align, scale in fig.labels:
        b = hand.measure(_as_latex(text))
        missing.update(b.missing)
        borrowed.update(hand.borrowed(_as_latex(text)))
        cap = hand.natural * scale * max(k, 0.75)
        x = at[0] * sx + ox
        if align == "center":
            x -= b.width * cap / 2
        elif align == "right":
            x -= b.width * cap
        polys += hand.draw(b, x, at[1] * sx + oy + b.ascent * cap * 0.35, cap)
    # Axis arrowheads and handwriting labels can extend past the nominal figure
    # size. Fit the actual ink as a group, so edge labels are never cut off.
    actual = None
    if polys:
        points = np.concatenate(polys)
        lo, hi = points.min(axis=0), points.max(axis=0)
        inner = max(0.0, min(1.0, min(box[2:]) * 0.02))
        ratio = min(1.0, (box[2] - 2 * inner) / max(hi[0] - lo[0], 1e-9),
                    (box[3] - 2 * inner) / max(hi[1] - lo[1], 1e-9))
        anchor = np.array([ox, oy])
        lo2, hi2 = anchor + (lo - anchor) * ratio, anchor + (hi - anchor) * ratio
        delta = np.maximum(anchor + inner - lo2, 0) - np.maximum(
            hi2 - (anchor + np.array(box[2:]) - inner), 0)
        polys = [(p - anchor) * ratio + anchor + delta for p in polys]
        k *= ratio
        actual = [float(lo2[0] + delta[0]), float(lo2[1] + delta[1]),
                  float(hi2[0] + delta[0]), float(hi2[1] + delta[1])]
    report = {"figure_mm": [round(fw * k, 1), round(fh * k, 1)],
              "scaled": round(k, 2), "strokes": len(fig.strokes),
              "labels": len(fig.labels)}
    if actual:
        report["ink_bounds"] = [round(v, 2) for v in actual]
    if missing:
        report["missing"] = sorted(missing)
        report["warnings"] = [f"cannot draw {', '.join(sorted(missing))} in sketch labels -- written as a dashed box"]
    if borrowed:
        report["borrowed"] = sorted(borrowed)
    return polys, report


def _as_latex(text: str) -> str:
    """Labels are written as maths unless they are plainly a word."""
    t = str(text)
    if re.fullmatch(r"[A-Za-z][A-Za-z ]*", t) and len(t) > 2:
        return r"\text{%s}" % t
    return t
