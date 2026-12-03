"""Build a compact glyph bank from MathWriting symbols, keeping the most typical.

Typicality: rasterise each glyph to a small grid, average the grids per label,
and score each sample by its similarity to that average. Rasters rather than
point sequences, because two people can draw the same 'E' in a different stroke
ORDER and still produce the same shape -- and shape is what a reader judges.
"""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, "~/Handwrite")
from hw_compose import _read_inkml, clean_strays

SRC, OUT = sys.argv[1], sys.argv[2]
N = 32                                   # raster size
KEEP_FRAC, KEEP_MIN, KEEP_MAX = 0.25, 4, 10


def raster(strokes, n=N):
    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    size = max(float(np.max(hi - lo)), 1e-6)
    c = (lo + hi) / 2
    g = np.zeros((n, n), np.float32)
    for s in strokes:
        if len(s) == 1:
            seg = s
        else:
            seg = [s[0:1]]
            for a, b in zip(s[:-1], s[1:]):
                k = max(2, int(np.hypot(*(b - a)) / size * n * 2))
                t = np.linspace(0, 1, k, endpoint=False)[:, None]
                seg.append(a + t * (b - a))
            seg = np.concatenate(seg + [s[-1:]])
        q = ((seg - c) / size * (n - 6) + n / 2).astype(int).clip(0, n - 1)
        g[q[:, 1], q[:, 0]] = 1.0
    # a 3x3 blur, so a stroke drawn a pixel away still overlaps its neighbours
    p = np.pad(g, 1)
    g = sum(p[i:i + n, j:j + n] for i in range(3) for j in range(3)) / 9
    v = g.ravel()
    return v / (np.linalg.norm(v) + 1e-9)


t0 = time.time()
by_label = {}
strays = 0
for f in glob.glob(os.path.join(SRC, "**", "*.inkml"), recursive=True):
    lab, st = _read_inkml(f)
    if not lab or not st:
        continue
    st, d = clean_strays(st); strays += len(d)
    by_label.setdefault(lab, []).append((os.path.basename(f), st))
print(f"read {sum(len(v) for v in by_label.values()):,} glyphs, {len(by_label)} labels, "
      f"{strays} stray marks removed ({time.time()-t0:.1f}s)")

labels, scores, sources = [], [], []
g_stroke_start, g_stroke_n, s_pt_start, s_pt_n, pts = [], [], [], [], []
report = {}
for lab, items in sorted(by_label.items()):
    R = np.stack([raster(st) for _, st in items]).astype(np.float64)
    # Trimmed mean, twice. When a glyph has two common styles (a crossed x and a
    # curly one), the plain mean is a blend of both and a minority-style sample
    # can still score as "typical". Re-averaging over the top half each round
    # walks the centre toward the majority style before anything is chosen.
    mean = R.mean(0)
    for _ in range(2):
        mean /= np.linalg.norm(mean) + 1e-12
        top = np.argsort(-(R @ mean))[: max(3, len(items) // 2)]
        mean = R[top].mean(0)
    mean /= np.linalg.norm(mean) + 1e-12
    sc = R @ mean
    k = int(np.clip(round(len(items) * KEEP_FRAC), KEEP_MIN, KEEP_MAX))
    order = np.argsort(-sc)[:k]
    report[lab] = (len(items), k, float(sc[order].mean()), float(sc.mean()))
    for i in order:
        name, st = items[i]
        allp = np.concatenate(st)
        lo = allp.min(0); size = max(float(np.max(allp.max(0) - lo)), 1e-6)
        labels.append(lab); scores.append(float(sc[i])); sources.append(name)
        g_stroke_start.append(len(s_pt_n)); g_stroke_n.append(len(st))
        for s in st:
            s_pt_start.append(sum(s_pt_n)); s_pt_n.append(len(s))
            pts.append(((s - lo) / size).astype(np.float16))  # unit box, float16 is plenty

np.savez_compressed(
    OUT,
    labels=np.array(labels), scores=np.array(scores, np.float32),
    sources=np.array(sources),
    glyph_stroke_start=np.array(g_stroke_start, np.int32),
    glyph_stroke_n=np.array(g_stroke_n, np.int32),
    stroke_pt_n=np.array(s_pt_n, np.int32),
    points=np.concatenate(pts),
    meta=np.array(json.dumps({"source": "MathWriting 2024 symbols/",
                              "licence": "CC BY-NC-SA 4.0",
                              "selection": f"top {int(KEEP_FRAC*100)}% by raster typicality to a 2x trimmed mean, "
                                           f"{KEEP_MIN}-{KEEP_MAX} per label"})))
print(f"kept {len(labels):,} glyphs -> {OUT} ({os.path.getsize(OUT)/1e6:.2f} MB)")
print("\ntypicality of kept vs all (1.0 = identical to the average shape):")
for lab in ["a", "e", "g", "k", "x", "2", "5", "8", "+", "=", "\\frac", "\\sqrt", "\\alpha", "E", "Q"]:
    if lab in report:
        n, k, kept, allm = report[lab]
        print(f"  {lab:8s} kept {k:2d}/{n:2d}   kept {kept:.3f}   all {allm:.3f}")
