"""Import the two reviewed, independently generated handwriting specimen grids.

Only assets inside handwriting/generated are read.  This traces raster outlines
with hole winding, not pen trajectories.  Every source cell has an explicit
label and source hash.  The source images and exact generation prompts stay in
the same inventory; there is no reference to the personal sample collection.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDER = ROOT / "handwriting" / "generated"
CAP_MM = 3.3
ORIGIN = "imagegen_independent"
CORE_ROWS = [list("abcdefgh"), list("ijklmnop"), list("qrstuvwx"),
             list("yzABCDEF"), list("GHIJKLMN"), list("OPQRSTUV"),
             list("WXYZ0123"), list("45678901"), list("23456789"),
             ["(", ")", "[", "]", r"\{", r"\}", "|", "/"],
             ["+", "-", "=", ".", ",", ":", ";", "'"],
             ["!", "?", "<", ">", "%", "&", "_", '"']]
MATH_ROWS = [["ln", "sin", "cos", "tan", "sec", "cot"],
             ["ln", "sin", "cos", "tan", "sec", "cot"],
             ["log", "exp", "lim", "max", "min", "csc"],
             ["ln", "sin", "cos", "tan", "sec", "cot"],
             [r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\theta"],
             [r"\lambda", r"\mu", r"\pi", r"\rho", r"\sigma", r"\phi"],
             [r"\omega", r"\Delta", r"\Sigma", r"\Omega", r"\infty", r"\partial"],
             [r"\int", r"\sum", r"\prod", r"\sqrt", r"\oint", r"\nabla"],
             [r"\times", r"\div", r"\pm", r"\ne", r"\le", r"\ge"],
             [r"\rightarrow", r"\leftarrow", r"\Rightarrow", r"\Leftrightarrow", r"\approx", r"\propto"],
             [r"\in", r"\notin", r"\cup", r"\cap", r"\subset", r"\subseteq"],
             [r"\circ", r"\prime", r"\doubleprime", r"\cdot", r"\ldots", r"\perp"]]
FUNCTION_NAMES = {label for row in MATH_ROWS[:4] for label in row}
OPERATORS = {"+", "-", "=", "<", ">", r"\times", r"\div", r"\pm",
             r"\ne", r"\le", r"\ge", r"\approx", r"\propto", r"\in",
             r"\notin", r"\cup", r"\cap", r"\subset", r"\subseteq", r"\perp"}
ARROWS = {r"\rightarrow", r"\leftarrow", r"\Rightarrow", r"\Leftrightarrow"}
DESCENDERS = set("gjpqy")
GREEK_SMALL = {r"\alpha", r"\gamma", r"\epsilon", r"\mu", r"\pi", r"\rho",
               r"\sigma", r"\omega"}
GREEK_DESC = {r"\beta", r"\gamma", r"\mu", r"\rho", r"\phi"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_sheet(folder, sheet, rows):
    image_path = folder / "assets" / (sheet + ".png")
    image = np.asarray(Image.open(image_path).convert("L"))
    height, width = image.shape
    if (width, height) != (1024, 1536):
        raise ValueError("Reviewed grid dimensions changed: %s" % image_path)
    cols = len(rows[0])
    centers_x = [80 + 123 * c for c in range(8)] if cols == 8 else [97 + 166 * c for c in range(6)]
    centers_y = [100 + 122.5 * r for r in range(12)]
    bounds_x = [0] + [round((a+b)/2) for a, b in zip(centers_x, centers_x[1:])] + [width]
    bounds_y = [0] + [round((a+b)/2) for a, b in zip(centers_y, centers_y[1:])] + [height]
    results = []
    for row, labels in enumerate(rows):
        for col, label in enumerate(labels):
            rectangle = [bounds_x[col], bounds_y[row], bounds_x[col+1], bounds_y[row+1]]
            x0, y0, x1, y1 = rectangle
            mask = (image[y0:y1, x0:x1] < 150).astype(np.uint8)
            count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            removed = []
            for i in range(1, count):
                if stats[i, cv2.CC_STAT_AREA] < 3:
                    mask[components == i] = 0
                    removed.append(int(stats[i, cv2.CC_STAT_AREA]))
            yy, xx = np.nonzero(mask)
            if not len(xx) or min(xx.min(), yy.min(), mask.shape[1]-1-xx.max(), mask.shape[0]-1-yy.max()) < 2:
                raise ValueError("Empty or grid-clipped cell %s %s row%s col%s" % (sheet, label, row+1, col+1))
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            polygons = []
            depths = []
            for i, contour in enumerate(contours):
                if len(contour) < 3 or abs(cv2.contourArea(contour)) < 2:
                    continue
                parent = int(hierarchy[0, i, 3])
                depth = 0
                while parent >= 0:
                    depth += 1
                    parent = int(hierarchy[0, parent, 3])
                polygon = cv2.approxPolyDP(contour, .30, True).reshape(-1, 2).astype(float)
                # cv2 uses opposite winding for each alternating contour level.
                # Preserve it so outline counters remain white in PDF/SVG fills.
                if len(polygon) < 3:
                    raise ValueError("Degenerate outline in %s %s" % (sheet, label))
                polygons.append(polygon + [x0, y0])
                depths.append(depth)
            points = np.concatenate(polygons)
            bbox = [*points.min(0).tolist(), *points.max(0).tolist()]
            distance = ndimage.distance_transform_edt(mask)
            ridge = (distance == ndimage.maximum_filter(distance, size=5)) & (distance >= 1.4)
            source_pen_px = 2 * float(np.median(distance[ridge])) if ridge.any() else 4.0
            results.append({"label": label, "row_1based": row+1, "column_1based": col+1,
                            "rectangle_px": rectangle, "source_bbox_px": bbox,
                            "polygons": polygons, "depths": depths,
                            "components": sum(d % 2 == 0 for d in depths),
                            "holes": sum(d % 2 == 1 for d in depths),
                            "source_pen_px": source_pen_px, "removed_micro_components_px": removed})
    return results, sha256(image_path)


def normalization(record, sheet, caps):
    label = record["label"]
    x0, y0, x1, y1 = record["source_bbox_px"]
    width, height = x1-x0, y1-y0
    # Shared cap scale preserves the original relative letter/word sizes and
    # spaces; compact symbol categories use explicit mathematical metrics.
    cap = caps["core"] if sheet == "core" else caps["math"]
    if sheet == "core" and label in DESCENDERS:
        cap = caps["descender"]
    if label in GREEK_SMALL:
        cap = caps["greek_small"]
    sx = sy = 1 / cap
    bottom = .34 if label in DESCENDERS or label in GREEK_DESC or label in {"log", "exp"} else 0.
    group = "shared_cap"
    if label in OPERATORS or label in ARROWS:
        length = 1.2 if label in ARROWS else .66
        sx = sy = length / max(width, height)
        if label in {"=", "<", ">", r"\ne", r"\le", r"\ge", r"\approx"}:
            sx = max(sx, .52 / width)
        if label == r"\notin":
            # The long cancellation slash extends beyond the membership body.
            # Preserve a readable body rather than shrinking it to dot size.
            sx = max(sx, .55 / width)
            sy = .84 / height
        bottom = -.32 + height * sy / 2
        group = "math_axis_operator"
    elif label in {"(", ")", "[", "]", r"\{", r"\}", "|", "/"}:
        sx = sy = 1.18 / caps["delimiter"]
        bottom = .20
        group = "shared_delimiter"
    elif label in {r"\int", r"\oint"}:
        sx = sy = 1.75 / height
        bottom = .45
        group = "large_integral"
    elif label in {r"\sum", r"\prod"}:
        sx = sy = 1.30 / height
        bottom = .20
        group = "large_operator"
    elif label in {r"\infty", r"\sqrt"}:
        sx = sy = 1.0 / max(width, height)
        bottom = 0.
        group = "standalone_symbol"
    elif label == ",":
        sx = sy = .26 / height
        bottom = .12
        group = "comma"
    elif label == ":":
        sx = sy = .55 / height
        group = "colon"
    elif label == ";":
        sx = sy = .71 / height
        bottom = .16
        group = "semicolon"
    elif label in {"'", '"'}:
        sx = sy = .28 / height
        bottom = -.66
        group = "text_quote"
    elif label in {r"\prime", r"\doubleprime"}:
        sx = sy = .38 / height
        group = "script_prime"
    elif label == r"\circ":
        sx = sy = .28 / height
        group = "script_degree"
    elif label == r"\cdot":
        sx = sy = .14 / height
        bottom = -.25
        group = "multiplication_dot"
    elif label == r"\ldots":
        sx = sy = .75 / width
        group = "ellipsis"
    elif label == "_":
        bottom = .13
    polygons = [((p - [x0, y1]) * [sx, sy] + [0, bottom]).astype(np.float32)
                for p in record["polygons"]]
    return polygons, {"group": group, "shared_cap_px": cap, "scale_xy": [sx, sy],
                      "baseline_bottom_em": bottom, "within_word_spacing_preserved": label in FUNCTION_NAMES,
                      "estimated_pen_mm": record["source_pen_px"] * (sx+sy)/2 * CAP_MM}


def write_bank(folder, sheet, records, source_hash, caps):
    path = folder / (sheet + ".npz")
    labels, starts, counts, point_counts, points, sources, normalized_records = [], [], [], [], [], [], []
    for i, record in enumerate(records):
        polygons, metrics = normalization(record, sheet, caps)
        labels.append(record["label"])
        starts.append(len(point_counts))
        counts.append(len(polygons))
        for polygon in polygons:
            point_counts.append(len(polygon))
            points.append(polygon)
        sources.append("imagegen-independent:%s:row%d:column%d:sha256=%s" % (
            sheet, record["row_1based"], record["column_1based"], source_hash))
        review = {k: value for k, value in record.items() if k not in {"polygons", "depths"}}
        review.update({"sample_index": i, "source_sha256": source_hash,
                       "source": "assets/" + sheet + ".png", "profile_origin": ORIGIN,
                       "normalization": metrics, "approved": True,
                       "visually_verified_identity": True, "geometry_kind": "traced filled outlines, not pen trajectories"})
        normalized_records.append(review)
    pen = float(np.median([r["normalization"]["estimated_pen_mm"] for r in normalized_records]))
    meta = {"profile_origin": ORIGIN, "source": "assets/" + sheet + ".png", "source_sha256": source_hash,
            "natural_cap_mm": CAP_MM, "pen_mm": pen, "word_gap_em_p25_p50_p75": [.60, .68, .76],
            "geometry_kind": "baseline-relative traced filled ink outlines; not ordered pen paths",
            "personal_reference_used": False, "sample_count": len(records), "per_sample_review": normalized_records}
    np.savez_compressed(path, kind=np.array("outline_true"), labels=np.array(labels),
                        glyph_stroke_start=np.array(starts), glyph_stroke_n=np.array(counts),
                        stroke_pt_n=np.array(point_counts), points=np.concatenate(points),
                        scores=np.ones(len(labels)), source=np.array(sources), meta=np.array(json.dumps(meta)))
    (folder / "review" / (sheet + "-review.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    contact_sheet(folder, sheet, records, normalized_records, caps)
    return path, meta


def contact_sheet(folder, sheet, records, normalized_records, caps):
    cols = 8 if sheet == "core" else 6
    cell_w, cell_h, header = 160, 145, 44
    canvas = Image.new("RGB", (cols*cell_w, 12*cell_h + header), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 14)
        head_font = ImageFont.truetype(font_path, 19)
    except OSError:
        font = head_font = ImageFont.load_default()
    draw.text((10, 10), "%s: reviewed independent ImageGen outlines (%d samples)" % (sheet, len(records)), fill="black", font=head_font)
    for i, record in enumerate(records):
        col, row = i % cols, i // cols
        x0, y0 = col*cell_w, row*cell_h + header
        draw.rectangle([x0, y0, x0+cell_w-1, y0+cell_h-1], outline="#dddddd")
        polygons, _ = normalization(record, sheet, caps)
        pts = np.concatenate(polygons)
        scale = min(60., 135 / max(np.ptp(pts[:, 0]), 1e-5), 95 / max(np.ptp(pts[:, 1]), 1e-5))
        offset = np.array([x0+15, y0+20]) - pts.min(0)*scale
        for polygon, depth in zip(polygons, record["depths"]):
            xy = [tuple(p) for p in polygon*scale+offset]
            draw.polygon(xy, fill="black" if depth % 2 == 0 else "white")
        draw.text((x0+8, y0+122), "%03d %s" % (i, record["label"]), fill="#555555", font=font)
    canvas.save(folder / "review" / (sheet + "-contact.png"))


def make_manifest(folder, banks):
    entries = []
    for sheet, role, indices, merge in (("core", "glyphs", list(range(96)), "base"),
                                       ("math", "glyphs", list(range(24, 72)), "append"),
                                       ("math", "functions", list(range(24)), "append")):
        path, meta = banks[sheet]
        rows = meta["per_sample_review"]
        entries.append({"file": path.name, "sha256": sha256(path), "role": role,
                        "origin": ORIGIN, "merge": merge,
                        "approved_labels": list(dict.fromkeys(rows[i]["label"] for i in indices)),
                        "approved_sample_indices": indices})
    manifest = {"schema_version": 1, "profile": "generated", "display_label": "Independent generated handwriting",
                "config": {"natural_cap_mm": CAP_MM, "pen_mm": .22, "spacing": None,
                           "word_gap": [.60, .68, .76],
                           "layout_profile": {"cap_mm": CAP_MM, "row_gap_em": .80,
                                              "function_argument_gap_em": .20, "continuation_indent_pt": 12}},
                "banks": entries, "provenance": {"origin": ORIGIN,
                "personal_reference_used": False, "generation": "Built-in ImageGen, two brand-new independent calls",
                "source_assets": {"assets/"+s+".png": sha256(folder/"assets"/(s+".png")) for s in ("core", "math")},
                "prompts": ["assets/core-prompt.txt", "assets/math-prompt.txt"],
                "prompt_sha256": {"assets/"+s+"-prompt.txt": sha256(folder/"assets"/(s+"-prompt.txt")) for s in ("core", "math")},
                "reviewed_source_sample_count": 168,
                "geometry": "Filled contour outlines, not recovered pen trajectories; no trained model"},
                "label_aliases": {"prime": r"\prime", "doubleprime": r"\doubleprime", "{": r"\{", "}": r"\}"}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    folder = args.folder.resolve()
    (folder / "review").mkdir(parents=True, exist_ok=True)
    core, core_hash = extract_sheet(folder, "core", CORE_ROWS)
    math, math_hash = extract_sheet(folder, "math", MATH_ROWS)
    extent = lambda r: r["source_bbox_px"][3] - r["source_bbox_px"][1]
    caps = {"core": float(np.median([extent(r) for r in core if r["label"].isdigit()])),
            "math": float(np.median([extent(r) for r in math if r["label"] == "ln"])),
            "descender": float(np.median([extent(r) for r in core if r["label"] in DESCENDERS])) / .92,
            "greek_small": float(np.median([extent(r) for r in math if r["label"] in GREEK_SMALL-GREEK_DESC])) / .64,
            "delimiter": float(np.median([extent(r) for r in core if r["label"] in {"(", ")", "[", "]", r"\{", r"\}", "|", "/"}]))}
    banks = {"core": write_bank(folder, "core", core, core_hash, caps),
             "math": write_bank(folder, "math", math, math_hash, caps)}
    make_manifest(folder, banks)
    report = {"source_sample_count": len(core)+len(math), "approved_sample_count": len(core)+len(math),
              "core": dict(Counter(r["label"] for r in core)),
              "math": dict(Counter(r["label"] for r in math)), "shared_scale_caps_px": caps,
              "no_personal_reference": True, "bank_sha256": {s: sha256(p) for s, (p, _) in banks.items()}}
    (folder / "review" / "inventory-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"approved_samples": len(core)+len(math), "folder": str(folder), "banks": {s: str(p) for s, (p, _) in banks.items()}}))


if __name__ == "__main__":
    main()
