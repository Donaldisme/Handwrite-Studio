#!/usr/bin/env python3
"""Reproduce the handwriting variation audit; no training or bank mutations.

    python3 hw_natural_diagnostics.py --out quality

Measures all 62 alphanumeric labels and all stored whole-word labels. Produces
an original / previous engine / current engine PDF and per-page PNG previews.
The baseline engine is kept in quality/baseline/hw_vary.py for fair comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import string
import sys
import time

import cv2
import fitz
import numpy as np
from scipy.linalg import lstsq

from hw_compose import GlyphBank
from hw_vary import Varier
from own_handwriting.measure_ink import widths_mm

ROOT = Path(__file__).resolve().parent
CAP_MM = 2.94


def raster(polys, dpi):
    points = np.concatenate(polys)
    scale = dpi * CAP_MM / 25.4
    offset = points.min(0) - .2
    size = np.ceil((points.max(0) - offset + .2) * scale).astype(int)
    # Use the production nonzero fill rule. fillPoly's even-odd rule punches
    # false holes into overlapping strokes in the older handwritten digits.
    with fitz.open() as doc:
        page = doc.new_page(width=max(int(size[0]), 3), height=max(int(size[1]), 3))
        shape = page.new_shape()
        for p in polys:
            points = ((p - offset) * scale).tolist()
            shape.draw_polyline(points + [points[0]])
        shape.finish(color=None, fill=(0, 0, 0), even_odd=False, closePath=True)
        shape.commit()
        pix = page.get_pixmap(colorspace=fitz.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def non_affine(source, output):
    a, b = np.concatenate(source), np.concatenate(output)
    design = np.column_stack([a, np.ones(len(a))])
    coefficients = lstsq(design, b, lapack_driver='gelsy')[0]
    fitted = np.einsum('ij,jk->ik', design, coefficients)
    return float(np.sqrt(np.mean((b - fitted) ** 2)))


def summary_widths(values):
    a = np.concatenate(values)
    median, p90 = float(np.median(a)), float(np.percentile(a, 90))
    return {'median_mm': round(median, 6), 'p90_mm': round(p90, 6),
            'p90_to_median': round(p90 / median, 5), 'ridge_pixels': len(a)}


def draw_ink(page, polys, box):
    points = np.concatenate(polys)
    low, high = points.min(0), points.max(0)
    w, h = high - low
    scale = min(20.0, (box.width - 12) / max(w, .1), (box.height - 6) / max(h, .1))
    offset = np.array([box.x0 + (box.width - w * scale) / 2,
                       box.y0 + (box.height - h * scale) / 2]) - low * scale
    shape = page.new_shape()
    for p in polys:
        points = (p * scale + offset).tolist()
        shape.draw_polyline(points + [points[0]])
    # Counters and outer rings belong to one compound shape. Finishing every
    # ring independently used to fill the inside of a/o and entire joined words.
    shape.finish(color=None, fill=(.10, .16, .31), closePath=True, even_odd=False)
    shape.commit()


def make_proof(bank, old, current, path):
    groups = [('Lowercase - a to m', list(string.ascii_lowercase[:13])),
              ('Lowercase - n to z', list(string.ascii_lowercase[13:])),
              ('Uppercase - A to M', list(string.ascii_uppercase[:13])),
              ('Uppercase - N to Z', list(string.ascii_uppercase[13:])),
              ('Digits and repeated x', list(string.digits) + ['x', 'X']),
              ('Whole words - original joins retained',
               ['the', 'answer', 'result', 'same', 'differentiate', 'tangent',
                'quotient', 'energy', 'Therefore', 'substitution', 'derivative', 'value'])]
    doc = fitz.open()
    for title, labels in groups:
        page = doc.new_page(width=842, height=595)
        page.insert_text((32, 34), 'Handwriting variation | ' + title, fontsize=16, color=(.12, .18, .3))
        page.insert_text((32, 54), 'Same real source sample in each row. Pose jitter disabled; changes shown come from stroke rewriting.', fontsize=10)
        page.insert_text((32, 70), 'Enlarged for inspection. Synthetic variants preserve source ink; they are not additional real samples.', fontsize=9, color=(.4, .4, .4))
        captions = ['Source', 'Previous / 3', 'Previous / 11', 'Previous / 29',
                    'Current / 3', 'Current / 11', 'Current / 29']
        left, cell, top, row_h = 54, 107, 106, 34
        for i, caption in enumerate(captions):
            page.insert_text((left + i * cell + 9, 94), caption, fontsize=9, color=(.35, .38, .45))
        for j, label in enumerate(labels):
            y = top + j * row_h
            page.insert_text((25, y + 20), label if len(label) < 3 else str(j + 1), fontsize=10)
            source = bank.glyphs[label][0]
            strength = 1.1 if len(label) > 1 else 1.0
            variants = [source]
            variants += [old.variant(source, random.Random(seed), key=(label, 0), strength=strength)
                         for seed in (3, 11, 29)]
            variants += [current.variant(source, random.Random(seed), key=(label, 0), strength=strength)
                         for seed in (3, 11, 29)]
            for i, polys in enumerate(variants):
                draw_ink(page, polys, fitz.Rect(left + i * cell, y, left + (i + 1) * cell - 3, y + row_h))
            if len(label) > 2:
                page.insert_text((left, y + row_h - 1), label, fontsize=5.5, color=(.45, .45, .45))
        page.insert_text((32, 574), 'Generated by hw_natural_diagnostics.py | fixed seeds 3, 11, 29 | cap height 2.94 mm in measurements', fontsize=8, color=(.4, .4, .4))
    doc.save(str(path), garbage=4, deflate=True)
    pngs = []
    for i, page in enumerate(doc):
        png = path.with_name(path.stem + '-%02d.png' % (i + 1))
        page.get_pixmap(matrix=fitz.Matrix(1.7, 1.7)).save(str(png))
        pngs.append(str(png.relative_to(ROOT)))
    doc.close()
    return pngs


def run(out_dir, seeds=6):
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = ROOT / 'quality' / 'baseline' / 'hw_vary.py'
    spec = importlib.util.spec_from_file_location('handwrite_previous_varier', baseline_path)
    previous = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = previous
    spec.loader.exec_module(previous)
    bank = GlyphBank.for_homework(seed=19)
    current, old = Varier(), previous.Varier()
    labels = list(string.ascii_letters + string.digits)
    labels += sorted(label for label in bank.glyphs if len(label) > 1 and not label.startswith('\\'))
    widths = {str(dpi): {name: [] for name in ('source', 'previous', 'current')} for dpi in (288, 900)}
    records = []
    started = time.perf_counter()
    for i, label in enumerate(labels):
        source = bank.glyphs[label][0]
        source_points = np.concatenate(source)
        residuals = {'previous': [], 'current': []}
        movement = {'previous': [], 'current': []}
        unique = set()
        for dpi in (288, 900):
            widths[str(dpi)]['source'].append(widths_mm(raster(source, dpi), dpi))
        strength = 1.1 if len(label) > 1 else 1.0
        for seed in range(seeds):
            for name, engine in (('previous', old), ('current', current)):
                output = engine.variant(source, random.Random(seed), key=(label, 0), strength=strength)
                points = np.concatenate(output)
                if not np.isfinite(points).all():
                    raise ValueError('non-finite geometry: %s %s seed %s' % (name, label, seed))
                residuals[name].append(non_affine(source, output))
                movement[name].append(float(np.linalg.norm(source_points - points, axis=1).max()))
                if name == 'current':
                    unique.add(hashlib.sha256(points.tobytes()).hexdigest())
                for dpi in (288, 900):
                    widths[str(dpi)][name].append(widths_mm(raster(output, dpi), dpi))
        records.append({'label': label, 'available_real_samples': len(bank.glyphs[label]),
                        'current_unique_variants': len(unique),
                        'non_affine_rms_em': {name: round(float(np.mean(vals)), 7) for name, vals in residuals.items()},
                        'max_displacement_em': {name: round(max(vals), 7) for name, vals in movement.items()}})
        if (i + 1) % 40 == 0:
            print('Measured %d/%d labels' % (i + 1, len(labels)), flush=True)
    elapsed = time.perf_counter() - started
    sample = bank.glyphs['x'][0]
    timing = time.perf_counter()
    for seed in range(1000):
        current.variant(sample, random.Random(seed), key=('x', 0))
    ms = (time.perf_counter() - timing) * 1000 / 1000
    width_report = {dpi: {name: summary_widths(values) for name, values in groups.items()}
                    for dpi, groups in widths.items()}
    report = {'method': 'Same unchanged real source geometry, same per-label strength, same seeds. No pose jitter; first source per label. Production nonzero PDF fill rule for raster metrics and proof.',
              'cap_height_mm': CAP_MM, 'alphanumeric_labels': 62,
              'whole_word_labels': len(labels) - 62, 'seeds_per_label': seeds,
              'current_variants_checked': len(labels) * seeds,
              'all_current_variants_unique_per_label': all(r['current_unique_variants'] == seeds for r in records),
              'all_labels_non_affine': all(r['non_affine_rms_em']['current'] > .0005 for r in records),
              'warm_x_variant_ms': round(ms, 4), 'audit_seconds': round(elapsed, 2),
              'current_cache': current.stats, 'stroke_widths': width_report,
              'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ('glyph_bank_own.npz', 'glyph_bank_carved.npz')},
              'limitations': ['Quantitative bounds do not prove a letter is legible; inspect the proof and original samples.',
                              'Single-source variants alter stroke construction, but cannot recover genuinely unseen handwriting habits.',
                              '288 dpi measurements are quantised by the original 144 dpi ink; 900 dpi is a same-renderer stability check.'],
              'labels': records}
    proof_path = out_dir / 'variation-proof.pdf'
    report['proof_pdf'] = str(proof_path.relative_to(ROOT))
    report['proof_pngs'] = make_proof(bank, old, current, proof_path)
    result_path = out_dir / 'variation-metrics.json'
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('labels', 'source_sha256')}, indent=2))
    print('Saved:', result_path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'quality')
    parser.add_argument('--seeds', type=int, default=6)
    args = parser.parse_args()
    run(args.out.resolve(), args.seeds)
