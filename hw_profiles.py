"""Reviewed, isolated handwriting inventories.

Each profile lives under ``handwriting/<profile>/manifest.json``.  The loader
does not know about the compositor and never searches the other profile, the
project root, or a public glyph bank when an approved sample is unavailable.

Manifest banks use ``file``, ``sha256``, ``role`` (glyphs/functions), ``origin``
and ``approved_labels``.  An optional ``approved_sample_indices`` limits the
review to particular NPZ rows.  ``load_profile(..., root=...)`` accepts a custom
*handwriting container*, useful for tests or portable installations.
"""
from dataclasses import dataclass
import copy
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


PROFILE_LABELS = {"personal": "My handwriting", "generated": "Generated handwriting"}
PROFILE_ALIASES = {"balanced": "personal"}
GENERATED_ORIGINS = frozenset({"imagegen_independent", "analytic_generated"})
PERSONAL_ORIGINS = frozenset({
    "personal_real", "personal_derived_synthetic", "personal_curated", "analytic_personal",
})
DEFAULT_CONFIG = {
    "natural_cap_mm": 3.3,
    "pen_mm": .22,
    "spacing": None,
    "word_gap": [.62, .70, .78],
    "layout_profile": {"function_argument_gap_em": .22},
}


class ProfileError(ValueError):
    """An inventory is missing, unreviewed, stale, or outside its own folder."""


@dataclass(frozen=True)
class BankRecord:
    path: Path
    role: str
    origin: str
    sha256: str
    approved_labels: Tuple[str, ...]
    approved_sample_indices: Tuple[int, ...]
    label_counts: Mapping[str, int]
    metadata: Mapping[str, Any]
    kind: str = "outline_true"
    merge: str = "append"

    @property
    def sample_count(self) -> int:
        return len(self.approved_sample_indices)

    def load_glyphs(self) -> Dict[str, list]:
        """Return approved outlines grouped by label, ranked by bank score.

        These are filled outline polygons, not recovered ordered pen strokes.
        A second hash check also detects files changed after profile loading.
        """
        return load_outline_bank(self)


@dataclass(frozen=True)
class ProfileRecord:
    name: str
    display_label: str
    directory: Path
    manifest_path: Path
    config: Mapping[str, Any]
    banks: Tuple[BankRecord, ...]

    def banks_for(self, role: str) -> Tuple[BankRecord, ...]:
        return tuple(bank for bank in self.banks if bank.role == role)

    @property
    def approved_labels(self) -> frozenset:
        return frozenset(label for bank in self.banks for label in bank.approved_labels)

    def require_labels(self, labels, role: Optional[str] = None) -> None:
        """Fail clearly instead of silently borrowing an unavailable sample."""
        available = {label for bank in self.banks
                     if role is None or bank.role == role
                     for label in bank.approved_labels}
        missing = sorted(set(labels) - available)
        if missing:
            raise ProfileError("%s profile has no approved %s samples: %s" % (
                self.name, role or "handwriting", ", ".join(missing)))


def normalize_profile(name: str) -> str:
    if not isinstance(name, str):
        raise ProfileError("Choose handwriting profile 'personal' or 'generated'")
    selected = PROFILE_ALIASES.get(name.strip().lower(), name.strip().lower())
    if selected not in PROFILE_LABELS:
        raise ProfileError("Unknown handwriting profile %r; choose 'personal' or 'generated'" % name)
    return selected


def profile_container() -> Path:
    return Path(__file__).resolve().parent / "handwriting"


def _confined_file(directory: Path, filename: Any) -> Path:
    if (not isinstance(filename, str) or not filename or "\\" in filename
            or Path(filename).is_absolute() or PureWindowsPath(filename).is_absolute()
            or any(part in (".", "..") for part in filename.split("/"))):
        raise ProfileError("Profile file must be a relative path inside its own folder: %r" % filename)
    try:
        path = (directory / filename).resolve(strict=True)
        path.relative_to(directory.resolve())
    except (OSError, ValueError) as exc:
        raise ProfileError("Profile file is missing or escapes its folder: %s" % filename) from exc
    if not path.is_file():
        raise ProfileError("Profile file is not a regular file: %s" % filename)
    return path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_hash(path: Path, expected: Any) -> str:
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected)):
        raise ProfileError("Missing or invalid reviewed SHA-256 for %s" % path.name)
    actual = _hash(path)
    if actual != expected.lower():
        raise ProfileError("Reviewed sample bank changed: %s; review it before use" % path.name)
    return actual


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError("Cannot read handwriting manifest: %s" % path) from exc
    if not isinstance(value, dict):
        raise ProfileError("Handwriting manifest must contain a JSON object: %s" % path)
    return value


def _read_bank(path: Path):
    """Read only safe, finite, structurally valid outline arrays."""
    try:
        with np.load(path, allow_pickle=False) as source:
            required = {"kind", "labels", "points", "stroke_pt_n",
                        "glyph_stroke_start", "glyph_stroke_n"}
            if not required.issubset(source.files):
                raise ProfileError("Incomplete outline bank: %s" % path.name)
            if str(source["kind"]) != "outline_true":
                raise ProfileError("Profile samples must be baseline-relative ink outlines: %s" % path.name)
            labels = source["labels"].copy()
            points = source["points"].copy()
            stroke_n = source["stroke_pt_n"].copy()
            glyph_start = source["glyph_stroke_start"].copy()
            glyph_n = source["glyph_stroke_n"].copy()
            scores = source["scores"].copy() if "scores" in source.files else np.ones(len(labels))
            metadata = json.loads(str(source["meta"])) if "meta" in source.files else {}
    except ProfileError:
        raise
    except (OSError, ValueError, TypeError, IndexError) as exc:
        raise ProfileError("Cannot safely load outline bank: %s" % path.name) from exc
    if (labels.ndim != 1 or labels.dtype.kind not in "US" or not len(labels)
            or any(not str(label) for label in labels)
            or points.ndim != 2 or points.shape[1] != 2
            or points.dtype.kind not in "fiu" or not np.isfinite(points).all()
            or not isinstance(metadata, dict)):
        raise ProfileError("Invalid labels, geometry, or metadata in %s" % path.name)
    for name, array, length in (("stroke_pt_n", stroke_n, None),
                                ("glyph_stroke_start", glyph_start, len(labels)),
                                ("glyph_stroke_n", glyph_n, len(labels))):
        if array.ndim != 1 or array.dtype.kind not in "iu" or (length is not None and len(array) != length):
            raise ProfileError("Invalid %s in %s" % (name, path.name))
    if (np.any(stroke_n < 3) or int(stroke_n.sum()) != len(points)
            or np.any(glyph_start < 0) or np.any(glyph_n < 1)
            or np.any(glyph_start > len(stroke_n)) or np.any(glyph_n > len(stroke_n))
            or np.any(glyph_start.astype(np.int64) + glyph_n.astype(np.int64) > len(stroke_n))
            or scores.shape != labels.shape or scores.dtype.kind not in "fiu"
            or not np.isfinite(scores).all()):
        raise ProfileError("Invalid outline ranges or scores in %s" % path.name)
    return labels, points, stroke_n, glyph_start, glyph_n, scores, metadata


def _bank_record(directory: Path, selected: str, item: Any) -> BankRecord:
    if not isinstance(item, dict):
        raise ProfileError("Every profile bank must have a review record")
    path = _confined_file(directory, item.get("file"))
    if path.suffix.lower() != ".npz":
        raise ProfileError("Profile bank must be an NPZ outline archive: %s" % path.name)
    digest = _verify_hash(path, item.get("sha256"))
    role, origin = item.get("role"), item.get("origin")
    if role not in ("glyphs", "functions"):
        raise ProfileError("Bank role must be 'glyphs' or 'functions': %s" % path.name)
    merge = item.get("merge", "append")
    if merge not in ("base", "replace", "append"):
        raise ProfileError("Bank merge must be 'base', 'replace', or 'append': %s" % path.name)
    allowed = GENERATED_ORIGINS if selected == "generated" else PERSONAL_ORIGINS
    if origin not in allowed:
        raise ProfileError("%s bank has disallowed origin %r: %s" % (selected, origin, path.name))
    approved = item.get("approved_labels")
    if (not isinstance(approved, list) or not approved
            or any(not isinstance(label, str) or not label for label in approved)
            or len(approved) != len(set(approved))):
        raise ProfileError("Bank needs a nonempty, unique approved_labels inventory: %s" % path.name)
    labels, _, _, _, _, _, metadata = _read_bank(path)
    available = set(map(str, labels))
    if set(approved) - available:
        raise ProfileError("Reviewed labels missing from %s: %s" % (
            path.name, ", ".join(sorted(set(approved) - available))))
    # Embedded provenance is a second guard when a bank declares its origin.
    declared = metadata.get("profile_origin")
    if declared is not None and declared != origin:
        raise ProfileError("Manifest and embedded sample origin disagree: %s" % path.name)
    indices = item.get("approved_sample_indices")
    if indices is None:
        indices = [i for i, label in enumerate(labels) if str(label) in approved]
    elif (not isinstance(indices, list) or not indices
          or any(type(i) is not int or not 0 <= i < len(labels) for i in indices)
          or len(indices) != len(set(indices))
          or any(str(labels[i]) not in approved for i in indices)):
        raise ProfileError("Invalid approved_sample_indices in %s" % path.name)
    counts = {label: sum(str(labels[i]) == label for i in indices) for label in approved}
    if any(count == 0 for count in counts.values()):
        raise ProfileError("Every approved label must have an approved sample: %s" % path.name)
    return BankRecord(path, role, origin, digest, tuple(approved), tuple(indices), counts,
                      metadata, merge=merge)


def load_profile(name: str, root: Optional[Path] = None) -> ProfileRecord:
    """Resolve one inventory; do not fall back to any other folder."""
    selected = normalize_profile(name)
    container = Path(root) if root is not None else profile_container()
    try:
        directory = (container / selected).resolve(strict=True)
        directory.relative_to(container.resolve())
    except (OSError, ValueError) as exc:
        raise ProfileError("Handwriting profile is missing or outside its container: %s" % selected) from exc
    manifest_path = _confined_file(directory, "manifest.json")
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("profile") != selected:
        raise ProfileError("Invalid manifest schema or profile identity: %s" % manifest_path)
    label = manifest.get("display_label", PROFILE_LABELS[selected])
    if not isinstance(label, str) or not label.strip():
        raise ProfileError("Profile display_label must be readable text")
    raw_config = manifest.get("config", {})
    if not isinstance(raw_config, dict):
        raise ProfileError("Profile config must be a JSON object")
    config = {**copy.deepcopy(DEFAULT_CONFIG), **raw_config}
    for key in ("natural_cap_mm", "pen_mm"):
        value = config[key]
        if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ProfileError("Profile %s must be a positive finite number" % key)
    for key in ("spacing", "word_gap"):
        values = config[key]
        if values is not None and (not isinstance(values, list) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
                or values != sorted(values)):
            raise ProfileError("Profile %s must contain three ordered, finite nonnegative values" % key)
    if not isinstance(config["layout_profile"], dict):
        raise ProfileError("Profile layout_profile must be a JSON object")
    items = manifest.get("banks")
    if not isinstance(items, list) or not items:
        raise ProfileError("Profile has no reviewed sample banks: %s" % selected)
    banks = tuple(_bank_record(directory, selected, item) for item in items)
    if not any(bank.role == "glyphs" for bank in banks):
        raise ProfileError("Profile has no approved letters/digits/symbols bank: %s" % selected)
    return ProfileRecord(selected, label, directory, manifest_path, config, banks)


def load_outline_bank(bank: BankRecord) -> Dict[str, list]:
    """Load only the bank's reviewed rows, with no renderer dependency."""
    _verify_hash(bank.path, bank.sha256)
    labels, points, stroke_n, glyph_start, glyph_n, scores, _ = _read_bank(bank.path)
    stroke_start = np.concatenate(([0], np.cumsum(stroke_n)[:-1]))
    ranked = sorted(bank.approved_sample_indices, key=lambda i: -float(scores[i]))
    glyphs: Dict[str, list] = {}
    for i in ranked:
        label = str(labels[i])
        polygons = [points[int(stroke_start[j]):int(stroke_start[j] + stroke_n[j])].copy()
                    for j in range(int(glyph_start[i]), int(glyph_start[i] + glyph_n[i]))]
        glyphs.setdefault(label, []).append(polygons)
    return glyphs
