"""Guess whether a photo shows a paper document, from pixel statistics only.

Four checks, one point each; score is points / 4:
  bright   - a clear paper-white majority (95th percentile bright, 50-97% of pixels near it)
  neutral  - mostly low-saturation pixels (paper and black ink, not scenery)
  ink      - 1-25% of pixels are dark, and >= 10% of those are on an edge (thin text strokes,
             not one big shadow; tuned on real photos: documents 0.13-0.97, a shelf 0.06)
  lines    - the dark-pixel density alternates between rows >= 10 times (lines of text)

ponytail: the lines check assumes a roughly upright page; a page photographed at 45 degrees
fails that check but can still pass the other three. Upgrade path: deskew, or run tesseract.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

MAX_SIDE = 800
MIN_LINES = 10
MIN_EDGE_RATIO = 0.1


@dataclass
class Verdict:
    """Score in 0..1 plus the raw features, for tuning the threshold."""
    score: float
    features: dict[str, float]


def scoreDocument(imageBytes: bytes) -> Verdict:
    """Score how document-like an image is. Raises OSError if the bytes are not an image."""
    img = Image.open(io.BytesIO(imageBytes))
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    saturation = np.asarray(img.convert("HSV"), dtype=np.float32)[..., 1]

    p95 = float(np.percentile(gray, 95))
    paperFraction = float((gray > 0.75 * p95).mean())
    inkMask = gray < 0.5 * p95
    inkFraction = float(inkMask.mean())
    lowSaturation = float((saturation < 50).mean())

    # A dark pixel is "core" when its 4 neighbours are dark too; the rest are stroke edges.
    core = inkMask.copy()
    core[1:-1, 1:-1] &= (inkMask[:-2, 1:-1] & inkMask[2:, 1:-1]
                         & inkMask[1:-1, :-2] & inkMask[1:-1, 2:])
    edgeRatio = float((inkMask & ~core).sum() / max(inkMask.sum(), 1))

    rowDensity = np.convolve(inkMask.mean(axis=1), np.ones(3) / 3, mode="same")
    aboveMean = (rowDensity > rowDensity.mean()).astype(int)
    lineCount = int(np.abs(np.diff(aboveMean)).sum()) // 2

    checks = {
        "bright": p95 > 140 and 0.5 <= paperFraction <= 0.97,
        "neutral": lowSaturation > 0.7,
        "ink": 0.01 <= inkFraction <= 0.25 and edgeRatio >= MIN_EDGE_RATIO,
        "lines": lineCount >= MIN_LINES,
    }
    features = {"p95": p95, "paper": paperFraction, "ink": inkFraction,
                "lowSat": lowSaturation, "edge": edgeRatio, "lines": float(lineCount)}
    return Verdict(sum(checks.values()) / len(checks), features)
