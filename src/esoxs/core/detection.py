"""Text line detection.

Boxes are fractions of the image (x, y, w, h in 0..1), the same convention as the
recognition API, so callers can pass boxes from any detector (or their own UI).
"""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from esoxs.core.preprocessing import ink_mask


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    def pixels(self, size: tuple[int, int], pad: float = 0.0) -> tuple[int, int, int, int]:
        width, height = size
        return (
            max(0, int((self.x - pad) * width)),
            max(0, int((self.y - pad) * height)),
            min(width, int((self.x + self.w + pad) * width)),
            min(height, int((self.y + self.h + pad) * height)),
        )

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def _runs(flags: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """[start, end) runs of True, bridging gaps up to max_gap."""
    runs: list[tuple[int, int]] = []
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return runs
    start = prev = int(idx[0])
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((start, prev + 1))
            start = int(i)
        prev = int(i)
    runs.append((start, prev + 1))
    return runs


def detect_lines(img: Image.Image, min_height: float = 0.008) -> list[Box]:
    """Text lines, top to bottom, from the horizontal ink profile of a deskewed page.

    ponytail: classical projection profile. It works for reasonably straight lines with
    space between them; it merges lines that touch or overlap and does not split columns.
    Swap in a learned detector (e.g. a DB/CRAFT-style model) behind this function when
    real pages show that.
    """
    mask = ink_mask(img)
    height, width = mask.shape
    if not mask.any():
        return []
    rows = mask.sum(1)
    ink_rows = rows > max(1, 0.01 * rows.max())
    boxes = []
    for top, bottom in _runs(ink_rows, max_gap=max(1, height // 300)):
        if bottom - top < max(2, min_height * height):
            continue  # specks and ruled lines
        cols = np.flatnonzero(mask[top:bottom].any(0))
        left, right = int(cols[0]), int(cols[-1]) + 1
        boxes.append(
            Box(left / width, top / height, (right - left) / width, (bottom - top) / height)
        )
    return boxes
