"""Page preprocessing with PIL and numpy only.

Two outputs on purpose:
- `prepare()` changes only *geometry* (EXIF orientation, size, skew). Recognisers read
  crops from this image, so they see the same kind of pixels they were trained on.
- `ink_mask()` applies denoising, contrast and binarisation for *detection* only; those
  steps are never fed to a recogniser.
"""

import numpy as np
from PIL import Image, ImageFilter, ImageOps

MAX_SIDE = 2400  # larger pages are scaled down; enough for handwriting at phone resolution


def resize_max(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    scale = max_side / max(img.size)
    if scale >= 1:
        return img
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def denoise(gray: Image.Image) -> Image.Image:
    return gray.filter(ImageFilter.MedianFilter(3))


def enhance_contrast(gray: Image.Image) -> Image.Image:
    return ImageOps.autocontrast(gray, cutoff=1)


def otsu(values: np.ndarray) -> int:
    """Otsu threshold for a uint8 array."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * levels)
    w1 = total - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m0[-1] * w0 / total - m0) ** 2 / (w0 * w1)
    return int(np.nanargmax(between))


def ink_mask(img: Image.Image) -> np.ndarray:
    """True where there is ink (dark on light paper)."""
    gray = np.asarray(enhance_contrast(denoise(img.convert("L"))), dtype=np.uint8)
    if gray.min() == gray.max():  # blank page: no threshold separates anything
        return np.zeros(gray.shape, dtype=bool)
    return gray <= otsu(gray)


def estimate_skew(img: Image.Image, max_angle: float = 10.0, step: float = 0.5) -> float:
    """Angle (degrees, counter-clockwise) that makes text lines horizontal: the one whose
    row profile is sharpest. ponytail: brute-force search on a 600 px copy; a Hough
    transform is faster if pages are processed in bulk."""
    small = resize_max(img, 600)
    mask = Image.fromarray(ink_mask(small).astype(np.uint8) * 255)
    best, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step / 2, step):
        rows = np.asarray(mask.rotate(float(angle), expand=True, fillcolor=0)).sum(1)
        score = float(np.var(rows))
        if score > best_score:
            best, best_score = float(angle), score
    return best


def deskew(img: Image.Image, max_angle: float = 10.0) -> tuple[Image.Image, float]:
    angle = estimate_skew(img, max_angle)
    if abs(angle) < 0.25:
        return img, 0.0
    return img.rotate(
        angle, expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC
    ), angle


def prepare(img: Image.Image, *, deskew_page: bool = True) -> tuple[Image.Image, float]:
    """Normalised RGB page and the rotation applied (degrees)."""
    page = resize_max(ImageOps.exif_transpose(img).convert("RGB"))
    return deskew(page) if deskew_page else (page, 0.0)
