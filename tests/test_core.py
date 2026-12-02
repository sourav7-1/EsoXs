"""Preprocessing, detection and postprocessing on synthetic pages."""

import numpy as np
import pytest
from conftest import page
from PIL import Image

from esoxs.core.detection import Box, detect_lines
from esoxs.core.postprocessing import clean
from esoxs.core.preprocessing import deskew, estimate_skew, otsu, prepare, resize_max


def test_otsu_separates_ink_from_paper() -> None:
    values = np.array([20] * 100 + [230] * 900, dtype=np.uint8)
    assert 20 <= otsu(values) < 230


@pytest.mark.parametrize("angle", [-6.0, -2.0, 3.0, 7.0])
def test_deskew_recovers_a_known_rotation(angle: float) -> None:
    assert estimate_skew(page(angle=angle)) == pytest.approx(-angle, abs=1.0)


def test_straight_page_is_left_alone() -> None:
    img = page()
    out, angle = deskew(img)
    assert angle == 0.0 and out is img


def test_detects_lines_top_to_bottom_even_when_rotated() -> None:
    boxes = detect_lines(page(n_lines=3))
    assert len(boxes) == 3
    assert [b.y for b in boxes] == sorted(b.y for b in boxes)
    straightened, _ = prepare(page(n_lines=3, angle=4.0))
    assert len(detect_lines(straightened)) == 3


def test_blank_page_has_no_lines() -> None:
    assert detect_lines(Image.new("RGB", (400, 300), "white")) == []


def test_resize_and_box_geometry() -> None:
    assert resize_max(Image.new("RGB", (4800, 1200)), 2400).size == (2400, 600)
    assert Box(0.5, 0.5, 0.5, 0.5).pixels((100, 200)) == (50, 100, 100, 200)
    assert Box(0.0, 0.0, 0.1, 0.1).pixels((100, 100), pad=0.05) == (0, 0, 15, 15)


def test_postprocessing_normalises_without_correcting() -> None:
    decomposed = "কো"  # ক + e-kar + aa-kar: NFC composes to ক + o-kar
    assert clean(f"  Zentvo   {decomposed}\n") == "Zentvo কো"  # misspelling kept
