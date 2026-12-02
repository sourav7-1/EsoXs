"""Synthetic fixtures only: typed text and drawn bars, tiny random models. Nothing here is
real handwriting, and no test result is a statement about recognition accuracy."""
# ruff: noqa: RUF001  (Bangla text is part of these tests)

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from esoxs.core.recognition import CRNN, Charset

TEXTS = ["Tab. Zentavo 500mg 1+0+1", "Cap Quorbil 20 mg", "Zentavo ১+০+১", "খাবারের পরে"]


def line_image(text: str) -> Image.Image:
    img = Image.new("RGB", (320, 40), "white")
    ImageDraw.Draw(img).text((6, 12), text.encode("ascii", "replace").decode(), fill="black")
    return img


def page(n_lines: int = 3, angle: float = 0.0) -> Image.Image:
    """A white page with n 'lines' of word-like dark bars."""
    img = Image.new("RGB", (900, 700), "white")
    draw = ImageDraw.Draw(img)
    for i in range(n_lines):
        y = 120 + i * 160
        x = 80
        for width in (90, 140, 60, 180, 110):
            draw.rectangle((x, y, x + width, y + 28), fill="black")
            x += width + 30
    return img.rotate(angle, expand=True, fillcolor="white") if angle else img


def make_dataset(root: Path, writers_by_split: dict[str, list[str]]) -> Path:
    (root / "lines").mkdir(parents=True)
    rows = []
    n = 0
    for split, writers in writers_by_split.items():
        for writer in writers:
            for text in TEXTS:
                name = f"lines/l{n}.png"
                line_image(text).save(root / name)
                lang = "mixed" if "Zentavo ১" in text else "bn" if text.startswith("খ") else "en"
                rows.append({"id": f"l{n}", "image": name, "text": text, "illegible": False,
                             "language": lang, "writer": writer, "split": split})  # fmt: skip
                n += 1
    rows.append({"id": "ill", "image": "lines/l0.png", "text": "", "illegible": True,
                 "language": "en", "writer": "w1", "split": "train"})  # fmt: skip
    (root / "lines.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (root / "dataset.json").write_text(json.dumps({"lines": {"trainable": len(rows) - 1}}))
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return make_dataset(
        tmp_path / "dataset", {"train": ["w1", "w2"], "val": ["w3"], "test": ["w4"]}
    )


@pytest.fixture
def tiny_crnn(tmp_path: Path) -> Path:
    """An untrained CRNN checkpoint registered as version 'crnn-test' in tmp/models."""
    models = tmp_path / "models"
    best = models / "crnn-test" / "best"
    CRNN(Charset.from_texts(TEXTS), height=32, pretrained=False).save(best)
    card = {"version": "crnn-test", "arch": "crnn", "best_val_cer": 1.0, "status": "experimental"}
    for p in (best, best.parent):
        (p / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    return best
