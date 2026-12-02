"""Image -> preprocess -> lines -> recognise -> result. The SDK entry point.

    from esoxs import HandwritingRecognizer
    rec = HandwritingRecognizer(model="general")      # alias, version id or checkpoint path
    result = rec.predict("note.jpg")
    print(result.text, result.confidence)

With `regions` (fractions of the image, e.g. from the caller's own layout model), those
boxes are read as given: no resizing, deskewing or detection, so the boxes stay valid.
"""

import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from esoxs.core.detection import Box, detect_lines
from esoxs.core.postprocessing import clean
from esoxs.core.preprocessing import prepare
from esoxs.core.recognition import Recogniser, load
from esoxs.models.registry import check_usable, resolve

PAD = 0.01  # around each box, as a fraction of the image; same as the training crops
ImageInput = str | Path | bytes | Image.Image


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float  # the model's own probability: uncalibrated, see docs/limitations
    box: Box
    nbest: list[tuple[str, float]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "box": self.box.as_dict(),
            "nbest": [{"text": t, "score": round(s, 4)} for t, s in self.nbest],
        }


@dataclass(frozen=True)
class Result:
    model: str
    status: str  # the model's registry status, e.g. "experimental"
    lines: list[Line]
    deskew_degrees: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(x.text for x in self.lines)

    @property
    def confidence(self) -> float:
        """The weakest line: one unreadable line makes the page uncertain."""
        return min((x.confidence for x in self.lines), default=0.0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "status": self.status,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "deskew_degrees": self.deskew_degrees,
            "lines": [x.as_dict() for x in self.lines],
        }


def open_image(source: ImageInput) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    img = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    img.load()
    return img


class HandwritingRecognizer:
    def __init__(
        self,
        model: str | Path = "general",
        *,
        models_dir: str | Path | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        path = resolve(model, models_dir)
        card_path = path / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
        self.path = path
        self.name = model
        self.version: str = card.get("version", path.name)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model: Recogniser = load(path)
        self.model.to(self.device)
        self.model.train(False)

    @property
    def status(self) -> str:
        """The registry's status now, not at load time.
        Raises ModelNotFoundError once the version is rejected or retired.
        ponytail: re-reads registry.json per call; cache with an mtime check if it shows."""
        return check_usable(self.path, self.name)

    def _read(self, image: Image.Image, boxes: Sequence[Box], nbest: int) -> list[Line]:
        if not boxes:
            return []
        crops = [image.crop(b.pixels(image.size, PAD)) for b in boxes]
        preds = []
        for i in range(0, len(crops), self.batch_size):
            preds += self.model.predict(crops[i : i + self.batch_size], nbest=nbest)
        return [
            Line(clean(p[0][0]), p[0][1], b, [(clean(t), s) for t, s in p])
            for b, p in zip(boxes, preds, strict=True)
        ]

    def predict(
        self,
        image: ImageInput,
        regions: Sequence[Box] | None = None,
        *,
        nbest: int = 1,
        deskew: bool = True,
    ) -> Result:
        status = self.status  # refuses before reading if the model was rejected meanwhile
        img = open_image(image)
        if regions is not None:
            page = ImageOps.exif_transpose(img).convert("RGB")
            return Result(self.version, status, self._read(page, regions, nbest))
        page, angle = prepare(img, deskew_page=deskew)
        lines = self._read(page, detect_lines(page), nbest)
        return Result(self.version, status, lines, angle)

    def predict_batch(self, images: Iterable[ImageInput], **kw: Any) -> list[Result]:
        return [self.predict(x, **kw) for x in images]
