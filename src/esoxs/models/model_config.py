"""Training configuration: validated, with defaults, unknown keys rejected (a typo such as
"learning_rate" must not silently fall back to a default)."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arch: Literal["trocr", "crnn"]
    data: str  # dataset directory (lines.jsonl), see docs/training.md
    runs_dir: str  # where versions are written; also the registry (ESOXS_MODELS_DIR)
    pretrained: str | None = None  # TrOCR: hub id or local directory
    pretrained_backbone: bool = True  # CRNN: ImageNet ResNet-18 trunk
    languages: list[Literal["en", "bn", "mixed"]] | None = None
    image_height: int = Field(default=64, ge=16)
    max_length: int = Field(default=64, ge=4)
    epochs: int = Field(ge=1)
    max_steps: int | None = None
    batch_size: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = 0.01
    warmup_ratio: float = Field(default=0.1, ge=0, le=1)
    augment: bool = True
    fp16: bool = True
    patience: int = Field(default=4, ge=1)
    seed: int = 13
    min_train_lines: int = Field(default=2000, ge=1)
    allow_small_dataset: bool = False  # pipeline tests only

    @model_validator(mode="after")
    def _trocr_needs_weights(self) -> "TrainConfig":
        if self.arch == "trocr" and not self.pretrained:
            raise ValueError("trocr needs `pretrained` (training from scratch is not supported)")
        return self


def load_config(source: Path | dict[str, Any]) -> dict[str, Any]:
    raw = json.loads(source.read_text(encoding="utf-8")) if isinstance(source, Path) else source
    return TrainConfig.model_validate(raw).model_dump()
