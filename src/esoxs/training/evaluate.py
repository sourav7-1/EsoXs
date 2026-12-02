"""Evaluation report for one model on one split of a line dataset.

Writes report.json and report.md with character error rate overall and per language.
The test split holds out whole writers but comes from the same collection as training:
it says how training went, not how the model does on real-world data from elsewhere.
"""

import json
from pathlib import Path
from typing import Any

from esoxs.core.recognition import load
from esoxs.models.registry import resolve
from esoxs.training.dataset import dataset_hash, load_lines
from esoxs.training.train import score_lines


def evaluate(
    model: str | Path, dataset: Path, split: str = "test", batch_size: int = 16
) -> dict[str, Any]:
    path = resolve(model)
    lines = load_lines(dataset, split)
    if not lines:
        raise SystemExit(f"no readable lines in the {split} split")
    card_path = path / "model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
    return {
        "model": card.get("version", path.name),
        "dataset_sha256": dataset_hash(dataset),
        "split": split,
        **score_lines(load(path), lines, batch_size),
    }


def render(report: dict[str, Any]) -> str:
    rows = "\n".join(f"| {lang} | {cer:.2%} |" for lang, cer in report["cer_by_language"].items())
    return f"""# Esoxs evaluation: {report["model"]}

Dataset `{report["dataset_sha256"][:12]}`, split `{report["split"]}`, {report["n"]} lines.

| Language | CER |
|---|---|
| all | {report["cer"]:.2%} |
{rows}

This split holds out whole writers from the training collection. It is not an evaluation
on independent real-world data, and it is no evidence that the model is fit for any use.
"""


def write(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render(report), encoding="utf-8")
