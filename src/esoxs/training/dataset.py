"""Line datasets: loading for training, building from folders, augmentation.

A dataset directory holds lines.jsonl (records, see annotation.py), the line images and
dataset.json (the card: source terms, counts, warnings). Applications with their own
consent and anonymisation rules write this format themselves (HealthIO does, from its
prescription datasets); `build` covers plain folders of image + transcription pairs.
"""

import hashlib
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

from esoxs.training.annotation import SPLITS, check_record, check_writer_split, script_of

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
SPLIT_BUCKETS = (("train", 80), ("val", 90), ("test", 100))  # cumulative percentages


@dataclass(frozen=True)
class Line:
    id: str
    image: Path
    text: str
    language: str  # en | bn | mixed
    writer: str
    split: str


def read_records(dataset: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(x)
        for x in (dataset / "lines.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    for r in rows:
        check_record(r)
    check_writer_split(rows)
    return rows


def load_lines(dataset: Path, split: str, languages: list[str] | None = None) -> list[Line]:
    return [
        Line(r["id"], dataset / r["image"], r["text"], r["language"], r["writer"], r["split"])
        for r in read_records(dataset)
        if r["split"] == split
        and not r["illegible"]  # nobody could read it: no label to learn from
        and (languages is None or r["language"] in languages)
    ]


def dataset_hash(dataset: Path) -> str:
    return hashlib.sha256((dataset / "lines.jsonl").read_bytes()).hexdigest()


def split_for(writer: str, salt: str) -> str:
    bucket = int(hashlib.sha256(f"{salt}:{writer}".encode()).hexdigest(), 16) % 100
    return next(name for name, upper in SPLIT_BUCKETS if bucket < upper)


def build(source: Path, out: Path, terms: str, salt: str, min_lines: int = 2000) -> dict[str, Any]:
    """SOURCE/<writer>/<name>.<png|jpg|...> with <name>.txt beside it (UTF-8, the line as
    written; an empty file means illegible). `terms` records the licence or consent that
    allows training on this data; it is required and kept in the card."""
    if not terms.strip():
        raise SystemExit("--terms is required: the licence or consent that allows training")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    (out / "lines").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for writer_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        writer = writer_dir.name
        for img in sorted(writer_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_TYPES:
                continue
            txt = img.with_suffix(".txt")
            if not txt.is_file():
                skipped["no_transcription"] += 1
                continue
            text = " ".join(txt.read_text(encoding="utf-8").split())
            name = f"lines/l{len(rows):06d}{img.suffix.lower()}"
            shutil.copyfile(img, out / name)
            rows.append(
                {
                    "id": f"l{len(rows):06d}",
                    "image": name,
                    "text": text,
                    "illegible": not text,
                    "language": script_of(text) if text else "en",
                    "writer": writer,
                    "split": split_for(writer, salt),
                    "source": f"{writer}/{img.name}",
                }
            )
    for r in rows:
        check_record(r)
    check_writer_split(rows)
    (out / "lines.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    info = card(rows, skipped, salt, terms, min_lines)
    (out / "dataset.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), "utf-8")
    return info


def card(
    rows: list[dict[str, Any]], skipped: Counter[str], salt: str, terms: str, min_lines: int
) -> dict[str, Any]:
    usable = [r for r in rows if not r["illegible"]]
    by = Counter((r["split"], r["language"]) for r in usable)
    writers = {s: len({r["writer"] for r in rows if r["split"] == s}) for s in SPLITS}
    train = sum(n for (s, _), n in by.items() if s == "train")
    warnings = []
    if train < min_lines:
        warnings.append(f"{train} training lines; the experimental minimum is {min_lines}")
    warnings += [f"{s} has only {n} writers" for s, n in writers.items() if s != "train" and n < 5]
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "terms": terms,
        "split_salt": salt,
        "lines": {"trainable": len(usable), "illegible": len(rows) - len(usable)},
        "by_split_language": {f"{s}/{lang}": n for (s, lang), n in sorted(by.items())},
        "writers_by_split": writers,
        "skipped": dict(skipped),
        "warnings": warnings,
        "note": (
            "Validation and test splits hold out whole writers but come from the same "
            "collection. They guide training; they are not evidence of real-world accuracy."
        ),
    }


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    """Photo and pen variation seen on phone pictures of handwriting. Mild on purpose:
    a distorted '1' that becomes a '7' teaches the wrong label."""
    img = img.convert("RGB")
    if rng.random() < 0.7:
        img = img.rotate(rng.uniform(-3, 3), expand=True, fillcolor="white")
    if rng.random() < 0.5:
        w, h = img.size
        dx = int(w * rng.uniform(0, 0.04))
        img = img.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1, rng.uniform(-0.15, 0.15), 0, 0, 1, 0),
            fillcolor="white",
        ).crop((dx // 2, 0, w - dx // 2, h))  # slant
    if rng.random() < 0.3:
        img = img.filter(
            ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3)
        )
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    return img
