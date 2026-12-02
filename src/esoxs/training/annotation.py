"""Line annotation records and the rules every dataset must pass before training.

One record per line in lines.jsonl:
    {"id", "image", "text", "illegible", "language", "writer", "split", ...}
Extra keys are kept (applications add their own labels). `writer` is a pseudonym of the
person whose handwriting it is; it drives the split, so no writer is in two splits.
"""

import re
import unicodedata
from typing import Any

LANGUAGES = ("en", "bn", "mixed")
SPLITS = ("train", "val", "test")
REQUIRED = ("id", "image", "text", "illegible", "language", "writer", "split")
_BANGLA = re.compile(r"[ঀ-৿]")
_LATIN = re.compile(r"[A-Za-z]")


def script_of(text: str) -> str:
    """Language label from the transcription itself."""
    bn, en = bool(_BANGLA.search(text)), bool(_LATIN.search(text))
    return "mixed" if bn and en else "bn" if bn else "en"


def check_record(r: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED if k not in r]
    if missing:
        raise ValueError(f"line {r.get('id')}: missing {missing}")
    if r["language"] not in LANGUAGES or r["split"] not in SPLITS:
        raise ValueError(f"line {r['id']}: bad language or split")
    if not r["illegible"] and not str(r["text"]).strip():
        raise ValueError(f"line {r['id']}: empty text must be marked illegible")
    if ".." in str(r["image"]).replace("\\", "/").split("/"):
        raise ValueError(f"line {r['id']}: image path leaves the dataset")


def check_writer_split(rows: list[dict[str, Any]]) -> None:
    seen: dict[object, object] = {}
    for r in rows:
        if seen.setdefault(r["writer"], r["split"]) != r["split"]:
            raise ValueError(f"writer {r['writer']} is in more than one split: data leak")


def agreement_cer(a: list[str], b: list[str]) -> float:
    """Character disagreement between two annotators' transcriptions of the same lines:
    the human ceiling for that handwriting. Kept with the dataset card."""
    from esoxs.training.train import edit_distance

    n = unicodedata.normalize
    chars = sum(len(n("NFC", x)) for x in a)
    dist = sum(edit_distance(n("NFC", x), n("NFC", y)) for x, y in zip(a, b, strict=True))
    return dist / max(chars, 1)
