"""Recognise one or more images and print the text with per-line confidence.

    uv run python examples/predict.py MODELS_DIR image.jpg [image2.jpg ...]

Needs a trained, registered model (docs/training.md); none ships with Esoxs.
"""

import sys

from esoxs import HandwritingRecognizer, ModelNotFoundError

try:
    recognizer = HandwritingRecognizer(model="general", models_dir=sys.argv[1])
except ModelNotFoundError as exc:
    sys.exit(str(exc))

for path, result in zip(sys.argv[2:], recognizer.predict_batch(sys.argv[2:]), strict=True):
    print(f"== {path}  ({result.model}, {result.status})")
    for line in result.lines:
        flag = "" if line.confidence >= 0.9 else "  <- check"
        print(f"{line.confidence:5.0%}  {line.text}{flag}")
