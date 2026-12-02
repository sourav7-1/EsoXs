# Esoxs

Esoxs is a handwritten text recognition (HTR) engine. It takes an image and returns text, line boxes and a confidence per line. It handles:
- preprocessing;
- line detection;
- recognition with TrOCR or CRNN + CTC;
- training, evaluation and versioned checkpoints;
- access through a Python SDK, a REST API or a CLI.

> **Status: research stage. No trained model ships with Esoxs.**
> - There is no "general" model yet, and no accuracy figure exists for any language.
> - Bangla, English and mixed text are supported by the *design* (Unicode charset, per-language reporting), not by evidence.
> - Every test runs on tiny random models and synthetic typed text. The tests show the code runs end to end; they say nothing about recognition quality.
>
> See [docs/limitations.md](docs/limitations.md).

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> Esoxs && cd Esoxs
uv sync                 # CPU build of torch by default; see docs/training.md for CUDA
uv run pytest           # about 20 s on CPU
```

## Use

You need a checkpoint first. Train one (see [docs/training.md](docs/training.md)), register it, and give it an alias:
```bash
uv run esoxs registry --models-dir /data/esoxs/models alias general <version>
```

**Python:**
```python
from esoxs import HandwritingRecognizer

recognizer = HandwritingRecognizer(model="general", models_dir="/data/esoxs/models")
result = recognizer.predict("handwritten_note.jpg")
print(result.text)  # lines joined with "\n"
print(result.confidence)  # the weakest line's confidence (uncalibrated)
for line in result.lines:
    print(line.box, line.text, line.nbest)

results = recognizer.predict_batch(["a.jpg", "b.jpg"])
```

`model` accepts three things: an alias, a version id, or a checkpoint directory. If the model cannot be found, Esoxs raises `ModelNotFoundError` rather than falling back to something else.

If you already have line boxes (fractions of the image), pass them in. Esoxs then reads exactly those boxes, with no resizing, deskewing or detection:
```python
from esoxs import Box

recognizer.predict(image_bytes, regions=[Box(0.1, 0.4, 0.6, 0.05)], nbest=3)
```

**CLI** (JSON Lines output, one object per image):
```bash
uv run esoxs predict scans/*.jpg --model general --models-dir /data/esoxs/models
uv run esoxs predict note.jpg --text
```

**REST:**
```bash
ESOXS_MODEL=general ESOXS_MODELS_DIR=/data/esoxs/models uv run uvicorn esoxs.api.main:app --port 8090
curl --data-binary @note.jpg -H "Content-Type: image/jpeg" localhost:8090/v1/recognize/file
```
See `src/esoxs/api/main.py` for the full contract. The service has no authentication, so run it on an internal network only.

## How it works

```
image ─► preprocessing ─► line detection ─► recognition ─► postprocessing ─► Result
         EXIF, resize,    projection        TrOCR | CRNN   NFC, whitespace     text, lines,
         deskew           profile           n-best         (never corrects)    confidence
```

| Package | Contents |
|---|---|
| `esoxs.core` | `preprocessing`, `detection`, `recognition` (TrOCR, CRNN + CTC), `postprocessing`, `pipeline` (SDK) |
| `esoxs.training` | `dataset` (format, building, writer-level splits, augmentation), `annotation` (record rules, annotator agreement), `train`, `evaluate` |
| `esoxs.models` | `registry` (versions, status, aliases), `model_config` (validated training config) |
| `esoxs.api`, `esoxs.cli` | REST service and command line |

Design rules:
- **Esoxs reads; it does not correct.** No spelling or dictionary correction. Applications (for example HealthIO, with its medicine dictionary) do that on top of Esoxs, as a suggestion shown next to the reading.
- **Recognisers see raw pixels.** Crops come from the page after geometric correction only. Denoising and contrast are used for detection only, so a model sees at inference the same kind of pixels it saw in training.
- **No hidden fallbacks.** An unknown model is an error. An unreadable image is an error. Low confidence stays low.
- **Weights and data never live in this repository.** `.gitignore` blocks `checkpoints/`, `*.pt` and `*.safetensors`.

## Documentation

- [docs/training.md](docs/training.md): dataset format, building a dataset, training, evaluation, registry.
- [docs/healthio-integration.md](docs/healthio-integration.md): how HealthIO uses Esoxs.
- [docs/limitations.md](docs/limitations.md): what is implemented, what is tested, and what needs real data.
