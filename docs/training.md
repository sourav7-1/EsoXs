# Training guide

> Do not start a real training run without a dataset whose licence or consent allows training. No trained model exists yet.
> A run's validation and test numbers describe its own collection. They are not real-world accuracy (see [limitations.md](limitations.md)).

## 1. Dataset format

A dataset is a directory:
```
DATASET/
  lines.jsonl     one record per text line
  lines/…         line images (one line of handwriting each)
  dataset.json    the card: terms, counts per split and language, warnings
```

One record:
```json
{"id": "l000012", "image": "lines/l000012.png", "text": "Tab. Zentavo 500mg ১+০+১",
 "illegible": false, "language": "mixed", "writer": "w-017", "split": "train"}
```

| Field | Rule |
|---|---|
| `text` | The line exactly as written, NFC. Never corrected. Unreadable characters are `[?]`. |
| `illegible` | `true` when nobody can read the line. Such lines are counted but never trained on. |
| `language` | `en`, `bn` or `mixed`, from the script of the text. |
| `writer` | A pseudonym of the person whose handwriting it is. Never a real name. |
| `split` | `train`, `val` or `test`, assigned **per writer**. |

Extra keys are kept, so applications can add their own labels.

Esoxs checks every record before training. It also checks that no writer appears in two splits; if one does, it stops with "data leak".

## 2. Building a dataset

**From folders of image + transcription pairs:**
```
SOURCE/<writer>/<name>.png   (or .jpg, .webp, .tif)
SOURCE/<writer>/<name>.txt   UTF-8, the line as written; an empty file means illegible
```
```bash
uv run esoxs dataset build SOURCE /data/esoxs/lines --terms "licence or consent reference" --salt <secret>
```
- `--terms` is required. It is stored in the card, so every model can be traced to the permission it was trained under.
- The salt decides which writers go to which split. Keep it with the dataset; changing it reshuffles the splits.

**From an application's own data** (such as HealthIO prescriptions, with consent and anonymisation rules): the application writes `lines.jsonl` itself. See [healthio-integration.md](healthio-integration.md).

**Sources:**
- Use only data you are allowed to train on.
- Do not download public handwriting datasets without checking their licence first. Several are research-only.
- Never put a dataset in this repository.

**Annotation:**
- Two annotators transcribe each line independently; a third settles differences.
- `esoxs.training.annotation.agreement_cer(a, b)` gives their character disagreement. That is the human ceiling for the handwriting; keep it in the card.

**Size:** training is refused below `min_train_lines` (default 2,000) unless `allow_small_dataset` is set. That flag exists only for pipeline tests. 2,000 lines is enough to see whether an approach is promising, not to ship it.

## 3. Choosing an architecture

| | TrOCR (`arch: trocr`) | CRNN + CTC (`arch: crnn`) |
|---|---|---|
| Start from | A pretrained checkpoint, e.g. `microsoft/trocr-small-handwritten` (required) | ImageNet ResNet-18 trunk |
| Bangla | Weak: its tokenizer has no Bangla vocabulary and falls back to bytes. The tokens-per-character figure is recorded in `env.json` | Native: the charset is built from the training text |
| Speed on CPU | Slow (beam search) | Fast |
| N-best | Beam search | Greedy only (one candidate) |

Start with `configs/trocr_small_en.json` for English and mixed lines, and `configs/crnn_bn_en.json` for all languages. Edit `data` and `runs_dir` in them first.

## 4. Training

```bash
uv run esoxs train configs/crnn_bn_en.json
```
- The config is validated, and unknown keys are rejected. All fields are in `src/esoxs/models/model_config.py`.
- GPU is used when available; fp16 runs on CUDA.
- For a CUDA build of torch, install the matching wheel from pytorch.org into the environment.

Each run gets a version id `<arch>-<date>-<config hash>-<data hash>` and a directory in `runs_dir`:

| File | Contents |
|---|---|
| `config.json` | The exact config |
| `env.json` | Versions, device, git commit, dataset hash and card, tokenizer report |
| `metrics.jsonl` | Loss and validation CER per epoch, per language |
| `best/` | The checkpoint with the lowest validation CER |
| `model_card.json` | Status `experimental`, plus a warning that the model is not evaluated on independent data |

## 5. Evaluation

```bash
uv run esoxs evaluate <version-or-path> /data/esoxs/lines --split test --out reports/<version>
```
This writes `report.md` and `report.json`, with CER overall and per language. The test split holds out whole writers, but they come from the same collection. Before any real use, evaluate on independent data collected elsewhere. An application may have its own harness for this; HealthIO's is its M1 evaluation.

## 6. Registry

```bash
uv run esoxs registry --models-dir /data/esoxs/models list
uv run esoxs registry --models-dir /data/esoxs/models status <version> candidate --evidence report.md
uv run esoxs registry --models-dir /data/esoxs/models alias general <version>
```
- **Statuses:** `experimental`, then `candidate`, then `rejected` or `retired`.
- A `candidate` needs an evidence file.
- Rejected and retired versions cannot be given an alias.
- The SDK and the API load models by alias (default `general`), version id or path.
