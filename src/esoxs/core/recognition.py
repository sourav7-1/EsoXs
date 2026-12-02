"""Recogniser adapters behind one interface: the training loop, evaluation and the
service never depend on the architecture.

- TrOCR (transformers VisionEncoderDecoder), fine-tuned from a pretrained checkpoint.
- CRNN + CTC with an ImageNet-pretrained ResNet-18 trunk and a character set built from
  the training lines (Latin and Bangla code points, NFC).

Confidences are each model's own sequence probability. They are uncalibrated: compare
them only within one model version, and use them to flag text for review, never to
accept it.
"""

import itertools
import json
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import torch
from PIL import Image
from torch import Tensor, nn

Prediction = list[tuple[str, float]]  # n-best: (text, probability)


class Recogniser(Protocol):
    arch: str

    def to(self, device: torch.device) -> None: ...
    def parameters(self) -> Iterator[nn.Parameter]: ...
    def train(self, mode: bool = True) -> None: ...
    def loss(self, images: list[Image.Image], texts: list[str]) -> Tensor: ...
    def predict(self, images: list[Image.Image], nbest: int = 1) -> list[Prediction]: ...
    def save(self, path: Path) -> None: ...


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def load(path: Path) -> Recogniser:
    meta = json.loads((path / "htr.json").read_text(encoding="utf-8"))
    if meta["arch"] == "trocr":
        return TrOCR.from_pretrained(str(path), max_length=meta["max_length"])
    if meta["arch"] == "crnn":
        return CRNN.load(path)
    raise ValueError(f"unknown arch {meta['arch']!r}")


def build(cfg: dict[str, Any], train_texts: list[str]) -> Recogniser:
    if cfg["arch"] == "trocr":
        return TrOCR.from_pretrained(cfg["pretrained"], max_length=cfg.get("max_length", 64))
    if cfg["arch"] == "crnn":
        return CRNN(
            Charset.from_texts(train_texts),
            height=cfg.get("image_height", 64),
            pretrained=cfg.get("pretrained_backbone", True),
        )
    raise ValueError(f"unknown arch {cfg['arch']!r}")


# --- TrOCR ------------------------------------------------------------------------------------


class TrOCR:
    arch = "trocr"

    def __init__(self, model: Any, processor: Any, max_length: int = 64) -> None:
        self.model = model
        self.processor = processor
        self.max_length = max_length
        tok, cfg = processor.tokenizer, model.config
        # Fine-tuning needs these set; some checkpoints leave them empty.
        if cfg.decoder_start_token_id is None:
            cfg.decoder_start_token_id = (
                tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
            )
        if cfg.pad_token_id is None:
            cfg.pad_token_id = tok.pad_token_id
        if cfg.eos_token_id is None:
            cfg.eos_token_id = (
                tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
            )
        cfg.vocab_size = cfg.decoder.vocab_size

    @classmethod
    def from_pretrained(cls, name_or_path: str, max_length: int = 64) -> "TrOCR":
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        return cls(
            VisionEncoderDecoderModel.from_pretrained(name_or_path),
            TrOCRProcessor.from_pretrained(name_or_path),
            max_length,
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: torch.device) -> None:
        self.model.to(device)

    def parameters(self) -> Iterator[nn.Parameter]:
        return self.model.parameters()  # type: ignore[no-any-return]

    def train(self, mode: bool = True) -> None:
        self.model.train(mode)

    def _pixels(self, images: list[Image.Image]) -> Tensor:
        rgb = [i.convert("RGB") for i in images]
        return self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)  # type: ignore[no-any-return]

    def loss(self, images: list[Image.Image], texts: list[str]) -> Tensor:
        tok = self.processor.tokenizer
        labels = tok(
            [nfc(t) for t in texts],
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).input_ids
        labels[labels == tok.pad_token_id] = -100  # padding is not a target
        out = self.model(pixel_values=self._pixels(images), labels=labels.to(self.device))
        return out.loss  # type: ignore[no-any-return]

    @torch.no_grad()
    def predict(self, images: list[Image.Image], nbest: int = 1) -> list[Prediction]:
        out = self.model.generate(
            self._pixels(images),
            num_beams=max(4, nbest),
            num_return_sequences=nbest,
            max_new_tokens=self.max_length,
            output_scores=True,
            return_dict_in_generate=True,
        )
        texts = self.processor.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        probs = out.sequences_scores.exp().tolist()  # length-normalised log-probability
        return [
            [(texts[i * nbest + k].strip(), float(probs[i * nbest + k])) for k in range(nbest)]
            for i in range(len(images))
        ]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        meta = {"arch": self.arch, "max_length": self.max_length}
        (path / "htr.json").write_text(json.dumps(meta), encoding="utf-8")


def tokenizer_report(
    tokenizer: Any, lines: list[tuple[str, str]], max_length: int | None = None
) -> dict[str, dict[str, Any]]:
    """How a TrOCR tokenizer encodes the training text, per language. Recorded with
    every run; `tokenizer_problems` turns it into reasons to refuse training.

    Tokenizers differ: a byte-level BPE (trocr-base/large) spells Bangla as UTF-8 bytes
    (several tokens per character, but lossless); a SentencePiece vocabulary
    (trocr-small) turns characters it lacks into <unk>, which the model can never
    write back. Only measuring the actual tokenizer tells which.

    - tokens_per_char, unk_rate: sequence cost and unknown tokens.
    - lines_altered: lines that do not decode back to themselves (characters replaced,
      dropped or <unk>), with `altered_examples`.
    - lines_truncated: lines longer than max_length tokens (their label would be cut).
    """
    from esoxs.core.postprocessing import clean

    out: dict[str, dict[str, Any]] = {}
    for lang in sorted({lang for _, lang in lines}):
        texts = [clean(t) for t, la in lines if la == lang]
        ids = [tokenizer(t, add_special_tokens=False).input_ids for t in texts]
        chars = sum(len(t) for t in texts) or 1
        tokens = sum(len(i) for i in ids)
        unk = sum(x == tokenizer.unk_token_id for i in ids for x in i)
        decoded = [
            clean(
                tokenizer.decode(i, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            )
            for i in ids
        ]
        altered = [(t, d) for t, d in zip(texts, decoded, strict=True) if t != d]
        out[lang] = {
            "lines": len(texts),
            "tokens_per_char": round(tokens / chars, 3),
            "unk_rate": round(unk / max(tokens, 1), 4),
            "lines_altered": len(altered),
            "altered_examples": [{"text": t, "decoded": d} for t, d in altered[:5]],
            # +2: the start and end tokens the label carries
            "lines_truncated": sum(len(i) + 2 > max_length for i in ids) if max_length else 0,
            "max_tokens": max((len(i) for i in ids), default=0),
        }
    return out


def tokenizer_problems(report: dict[str, dict[str, Any]]) -> list[str]:
    """Why a tokenizer cannot be trained on this text; empty when it can."""
    problems = []
    for lang, r in report.items():
        if r["unk_rate"] > 0 or r["lines_altered"]:
            problems.append(
                f"{lang}: {r['lines_altered']}/{r['lines']} lines do not survive the tokenizer "
                f"(unknown-token rate {r['unk_rate']:.2%}), e.g. {r['altered_examples'][:1]}"
            )
        if r["lines_truncated"]:
            problems.append(
                f"{lang}: {r['lines_truncated']}/{r['lines']} lines exceed max_length "
                f"(longest {r['max_tokens']} tokens + 2); raise max_length"
            )
    return problems


# --- CRNN + CTC -------------------------------------------------------------------------------


class Charset:
    """Index 0 is the CTC blank. Built from training transcriptions only."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}

    @classmethod
    def from_texts(cls, texts: list[str]) -> "Charset":
        return cls(sorted({c for t in texts for c in nfc(t)}))

    def __len__(self) -> int:
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in nfc(text) if c in self.index]  # unseen chars dropped

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i - 1] for i in ids)


X_STRIDE = 8  # px of input width per CTC time step; checkpoints before htr.json had it: 16
LEGACY_X_STRIDE = 16


class _CRNNNet(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool, x_stride: int = X_STRIDE) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        if x_stride not in (8, 16):
            raise ValueError(f"x_stride must be 8 or 16, not {x_stride}")
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        if x_stride == 8:
            # layer3 halves height only. Same weights and shapes, twice the time steps: a
            # Bangla line is ~3 code points per written glyph and CTC needs one step each.
            r.layer3[0].conv1.stride = (2, 1)
            r.layer3[0].downsample[0].stride = (2, 1)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        f = self.cnn(x).mean(2).permute(0, 2, 1)  # (B, T, 256): one step per x_stride px
        out, _ = self.rnn(f)
        return torch.log_softmax(self.fc(out), -1)  # (B, T, C)


def ctc_steps_needed(ids: list[int]) -> int:
    """Fewest time steps CTC needs for a target: one per label plus a blank between
    each pair of equal neighbours ("aa" needs a-blank-a)."""
    return len(ids) + sum(a == b for a, b in itertools.pairwise(ids))


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CRNN:
    """Lines whose target needs more CTC steps than the image gives cannot be learned.
    They are left out of the loss (never turned into a silent zero) and counted in
    `ctc_skipped`, which training logs per epoch."""

    arch = "crnn"

    def __init__(
        self,
        charset: Charset,
        height: int = 64,
        pretrained: bool = True,
        x_stride: int = X_STRIDE,
    ) -> None:
        self.charset = charset
        self.height = height
        self.x_stride = x_stride
        self.net = _CRNNNet(len(charset), pretrained, x_stride)
        self.ctc = nn.CTCLoss(blank=0, reduction="none", zero_infinity=False)
        self.ctc_skipped = 0

    @classmethod
    def load(cls, path: Path) -> "CRNN":
        meta = json.loads((path / "htr.json").read_text(encoding="utf-8"))
        model = cls(
            Charset(meta["charset"]),
            meta["height"],
            pretrained=False,
            x_stride=meta.get("x_stride", LEGACY_X_STRIDE),
        )
        model.net.load_state_dict(
            torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        )
        return model

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    def to(self, device: torch.device) -> None:
        self.net.to(device)

    def parameters(self) -> Iterator[nn.Parameter]:
        return self.net.parameters()

    def train(self, mode: bool = True) -> None:
        self.net.train(mode)

    def width(self, size: tuple[int, int]) -> int:
        """Input width of a line image of this (w, h) after scaling to the model height."""
        w, h = size
        return max(32, min(2048, round(w * self.height / max(h, 1))))

    def steps(self, width: int) -> int:
        """CTC time steps the network produces for an input this wide: four stride-2
        stages (conv1, maxpool, layer2, layer3) with layer3 at stride 1 when x_stride is 8;
        each rounds up (kernel 2p+1, padding p)."""
        for stride in (2, 2, 2, 2 if self.x_stride == 16 else 1):
            width = -(-width // stride)
        return width

    def feasible(self, size: tuple[int, int], text: str) -> bool:
        return self.steps(self.width(size)) >= ctc_steps_needed(self.charset.encode(text))

    def _batch(self, images: list[Image.Image]) -> tuple[Tensor, list[int]]:
        """Same height, aspect kept, padded with white to the widest line in the batch;
        with each line's own width before padding."""
        resized = [
            img.convert("RGB").resize(
                (self.width(img.size), self.height), Image.Resampling.BILINEAR
            )
            for img in images
        ]
        widths = [i.size[0] for i in resized]
        batch = torch.ones(len(resized), 3, self.height, max(widths))
        for n, img in enumerate(resized):
            t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
            t = t.view(self.height, img.size[0], 3).permute(2, 0, 1).float() / 255
            batch[n, :, :, : img.size[0]] = t
        return ((batch - _MEAN) / _STD).to(self.device), widths

    def loss(self, images: list[Image.Image], texts: list[str]) -> Tensor:
        pixels, widths = self._batch(images)
        logp = self.net(pixels)  # (B, T, C)
        targets = [self.charset.encode(t) for t in texts]
        # Each line's own steps: the white padding to the batch width is not its input.
        steps = [min(self.steps(w), logp.shape[1]) for w in widths]
        keep = [i for i, t in enumerate(targets) if steps[i] >= ctc_steps_needed(t)]
        self.ctc_skipped += len(targets) - len(keep)
        if not keep:  # every line too long for its image: no gradient, counted above
            return logp.sum() * 0.0
        losses = self.ctc(
            logp[keep].permute(1, 0, 2),
            torch.tensor([i for k in keep for i in targets[k]], dtype=torch.long).to(self.device),
            torch.tensor([steps[k] for k in keep], dtype=torch.long),
            torch.tensor([len(targets[k]) for k in keep], dtype=torch.long),
        )
        lengths = torch.tensor([max(len(targets[k]), 1) for k in keep], device=losses.device)
        return (losses / lengths).mean()  # the same scale as CTCLoss(reduction="mean")

    @torch.no_grad()
    def predict(self, images: list[Image.Image], nbest: int = 1) -> list[Prediction]:
        """Greedy CTC decoding; n-best is the single best path. ponytail: greedy only;
        add prefix beam search when n-best from CRNN is needed for matching."""
        logp = self.net(self._batch(images)[0])
        best, idx = logp.max(-1)
        out: list[Prediction] = []
        for b in range(len(images)):
            ids, scores, prev = [], [], 0
            for t, i in enumerate(idx[b].tolist()):
                if i != 0 and i != prev:
                    ids.append(i)
                    scores.append(best[b, t].item())
                prev = i
            prob = float(torch.tensor(scores).mean().exp()) if scores else 0.0
            out.append([(self.charset.decode(ids), prob)])
        return out

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "model.pt")
        meta = {
            "arch": self.arch,
            "height": self.height,
            "x_stride": self.x_stride,
            "charset": self.charset.chars,
        }
        (path / "htr.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
