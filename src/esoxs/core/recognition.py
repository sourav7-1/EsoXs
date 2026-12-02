"""Recogniser adapters behind one interface: the training loop, evaluation and the
service never depend on the architecture.

- TrOCR (transformers VisionEncoderDecoder), fine-tuned from a pretrained checkpoint.
- CRNN + CTC with an ImageNet-pretrained ResNet-18 trunk and a character set built from
  the training lines (Latin and Bangla code points, NFC).

Confidences are each model's own sequence probability. They are uncalibrated: compare
them only within one model version, and use them to flag text for review, never to
accept it.
"""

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


def tokenizer_report(tokenizer: Any, lines: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    """Tokens per character and unknown-token rate per language. TrOCR's English
    tokenizer has no Bangla vocabulary: Bangla falls back to bytes (several tokens per
    character), which costs sequence length and accuracy. Recorded with every run."""
    out: dict[str, dict[str, float]] = {}
    for lang in sorted({lang for _, lang in lines}):
        texts = [nfc(t) for t, la in lines if la == lang]
        ids = [tokenizer(t, add_special_tokens=False).input_ids for t in texts]
        chars = sum(len(t) for t in texts) or 1
        tokens = sum(len(i) for i in ids)
        unk = sum(x == tokenizer.unk_token_id for i in ids for x in i)
        out[lang] = {
            "tokens_per_char": round(tokens / chars, 3),
            "unk_rate": round(unk / max(tokens, 1), 4),
        }
    return out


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


class _CRNNNet(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        f = self.cnn(x).mean(2).permute(0, 2, 1)  # (B, T, 256): one step per 16 px of width
        out, _ = self.rnn(f)
        return torch.log_softmax(self.fc(out), -1)  # (B, T, C)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CRNN:
    arch = "crnn"

    def __init__(self, charset: Charset, height: int = 64, pretrained: bool = True) -> None:
        self.charset = charset
        self.height = height
        self.net = _CRNNNet(len(charset), pretrained)
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    @classmethod
    def load(cls, path: Path) -> "CRNN":
        meta = json.loads((path / "htr.json").read_text(encoding="utf-8"))
        model = cls(Charset(meta["charset"]), meta["height"], pretrained=False)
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

    def _batch(self, images: list[Image.Image]) -> Tensor:
        """Same height, aspect kept, padded with white to the widest line in the batch."""
        resized = []
        for img in images:
            w, h = img.size
            width = max(32, min(2048, round(w * self.height / max(h, 1))))
            resized.append(
                img.convert("RGB").resize((width, self.height), Image.Resampling.BILINEAR)
            )
        width = max(i.size[0] for i in resized)
        batch = torch.ones(len(resized), 3, self.height, width)
        for n, img in enumerate(resized):
            t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
            t = t.view(self.height, img.size[0], 3).permute(2, 0, 1).float() / 255
            batch[n, :, :, : img.size[0]] = t
        return ((batch - _MEAN) / _STD).to(self.device)

    def loss(self, images: list[Image.Image], texts: list[str]) -> Tensor:
        logp = self.net(self._batch(images))  # (B, T, C)
        targets = [torch.tensor(self.charset.encode(t), dtype=torch.long) for t in texts]
        return self.ctc(  # type: ignore[no-any-return]
            logp.permute(1, 0, 2),
            torch.cat(targets).to(self.device),
            torch.full((len(texts),), logp.shape[1], dtype=torch.long),
            torch.tensor([len(t) for t in targets], dtype=torch.long),
        )

    @torch.no_grad()
    def predict(self, images: list[Image.Image], nbest: int = 1) -> list[Prediction]:
        """Greedy CTC decoding; n-best is the single best path. ponytail: greedy only;
        add prefix beam search when n-best from CRNN is needed for matching."""
        logp = self.net(self._batch(images))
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
        meta = {"arch": self.arch, "height": self.height, "charset": self.charset.chars}
        (path / "htr.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
