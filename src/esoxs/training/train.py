"""Fine-tune a recogniser on a line dataset (docs/training.md).

    esoxs train configs/trocr_small_en.json

Each run gets a version id `<arch>-<date>-<config hash>-<data hash>` and a directory under
`runs_dir` with config.json, env.json (versions, git commit, device, dataset card,
tokenizer report), metrics.jsonl (per epoch), best/ (lowest validation CER) and
model_card.json. Only the train and val splits are read here; the test split is for
`esoxs evaluate`, and the real judgement is an evaluation on independent real-world data.
"""

import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from esoxs.core.recognition import (
    CRNN,
    Recogniser,
    TrOCR,
    build,
    nfc,
    tokenizer_problems,
    tokenizer_report,
)
from esoxs.models.model_config import load_config
from esoxs.training.dataset import Line, augment, dataset_hash, load_lines


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pairs: list[tuple[str, str]]) -> float:
    """Character error rate over (truth, prediction) pairs, NFC-normalised."""
    chars = sum(len(nfc(t)) for t, _ in pairs)
    return sum(edit_distance(nfc(t), nfc(p)) for t, p in pairs) / max(chars, 1)


def score_lines(model: Recogniser, lines: list[Line], batch_size: int) -> dict[str, Any]:
    model.train(False)
    pairs: list[tuple[str, str, str]] = []
    for i in range(0, len(lines), batch_size):
        chunk = lines[i : i + batch_size]
        preds = model.predict([Image.open(x.image) for x in chunk], nbest=1)
        pairs += [(x.text, p[0][0], x.language) for x, p in zip(chunk, preds, strict=True)]
    by_lang = {
        lang: round(cer([(t, p) for t, p, la in pairs if la == lang]), 4)
        for lang in sorted({la for *_, la in pairs})
    }
    return {
        "cer": round(cer([(t, p) for t, p, _ in pairs]), 4),
        "cer_by_language": by_lang,
        "n": len(pairs),
    }


def ctc_report(model: CRNN, train: list[Line], val: list[Line]) -> dict[str, Any]:
    """Lines whose transcription needs more CTC time steps than their image gives.
    Augmentation changes widths slightly, so the loss also checks every batch."""
    out: dict[str, Any] = {"x_stride": model.x_stride, "height": model.height}
    for name, lines in (("train", train), ("val", val)):
        bad = []
        for x in lines:
            with Image.open(x.image) as img:  # reads the header only
                if not model.feasible(img.size, x.text):
                    bad.append(x.id)
        out[f"{name}_infeasible"] = len(bad)
        out[f"{name}_infeasible_ids"] = bad[:20]
    return out


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run(config: Path | dict[str, Any]) -> Path:
    cfg = load_config(config)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    data = Path(cfg["data"])
    langs = cfg["languages"]
    train_lines = load_lines(data, "train", langs)
    val_lines = load_lines(data, "val", langs)
    if not train_lines or not val_lines:
        raise SystemExit("No train or val lines for these languages.")
    if len(train_lines) < cfg["min_train_lines"] and not cfg["allow_small_dataset"]:
        raise SystemExit(
            f"{len(train_lines)} training lines; the experimental minimum is "
            f"{cfg['min_train_lines']}. Set allow_small_dataset only for pipeline tests."
        )
    data_hash = dataset_hash(data)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    # Same config on the same data gives the same id; never overwrite an earlier run.
    version = f"{cfg['arch']}-{datetime.now(UTC):%Y%m%d}-{cfg_hash[:6]}-{data_hash[:6]}"
    run_dir = Path(cfg["runs_dir"]) / version
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build(cfg, [x.text for x in train_lines])
    checks: dict[str, Any] = {}
    if isinstance(model, TrOCR):
        checks["tokenizer"] = tokenizer_report(
            model.processor.tokenizer,
            [(x.text, x.language) for x in train_lines + val_lines],
            cfg["max_length"],
        )
        problems = tokenizer_problems(checks["tokenizer"])
        if problems:
            raise SystemExit(
                "The tokenizer cannot represent this training text; a model trained on it "
                "would learn replaced or cut labels. Train these languages with crnn, use a "
                "tokenizer that covers them, or leave them out with `languages`.\n"
                + "\n".join(problems)
            )
    if isinstance(model, CRNN):
        checks["ctc"] = ctc_report(model, train_lines, val_lines)
        if checks["ctc"]["train_infeasible"]:
            print(
                f"warning: {checks['ctc']['train_infeasible']} training lines are too long "
                "for their image width; they are left out of the loss. See env.json `ctc`.",
                file=sys.stderr,
            )
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    model.to(device)
    env: dict[str, Any] = {
        "version": version,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "git_commit": _git_commit(),
        "dataset_sha256": data_hash,
        "dataset_card": json.loads((data / "dataset.json").read_text(encoding="utf-8"))
        if (data / "dataset.json").is_file()
        else None,
        "lines": {"train": len(train_lines), "val": len(val_lines)},
        **checks,
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "env.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    bs = cfg["batch_size"]
    steps_per_epoch = (len(train_lines) + bs - 1) // bs
    total = cfg["max_steps"] or steps_per_epoch * cfg["epochs"]
    warmup = max(1, int(total * cfg["warmup_ratio"]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(total - warmup, 1)))
    )
    use_amp = device.type == "cuda" and cfg["fp16"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(cfg["seed"])
    best, stale, step = float("inf"), 0, 0
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train(True)
            if isinstance(model, CRNN):
                model.ctc_skipped = 0
            order = train_lines[:]
            rng.shuffle(order)
            started, losses = time.monotonic(), []
            for i in range(0, len(order), bs):
                chunk = order[i : i + bs]
                images = [Image.open(x.image).convert("RGB") for x in chunk]
                if cfg["augment"]:
                    images = [augment(im, rng) for im in images]
                with torch.autocast(device.type, enabled=use_amp):
                    loss = model.loss(images, [x.text for x in chunk])
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
                step += 1
                if step >= total:
                    break
            val = score_lines(model, val_lines, bs)
            row = {
                "epoch": epoch, "step": step, "loss": round(sum(losses) / len(losses), 4),
                "val": val, "seconds": round(time.monotonic() - started, 1),
            }  # fmt: skip
            if isinstance(model, CRNN):
                row["ctc_skipped"] = model.ctc_skipped  # lines too long for their image
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row))
            if val["cer"] < best:
                best, stale = val["cer"], 0
                model.save(run_dir / "best")
            else:
                stale += 1
            if stale >= cfg["patience"] or step >= total:
                break
    card = {
        "version": version,
        "arch": cfg["arch"],
        "best_val_cer": best,
        "status": "experimental",
        "warning": (
            "Validation CER on held-out writers of the training collection only. Not "
            "evaluated on independent real-world data; must not be described as working "
            "for any use until it is."
        ),
    }
    (run_dir / "best" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (run_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return run_dir
