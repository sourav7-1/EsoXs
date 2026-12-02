"""Training mechanics with tiny, randomly initialised models on synthetic typed lines (no
download, no real data): data rules, config validation, training, checkpoints, versioning,
registry, dataset building. They say nothing about accuracy.
"""
# ruff: noqa: RUF001  (Bangla text is part of these tests)

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import TEXTS, line_image
from pydantic import ValidationError

from esoxs.core.recognition import CRNN, Charset, TrOCR, load
from esoxs.models import registry
from esoxs.models.model_config import load_config
from esoxs.training.annotation import agreement_cer, check_writer_split
from esoxs.training.dataset import build, load_lines
from esoxs.training.evaluate import evaluate, render
from esoxs.training.train import cer, run


def _cfg(tmp_path: Path, dataset: Path, **kw: Any) -> dict[str, Any]:
    return {
        "data": str(dataset), "runs_dir": str(tmp_path / "runs"), "epochs": 1, "max_steps": 2,
        "batch_size": 4, "lr": 1e-3, "seed": 1, "augment": True, "allow_small_dataset": True, **kw,
    }  # fmt: skip


def test_data_rules(dataset: Path) -> None:
    train = load_lines(dataset, "train")
    assert len(train) == 8  # the illegible line is never a training target
    assert {x.writer for x in train} == {"w1", "w2"}
    assert {x.language for x in load_lines(dataset, "train", ["bn"])} == {"bn"}
    with pytest.raises(ValueError, match="data leak"):
        check_writer_split([{"writer": "w1", "split": "train"}, {"writer": "w1", "split": "test"}])
    assert cer([("abcd", "abed")]) == 0.25


def test_small_dataset_needs_explicit_flag(tmp_path: Path, dataset: Path) -> None:
    cfg = _cfg(tmp_path, dataset, arch="crnn", pretrained_backbone=False)
    cfg.pop("allow_small_dataset")
    with pytest.raises(SystemExit, match="experimental minimum is 2000"):
        run(cfg)


def test_charset_handles_bangla() -> None:
    cs = Charset.from_texts(TEXTS)
    ids = cs.encode("খাবারের ১+০+১")
    assert cs.decode(ids) == "খাবারের ১+০+১"
    assert cs.encode("Ω") == []  # unseen characters cannot be produced


def test_crnn_train_checkpoint_and_registry(tmp_path: Path, dataset: Path) -> None:
    run_dir = run(_cfg(tmp_path, dataset, arch="crnn", pretrained_backbone=False))
    for name in ("config.json", "env.json", "metrics.jsonl", "model_card.json", "best/model.pt"):
        assert (run_dir / name).is_file(), name
    card = json.loads((run_dir / "model_card.json").read_text())
    assert card["status"] == "experimental"
    assert "Not evaluated on independent real-world data" in card["warning"]
    assert run_dir.name.startswith("crnn-") and run_dir.name == card["version"]
    env = json.loads((run_dir / "env.json").read_text())
    assert env["lines"] == {"train": 8, "val": 4}

    model = load(run_dir / "best")
    assert isinstance(model, CRNN)
    [[(text, prob)]] = model.predict([line_image("Zentavo")])
    assert isinstance(text, str)
    assert 0.0 <= prob <= 1.0

    runs = run_dir.parent
    assert registry.read(runs)["versions"][card["version"]]["status"] == "experimental"
    with pytest.raises(SystemExit, match="needs --evidence"):
        registry.set_status(runs, card["version"], "candidate", None, "")
    report = tmp_path / "comparison.md"
    report.write_text("synthetic")
    registry.set_status(runs, card["version"], "candidate", report, "smoke test")
    entry = registry.read(runs)["versions"][card["version"]]
    assert entry["status"] == "candidate"
    assert entry["history"][0]["evidence"] == str(report)


def _tiny_trocr(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (
        PreTrainedTokenizerFast,
        TrOCRConfig,
        TrOCRForCausalLM,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
        ViTConfig,
        ViTImageProcessor,
        ViTModel,
    )

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        TEXTS * 5,
        trainers.BpeTrainer(vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>"]),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
        unk_token="<unk>", cls_token="<s>", sep_token="</s>",
    )  # fmt: skip
    processor = TrOCRProcessor(
        image_processor=ViTImageProcessor(size={"height": 32, "width": 32}), tokenizer=fast
    )
    encoder = ViTModel(
        ViTConfig(
            image_size=32,
            patch_size=8,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
    )
    decoder = TrOCRForCausalLM(
        TrOCRConfig(
            vocab_size=len(fast),
            d_model=32,
            decoder_layers=1,
            decoder_attention_heads=2,
            decoder_ffn_dim=64,
            cross_attention_hidden_size=32,
            pad_token_id=fast.pad_token_id,
            bos_token_id=fast.bos_token_id,
            eos_token_id=fast.eos_token_id,
            decoder_start_token_id=fast.bos_token_id,
        )
    )
    TrOCR(VisionEncoderDecoderModel(encoder=encoder, decoder=decoder), processor, 24).save(path)


def test_trocr_fine_tune_from_a_saved_checkpoint(tmp_path: Path, dataset: Path) -> None:
    base = tmp_path / "tiny-trocr"
    _tiny_trocr(base)
    run_dir = run(_cfg(tmp_path, dataset, arch="trocr", pretrained=str(base), max_length=24))
    env = json.loads((run_dir / "env.json").read_text())
    assert set(env["tokenizer"]) == {"bn", "en", "mixed"}  # Bangla coverage is recorded
    model = load(run_dir / "best")
    assert isinstance(model, TrOCR)
    [preds] = model.predict([line_image("Zentavo")], nbest=2)
    assert len(preds) == 2
    assert all(0.0 <= p <= 1.0 for _, p in preds)


def test_config_rejects_typos_and_scratch_trocr(tmp_path: Path, dataset: Path) -> None:
    with pytest.raises(ValidationError, match="learning_rate"):
        load_config({**_cfg(tmp_path, dataset, arch="crnn"), "learning_rate": 1})
    with pytest.raises(ValidationError, match="training from scratch"):
        load_config(_cfg(tmp_path, dataset, arch="trocr"))
    assert load_config(_cfg(tmp_path, dataset, arch="crnn"))["min_train_lines"] == 2000


def test_build_dataset_from_folders(tmp_path: Path) -> None:
    src = tmp_path / "src"
    for writer in ("alice", "bob", "chen", "dana"):
        (src / writer).mkdir(parents=True)
        for i, text in enumerate(TEXTS):
            line_image(text).save(src / writer / f"{i}.png")
            (src / writer / f"{i}.txt").write_text(text, encoding="utf-8")
    (src / "alice" / "blank.png").write_bytes((src / "alice" / "0.png").read_bytes())
    (src / "alice" / "blank.txt").write_text("", encoding="utf-8")
    (src / "alice" / "orphan.png").write_bytes((src / "alice" / "0.png").read_bytes())

    with pytest.raises(SystemExit, match="--terms is required"):
        build(src, tmp_path / "x", " ", "salt")
    out = tmp_path / "out"
    info = build(src, out, "CC-BY-4.0, synthetic test data", "salt")
    assert info["lines"] == {"trainable": 16, "illegible": 1}
    assert info["skipped"] == {"no_transcription": 1}
    assert info["terms"].startswith("CC-BY")
    assert any("experimental minimum is 2000" in w for w in info["warnings"])
    rows = [json.loads(x) for x in (out / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["language"] for r in rows if r["text"] == "খাবারের পরে"} == {"bn"}
    for writer in ("alice", "bob"):
        assert len({r["split"] for r in rows if r["writer"] == writer}) == 1
    with pytest.raises(SystemExit, match="not empty"):
        build(src, out, "terms", "salt")


def test_evaluation_report_and_annotator_agreement(dataset: Path, tiny_crnn: Path) -> None:
    report = evaluate(tiny_crnn, dataset, "test")
    assert report["model"] == "crnn-test" and report["n"] == 4
    assert set(report["cer_by_language"]) == {"bn", "en", "mixed"}
    assert "not an evaluation\non independent real-world data" in render(report)
    assert agreement_cer(["abcd", "xy"], ["abed", "xy"]) == pytest.approx(1 / 6)
