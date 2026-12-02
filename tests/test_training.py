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
from PIL import Image
from pydantic import ValidationError

from esoxs.core.recognition import (
    CRNN,
    Charset,
    TrOCR,
    ctc_steps_needed,
    load,
    tokenizer_problems,
    tokenizer_report,
)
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


def _tiny_trocr(path: Path, byte_level: bool = True, texts: list[str] = TEXTS) -> None:
    """byte_level: lossless for any script, like trocr-base. Otherwise a Metaspace BPE
    whose alphabet is `texts` only: unseen characters become <unk>, like trocr-small's
    SentencePiece vocabulary does with Bangla."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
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
    if byte_level:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
    else:
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
    tok.train_from_iterator(
        texts * 5,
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
    assert all(r["lines_altered"] == 0 for r in env["tokenizer"].values())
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


# --- CTC length (CRNN) ----------------------------------------------------------------------

# 66 code points: a realistic Bangla prescription line (conjuncts are ~3 code points each).
LONG_BN = "রোগীর জন্য প্যারাসিটামল ৫০০ মি.গ্রা. দিনে তিনবার খাবারের পরে সেব্য"


def test_ctc_steps_needed_counts_repeats() -> None:
    assert ctc_steps_needed([1, 2]) == 2
    assert ctc_steps_needed([1, 1, 2]) == 4  # a, blank, a, b
    assert ctc_steps_needed([1, 1, 1]) == 5
    assert ctc_steps_needed([]) == 0


@pytest.mark.parametrize("x_stride", [8, 16])
@pytest.mark.parametrize("width", [32, 33, 100, 517, 800, 2048])
def test_crnn_steps_match_the_network(x_stride: int, width: int) -> None:
    import torch

    model = CRNN(Charset.from_texts(TEXTS), height=32, pretrained=False, x_stride=x_stride)
    with torch.no_grad():
        out = model.net(torch.zeros(1, 3, 32, width))
    assert out.shape[1] == model.steps(width)


def test_stride_8_fits_long_bangla_lines_that_stride_16_cannot() -> None:
    charset = Charset.from_texts([LONG_BN])
    size = (800, 64)  # a line 12.5 times as wide as it is tall
    needed = ctc_steps_needed(charset.encode(LONG_BN))
    assert needed >= 66
    old = CRNN(charset, height=64, pretrained=False, x_stride=16)
    new = CRNN(charset, height=64, pretrained=False)
    assert old.steps(old.width(size)) == 50 and not old.feasible(size, LONG_BN)
    assert new.steps(new.width(size)) == 100 and new.feasible(size, LONG_BN)


def test_infeasible_lines_are_counted_not_silently_zeroed() -> None:
    import torch

    model = CRNN(Charset.from_texts([LONG_BN, "ab"]), height=32, pretrained=False)
    narrow = Image.new("RGB", (120, 32), "white")  # 15 steps: far too few for LONG_BN
    wide = Image.new("RGB", (400, 32), "white")
    loss = model.loss([narrow, wide], [LONG_BN, "ab"])
    assert model.ctc_skipped == 1
    assert torch.isfinite(loss) and loss.item() > 0  # the feasible line still trains
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    model.ctc_skipped = 0
    loss = model.loss([narrow, narrow], [LONG_BN, LONG_BN])
    assert model.ctc_skipped == 2 and loss.item() == 0.0 and loss.requires_grad


def test_crnn_checkpoint_records_stride_and_legacy_loads_at_16(tmp_path: Path) -> None:
    model = CRNN(Charset.from_texts(TEXTS), height=32, pretrained=False)
    model.save(tmp_path / "new")
    meta = json.loads((tmp_path / "new" / "htr.json").read_text(encoding="utf-8"))
    assert meta["x_stride"] == 8
    assert load(tmp_path / "new").x_stride == 8  # type: ignore[attr-defined]

    del meta["x_stride"]  # a checkpoint saved before the stride was recorded
    (tmp_path / "new" / "htr.json").write_text(json.dumps(meta), encoding="utf-8")
    legacy = load(tmp_path / "new")
    assert isinstance(legacy, CRNN) and legacy.x_stride == 16


def test_training_reports_infeasible_lines(tmp_path: Path, dataset: Path) -> None:
    Image.new("RGB", (60, 40), "white").save(dataset / "lines" / "long.png")
    long_row = {"id": "long", "image": "lines/long.png", "text": LONG_BN, "illegible": False,
                "language": "bn", "writer": "w1", "split": "train"}  # fmt: skip
    with (dataset / "lines.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n" + json.dumps(long_row, ensure_ascii=False))
    cfg = _cfg(tmp_path, dataset, arch="crnn", pretrained_backbone=False, augment=False)
    cfg.update(max_steps=None, batch_size=16)  # one batch holding every line
    run_dir = run(cfg)
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    assert env["ctc"]["train_infeasible"] == 1 and env["ctc"]["train_infeasible_ids"] == ["long"]
    metrics = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert metrics["ctc_skipped"] == 1


# --- TrOCR tokenizer coverage ---------------------------------------------------------------


def test_tokenizer_without_bangla_refuses_training(tmp_path: Path, dataset: Path) -> None:
    base = tmp_path / "english-only"
    _tiny_trocr(base, byte_level=False, texts=[t for t in TEXTS if t.isascii()])
    cfg = _cfg(tmp_path, dataset, arch="trocr", pretrained=str(base), max_length=24)
    with pytest.raises(SystemExit, match=r"cannot represent[\s\S]*bn: 3/3 lines"):
        run(cfg)
    assert not (tmp_path / "runs").exists()  # refused before any run directory exists

    run(_cfg(tmp_path, dataset, arch="trocr", pretrained=str(base), max_length=24,
             languages=["en"]))  # fmt: skip  # English alone is fine with it


def test_tokenizer_report_finds_unknowns_and_truncation(tmp_path: Path) -> None:
    from transformers import TrOCRProcessor

    _tiny_trocr(tmp_path / "en", byte_level=False, texts=[t for t in TEXTS if t.isascii()])
    tok = TrOCRProcessor.from_pretrained(str(tmp_path / "en")).tokenizer
    lines = [("Cap Quorbil 20 mg", "en"), ("খাবারের পরে", "bn")]
    report = tokenizer_report(tok, lines, max_length=64)
    assert report["en"]["lines_altered"] == 0 and report["en"]["unk_rate"] == 0
    assert report["bn"]["lines_altered"] == 1 and report["bn"]["unk_rate"] > 0
    assert report["bn"]["altered_examples"][0]["text"] == "খাবারের পরে"
    assert [p.split(":")[0] for p in tokenizer_problems(report)] == ["bn"]

    short = tokenizer_report(tok, [("Cap Quorbil 20 mg", "en")], max_length=3)
    assert short["en"]["lines_truncated"] == 1
    assert "raise max_length" in tokenizer_problems(short)[0]
