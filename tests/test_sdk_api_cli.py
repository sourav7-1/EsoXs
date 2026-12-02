"""SDK, registry lookup, REST API and CLI with an untrained tiny model. These check
contracts and wiring; the texts the model produces are meaningless."""
# ruff: noqa: RUF001  (Bangla text is part of these tests)

import base64
import io
import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import line_image, page
from fastapi.testclient import TestClient

from esoxs import Box, HandwritingRecognizer, Line, ModelNotFoundError, Result
from esoxs.api import main as api
from esoxs.cli.main import main as cli
from esoxs.models import registry


def _png(img: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # type: ignore[attr-defined]
    return buf.getvalue()


def test_no_model_ships(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ModelNotFoundError, match="ships without trained weights"):
        HandwritingRecognizer("general", models_dir=tmp_path)
    assert cli(["predict", "x.png", "--models-dir", str(tmp_path)]) == 2
    assert "no model named 'general'" in capsys.readouterr().err


def test_sdk_reads_given_regions_and_detected_lines(tiny_crnn: Path) -> None:
    rec = HandwritingRecognizer(tiny_crnn)
    assert (rec.version, rec.status) == ("crnn-test", "experimental")

    given = rec.predict(
        _png(line_image("Zentavo")), [Box(0, 0, 1, 1), Box(0.5, 0, 0.5, 1)], nbest=2
    )
    assert len(given.lines) == 2 and given.deskew_degrees == 0.0
    assert given.lines[1].box == Box(0.5, 0, 0.5, 1)
    assert 0.0 <= given.confidence <= 1.0
    assert given.confidence == min(x.confidence for x in given.lines)

    detected = rec.predict(page(n_lines=3, angle=3.0))
    assert len(detected.lines) == 3
    assert detected.deskew_degrees == pytest.approx(-3.0, abs=1.0)
    assert detected.text == "\n".join(x.text for x in detected.lines)
    assert set(detected.as_dict()) == {
        "model", "status", "text", "confidence", "deskew_degrees", "lines"
    }  # fmt: skip

    empty = rec.predict(line_image("x"), regions=[])
    assert empty.lines == [] and empty.confidence == 0.0
    assert len(rec.predict_batch([page(1), page(2)])) == 2


def test_registry_alias_and_status(tiny_crnn: Path) -> None:
    models = tiny_crnn.parent.parent
    registry.set_alias(models, "general", "crnn-test")
    assert registry.resolve("general", models) == tiny_crnn
    assert registry.resolve("crnn-test", models) == tiny_crnn
    assert HandwritingRecognizer("general", models_dir=models).version == "crnn-test"

    with pytest.raises(SystemExit, match="needs --evidence"):
        registry.set_status(models, "crnn-test", "candidate", None, "")
    registry.set_status(models, "crnn-test", "rejected", None, "worse than baseline")
    with pytest.raises(SystemExit, match="cannot be given an alias"):
        registry.set_alias(models, "other", "crnn-test")


def test_rest_api(tiny_crnn: Path) -> None:
    api.STATE.clear()
    api.start(str(tiny_crnn))
    image = base64.b64encode(_png(line_image("Tab. Zentavo"))).decode()
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "experimental"

        # The contract HealthIO depends on: one line per region, in order, these keys.
        regions = [{"x": 0, "y": 0, "w": 1, "h": 1}, {"x": 0.5, "y": 0, "w": 0.5, "h": 1}]
        out = client.post("/v1/recognize", json={"image": image, "regions": regions, "nbest": 3})
        assert out.status_code == 200
        body = out.json()
        assert body["model"] == "crnn-test" and len(body["lines"]) == 2
        assert {"text", "confidence", "nbest"} <= set(body["lines"][0])
        assert (
            client.post("/v1/recognize", json={"image": image, "regions": []}).json()["lines"] == []
        )

        page_b64 = base64.b64encode(_png(page(n_lines=2))).decode()
        assert len(client.post("/v1/recognize", json={"image": page_b64}).json()["lines"]) == 2

        raw = client.post(
            "/v1/recognize/file",
            content=_png(page(n_lines=2)),
            headers={"Content-Type": "image/png"},
        )
        assert raw.status_code == 200 and len(raw.json()["lines"]) == 2

        assert client.post("/v1/recognize", json={"image": "not base64!"}).status_code == 422
        assert client.post("/v1/recognize/file", content=b"not an image").status_code == 422
        too_many = {"image": image, "regions": regions * 21}
        assert client.post("/v1/recognize", json=too_many).status_code == 422
    api.STATE.clear()


def test_cli_predict_json_text_and_errors(
    tiny_crnn: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, bad = tmp_path / "a.png", tmp_path / "bad.png"
    page(n_lines=2).save(a)
    bad.write_bytes(b"not an image")

    assert cli(["predict", str(a), "--model", str(tiny_crnn)]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["image"] == str(a) and len(row["lines"]) == 2

    assert cli(["predict", str(a), "--model", str(tiny_crnn), "--text"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2

    assert cli(["predict", str(bad), str(a), "--model", str(tiny_crnn)]) == 1  # batch goes on
    captured = capsys.readouterr()
    assert "error" in captured.err and len(captured.out.splitlines()) == 1

    models = tiny_crnn.parent.parent
    assert cli(["registry", "--models-dir", str(models), "alias", "general", "crnn-test"]) == 0
    assert cli(["registry", "--models-dir", str(models), "list"]) == 0
    assert "alias general -> crnn-test" in capsys.readouterr().out


# --- Registry is the source of truth for status ---------------------------------------------


@pytest.mark.parametrize("status", ["rejected", "retired"])
def test_alias_then_reject_then_load_is_refused(tiny_crnn: Path, status: str) -> None:
    models = tiny_crnn.parent.parent
    registry.set_alias(models, "general", "crnn-test")
    registry.set_status(models, "crnn-test", status, None, "regression: alias must not bypass")
    for name in ("general", "crnn-test"):  # by alias and by version id
        with pytest.raises(ModelNotFoundError, match=f"is {status} in the registry"):
            HandwritingRecognizer(name, models_dir=models)
    with pytest.raises(ModelNotFoundError, match=status):  # by checkpoint path
        HandwritingRecognizer(tiny_crnn)
    with pytest.raises(ModelNotFoundError):
        registry.resolve("general", models)
    assert cli(["predict", "x.png", "--model", "general", "--models-dir", str(models)]) == 2


def test_sdk_and_api_report_live_registry_status(tiny_crnn: Path, tmp_path: Path) -> None:
    models = tiny_crnn.parent.parent
    evidence = tmp_path / "evidence.md"
    evidence.write_text("synthetic")
    rec = HandwritingRecognizer("crnn-test", models_dir=models)
    assert rec.status == "experimental"
    registry.set_status(models, "crnn-test", "candidate", evidence, "")
    assert rec.status == "candidate"  # not the model card's "experimental"
    assert rec.predict(line_image("x"), [Box(0, 0, 1, 1)]).status == "candidate"

    api.STATE.clear()
    api.start(str(tiny_crnn))
    image = base64.b64encode(_png(line_image("x"))).decode()
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "candidate"
        registry.set_status(models, "crnn-test", "rejected", None, "rejected while serving")
        assert client.get("/health").status_code == 503
        out = client.post("/v1/recognize", json={"image": image, "regions": None})
        assert out.status_code == 503 and "rejected" in out.json()["detail"]
    api.STATE.clear()
    with pytest.raises(ModelNotFoundError):
        rec.predict(line_image("x"))


def test_checkpoint_outside_a_registry_is_untracked(tiny_crnn: Path, tmp_path: Path) -> None:
    loose = tmp_path / "loose"
    shutil.copytree(tiny_crnn, loose)
    assert HandwritingRecognizer(loose).status == "untracked"


# --- CLI output encoding and per-image errors ------------------------------------------------


class _BanglaReader:
    """Stands in for a model: returns Bangla for every image, fails on chosen ones."""

    def __init__(self, *_: object, **__: object) -> None: ...

    def predict(self, image: Path, **_: object) -> Result:
        if image.name == "huge.png":
            raise ValueError("decompression bomb")  # not an OSError
        return Result("fake", "experimental", [Line("খাবারের পরে ১+০+১", 0.5, Box(0, 0, 1, 1))])


def test_cli_writes_bangla_to_a_cp1252_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Windows gives a redirected stdout the ANSI code page; Bangla must survive it."""
    from esoxs.core import pipeline

    monkeypatch.setattr(pipeline, "HandwritingRecognizer", _BanglaReader)
    out, err = io.BytesIO(), io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out, encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(err, encoding="cp1252"))
    images = [str(tmp_path / n) for n in ("a.png", "huge.png", "b.png")]
    code = cli(["predict", *images])
    sys.stdout.flush()
    sys.stderr.flush()

    assert code == 1  # one image failed, the batch went on
    rows = [json.loads(x) for x in out.getvalue().decode("utf-8").splitlines()]
    assert [r["image"] for r in rows] == [images[0], images[2]]
    assert rows[0]["text"] == "খাবারের পরে ১+০+১"
    assert "ValueError: decompression bomb" in err.getvalue().decode("utf-8")
