"""SDK, registry lookup, REST API and CLI with an untrained tiny model. These check
contracts and wiring; the texts the model produces are meaningless."""

import base64
import io
import json
from pathlib import Path

import pytest
from conftest import line_image, page
from fastapi.testclient import TestClient

from esoxs import Box, HandwritingRecognizer, ModelNotFoundError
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
