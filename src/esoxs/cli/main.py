"""esoxs: command line.

    esoxs predict IMAGE [IMAGE ...] [--model general] [--models-dir DIR] [--nbest N] [--text]
    esoxs dataset build SOURCE OUT --terms "licence/consent" [--salt S]
    esoxs train CONFIG
    esoxs evaluate MODEL DATASET [--split test] [--out DIR]
    esoxs registry list|status|alias ...
    esoxs serve [--model general] [--port 8090]

`predict` prints one JSON object per image (JSON Lines, UTF-8, Bangla kept as is);
--text prints the text only. An image that fails is reported on stderr and the batch goes
on (exit code 1); a model that is missing or rejected stops it (exit code 2).
"""

import argparse
import json
import sys
from pathlib import Path

from esoxs.models import registry


def _predict(args: argparse.Namespace) -> int:
    from esoxs.core.pipeline import HandwritingRecognizer

    try:
        rec = HandwritingRecognizer(args.model, models_dir=args.models_dir)
    except registry.ModelNotFoundError as exc:
        print(f"esoxs: {exc}", file=sys.stderr)
        return 2
    failed = 0
    for image in args.images:
        try:
            result = rec.predict(image, nbest=args.nbest, deskew=not args.no_deskew)
        except registry.ModelNotFoundError as exc:  # rejected mid-batch: stop, do not go on
            print(f"esoxs: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # one bad image (unreadable, too large...) never ends the batch
            error = {"image": str(image), "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
            failed += 1
            continue
        if args.text:
            print(result.text)
        else:
            print(json.dumps({"image": str(image), **result.as_dict()}, ensure_ascii=False))
    return 1 if failed else 0


def _registry(args: argparse.Namespace) -> int:
    root = registry.models_dir(args.models_dir)
    if args.action == "list":
        reg = registry.read(root)
        for version, e in sorted(reg["versions"].items()):
            cer = e.get("best_val_cer")
            print(f"{version}  {e['status']:12}  val CER {cer if cer is None else f'{cer:.2%}'}")
        for name, version in sorted(reg["aliases"].items()):
            print(f"alias {name} -> {version}")
    elif args.action == "status":
        registry.set_status(root, args.version, args.status, args.evidence, args.note)
    else:
        registry.set_alias(root, args.name, args.version)
    return 0


def _utf8_streams() -> None:
    """Output is UTF-8 whatever the console or pipe: on Windows a redirected stdout
    defaults to the ANSI code page (cp1252), which cannot encode Bangla."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _utf8_streams()
    p = argparse.ArgumentParser(prog="esoxs", description="Handwritten text recognition")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("predict", help="recognise images, JSON Lines output")
    pr.add_argument("images", nargs="+", type=Path)
    pr.add_argument("--model", default="general")
    pr.add_argument("--models-dir")
    pr.add_argument("--nbest", type=int, default=1, choices=range(1, 6))
    pr.add_argument("--no-deskew", action="store_true")
    pr.add_argument("--text", action="store_true", help="plain text instead of JSON")

    ds = sub.add_parser("dataset", help="build a line dataset from folders")
    ds.add_argument("action", choices=["build"])
    ds.add_argument("source", type=Path)
    ds.add_argument("out", type=Path)
    ds.add_argument("--terms", required=True, help="licence or consent that allows training")
    ds.add_argument("--salt", default="esoxs")

    tr = sub.add_parser("train", help="fine-tune from a JSON config")
    tr.add_argument("config", type=Path)

    ev = sub.add_parser("evaluate", help="CER report on a dataset split")
    ev.add_argument("model")
    ev.add_argument("dataset", type=Path)
    ev.add_argument("--split", default="test", choices=["val", "test"])
    ev.add_argument("--out", type=Path)

    rg = sub.add_parser("registry", help="model versions, status and aliases")
    rg.add_argument("--models-dir")
    rsub = rg.add_subparsers(dest="action", required=True)
    rsub.add_parser("list")
    st = rsub.add_parser("status")
    st.add_argument("version")
    st.add_argument("status", choices=registry.STATUSES)
    st.add_argument("--evidence", type=Path)
    st.add_argument("--note", default="")
    al = rsub.add_parser("alias")
    al.add_argument("name")
    al.add_argument("version")

    sv = sub.add_parser("serve", help="run the REST API")
    sv.add_argument("--model", default="general")
    sv.add_argument("--models-dir")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8090)

    args = p.parse_args(argv)
    if args.cmd == "predict":
        return _predict(args)
    if args.cmd == "dataset":
        from esoxs.training.dataset import build

        info = build(args.source, args.out, args.terms, args.salt)
        print(json.dumps({k: info[k] for k in ("lines", "writers_by_split", "warnings")}))
        return 0
    if args.cmd == "train":
        from esoxs.training.train import run

        print(run(args.config))
        return 0
    if args.cmd == "evaluate":
        from esoxs.training.evaluate import evaluate, write

        report = evaluate(args.model, args.dataset, args.split)
        if args.out:
            write(report, args.out)
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "registry":
        return _registry(args)
    import uvicorn

    from esoxs.api import main as api

    api.start(args.model, args.models_dir)
    uvicorn.run(api.app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
