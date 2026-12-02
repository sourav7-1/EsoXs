"""Model versions, their status and named aliases, kept in MODELS_DIR/registry.json.

MODELS_DIR is a training `runs_dir`: one directory per version with model_card.json and
best/ (the checkpoint). Weights never live in the source tree.

Statuses: experimental (every new run) -> candidate (beat the current model on an
independent evaluation; needs evidence) -> rejected / retired. An alias ("general",
"healthio-rx") names the version an application should load. Nothing here certifies a
model for any use: that judgement belongs to the application owner.

registry.json is the source of truth for status; a model_card.json only seeds a version
the registry has not seen yet. Rejected and retired versions never load, whether named by
alias, version id or checkpoint path.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATUSES = ("experimental", "candidate", "rejected", "retired")
UNUSABLE = ("rejected", "retired")
UNTRACKED = "untracked"  # a checkpoint directory outside any registry
DEFAULT_DIR = Path("checkpoints")


class ModelNotFoundError(LookupError):
    pass


def models_dir(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("ESOXS_MODELS_DIR") or DEFAULT_DIR)


def read(root: Path) -> dict[str, Any]:
    path = root / "registry.json"
    reg: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    reg.setdefault("versions", {})
    reg.setdefault("aliases", {})
    for card_path in sorted(root.glob("*/model_card.json")):
        card = json.loads(card_path.read_text(encoding="utf-8"))
        reg["versions"].setdefault(
            card["version"],
            {"status": card["status"], "best_val_cer": card.get("best_val_cer"), "history": []},
        )
    return reg


def _write(root: Path, reg: dict[str, Any]) -> None:
    (root / "registry.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")


def set_status(root: Path, version: str, status: str, evidence: Path | None, note: str) -> None:
    reg = read(root)
    if version not in reg["versions"]:
        raise SystemExit(f"unknown version {version}")
    if status not in STATUSES:
        raise SystemExit(f"status must be one of {STATUSES}")
    if status == "candidate" and (evidence is None or not evidence.is_file()):
        raise SystemExit("a candidate needs --evidence: the evaluation report it is based on")
    entry = reg["versions"][version]
    entry["history"].append(
        {
            "from": entry["status"],
            "to": status,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "evidence": str(evidence) if evidence else None,
            "note": note,
        }
    )
    entry["status"] = status
    _write(root, reg)


def set_alias(root: Path, name: str, version: str) -> None:
    reg = read(root)
    entry = reg["versions"].get(version)
    if entry is None:
        raise SystemExit(f"unknown version {version}")
    if entry["status"] in UNUSABLE:
        raise SystemExit(f"{version} is {entry['status']}; it cannot be given an alias")
    reg["aliases"][name] = version
    _write(root, reg)


def status_of(checkpoint: Path) -> str:
    """Live registry status of a checkpoint directory (<root>/<version>/best), or
    'untracked' when the directory is not part of a registry."""
    version_dir = checkpoint.resolve().parent
    if checkpoint.resolve().name != "best" or not (version_dir / "model_card.json").is_file():
        return UNTRACKED
    entry = read(version_dir.parent)["versions"].get(version_dir.name)
    return str(entry["status"]) if entry else UNTRACKED


def check_usable(checkpoint: Path, name: str | Path) -> str:
    """The checkpoint's status; ModelNotFoundError if it is rejected or retired."""
    status = status_of(checkpoint)
    if status in UNUSABLE:
        raise ModelNotFoundError(
            f"model {str(name)!r} ({checkpoint.parent.name}) is {status} in the registry and "
            "cannot be loaded. Point the alias at a usable version."
        )
    return status


def resolve(model: str | Path, root: str | Path | None = None) -> Path:
    """A usable checkpoint directory from a path, an alias or a version id."""
    path = Path(model)
    if (path / "htr.json").is_file():
        check_usable(path, model)
        return path
    base = models_dir(root)
    reg = read(base) if base.is_dir() else {"versions": {}, "aliases": {}}
    version = reg["aliases"].get(str(model), str(model))
    if version in reg["versions"] and (base / version / "best" / "htr.json").is_file():
        check_usable(base / version / "best", model)
        return base / version / "best"
    raise ModelNotFoundError(
        f"no model named {str(model)!r} in {base.resolve()}. Esoxs ships without trained "
        "weights: train one (docs/training.md) and register an alias, or pass a checkpoint path."
    )
