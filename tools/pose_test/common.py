from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def find_halpe_annotation(cache: Path) -> Path:
    candidates = []
    for path in cache.rglob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as stream:
                head = stream.read(4096)
            if '"annotations"' in head or path.stat().st_size > 1024 * 1024:
                candidates.append(path)
        except (OSError, UnicodeDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError(f"Halpe Val annotation JSON not found under {cache}")
    return max(candidates, key=lambda item: item.stat().st_size)
