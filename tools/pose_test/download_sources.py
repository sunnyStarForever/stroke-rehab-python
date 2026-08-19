"""Download and extract the official Halpe validation annotation."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from common import CONFIG, ROOT, find_halpe_annotation, sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cache = ROOT / "cache" / "halpe_val"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "halpe_val_annotations.download"

    if args.force or not archive.is_file():
        command = [
            sys.executable, "-m", "gdown", CONFIG["halpe_val_google_drive_id"],
            "--output", str(archive),
        ]
        subprocess.run(command, check=True)

    magic = archive.read_bytes()[:4]
    if magic[:2] == b"PK":
        extracted = cache / "extracted"
        if args.force and extracted.exists():
            shutil.rmtree(extracted)
        extracted.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            source.extractall(extracted)
    elif archive.suffix.lower() == ".json" or magic[:1] in (b"{", b"["):
        target = cache / "halpe_val.json"
        if archive != target:
            shutil.copy2(archive, target)
    else:
        raise RuntimeError(f"Unsupported Halpe download format, magic={magic!r}")

    annotation = find_halpe_annotation(cache)
    report = {
        "official_page": CONFIG["halpe_official_page"],
        "google_drive_id": CONFIG["halpe_val_google_drive_id"],
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
        "annotation": str(annotation),
        "annotation_bytes": annotation.stat().st_size,
        "annotation_sha256": sha256(annotation),
    }
    write_json(ROOT / "reports" / "source_manifest.json", report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
