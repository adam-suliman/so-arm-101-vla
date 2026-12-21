"""Preserve and inspect the team's Flora Rabbit archive without executing its contents."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "sim" / "vendor" / "flora_rabbit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    source = ASSET / "source"
    source.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            if item.is_dir():
                continue
            destination = (source / item.filename).resolve()
            if not destination.is_relative_to(source.resolve()):
                raise ValueError(f"Archive member escapes the asset directory: {item.filename}")
            data = zipped.read(item)  # zipfile also verifies each member's CRC.
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            files.append(
                {
                    "path": item.filename,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    manifest = {
        "schema_version": 1,
        "origin": "team-provided flora-rabbit.zip",
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source_files": files,
        "source_preserved": True,
        "physical_scale_measured": False,
    }
    (ASSET / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (ROOT / "configs/flora_rabbit_asset.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
