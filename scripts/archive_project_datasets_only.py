"""Move the remaining recording datasets to Yandex Disk and make them online-only."""

import argparse
import json
from pathlib import Path

from fetch_h200_preservation import sha256
from make_h200_archive_online_only import wait_online_only
from publish_h200_preservation import CATALOG, LOCAL, PROJECT, files


DESTINATION = CATALOG / "data" / "project-datasets"
REPARSE_POINT = 0x400


def ordered_datasets():
    datasets = PROJECT / "datasets"
    sim = PROJECT / "outputs" / "sim"
    for path in sorted(datasets.glob("flora-rabbit-*")):
        if path.is_dir():
            yield (
                path,
                "real-recordings"
                if path.name.startswith("flora-rabbit-real-")
                else "isaac-exports",
            )
    for path in sorted(sim.glob("leisaac-task-*")):
        if path.is_dir() and next(path.rglob("episode.npz"), None) is not None:
            yield path, "isaac-recordings"


def verify_tree(path: Path) -> list[Path]:
    if path.resolve(strict=True) != path or not path.is_relative_to(PROJECT):
        raise ValueError(f"Unexpected local source path: {path}")
    contents = list(path.rglob("*"))
    for item in [path, *contents]:
        if item.is_symlink() or item.stat().st_file_attributes & REPARSE_POINT:
            raise ValueError(f"Cannot move a dataset with a reparse point: {item}")
    return [item for item in contents if item.is_file()]


def update_catalog_index() -> None:
    description = CATALOG / "data/README.md"
    content = description.read_text(encoding="utf-8")
    title = "## Original recording sessions and Isaac datasets"
    if title not in content:
        description.write_text(
            content.rstrip() + "\n\n" + title + "\n\n"
            "See [the project datasets index](project-datasets/README.md) for the original "
            "real recording sessions, Isaac exports, and raw simulation recordings. "
            "Their original folder names and exact file checksums are preserved.\n",
            encoding="utf-8",
        )
    catalog_checksums = CATALOG / "SHA256SUMS.txt"
    rows = catalog_checksums.read_text(encoding="utf-8").splitlines()
    rows = [
        row
        for row in rows
        if row.split("  ", 1)[1]
        not in {
            "data/README.md",
            "data/project-datasets/README.md",
            "data/project-datasets/SHA256SUMS.txt",
        }
    ]
    for relative in (
        "data/README.md",
        "data/project-datasets/README.md",
        "data/project-datasets/SHA256SUMS.txt",
    ):
        rows.append(f"{sha256(CATALOG / relative)}  {relative}")
    rows.sort(key=lambda row: row.split("  ", 1)[1].casefold())
    catalog_checksums.write_text("\n".join(rows) + "\n", encoding="utf-8")


def publish_datasets() -> None:
    plans = []
    if DESTINATION.exists() or CATALOG.resolve(strict=True) != CATALOG:
        raise ValueError("Expected a new dataset directory inside the verified Yandex catalog")
    for source, category in ordered_datasets():
        selected = verify_tree(source)
        target = DESTINATION / category / source.name
        manifest = [
            {
                "path": entry.relative_to(source).as_posix(),
                "sha256": sha256(entry),
                "size": entry.stat().st_size,
            }
            for entry in selected
        ]
        plans.append((source, target, manifest))
    if not plans:
        raise ValueError("No remaining datasets or raw simulation episodes were found")
    DESTINATION.mkdir()
    moves = [
        {
            "source": source.relative_to(PROJECT).as_posix(),
            "target": target.relative_to(DESTINATION).as_posix(),
            "files": manifest,
        }
        for source, target, manifest in plans
    ]
    (LOCAL / "project-dataset-moves.json").write_text(
        json.dumps(moves, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for source, target, manifest in plans:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.parent.resolve(strict=True) != target.parent:
            raise ValueError(f"Unexpected archive destination: {target}")
        source.rename(target)
        for entry in manifest:
            restored = target / entry["path"]
            if restored.stat().st_size != entry["size"] or sha256(restored) != entry["sha256"]:
                raise ValueError(f"Dataset archive verification failed: {restored}")
            rows.append(f"{entry['sha256']}  {restored.relative_to(DESTINATION).as_posix()}")
        print(f"Moved and verified {source.name} ({len(manifest)} files)", flush=True)
    (DESTINATION / "SHA256SUMS.txt").write_text("\n".join(sorted(rows)) + "\n", encoding="utf-8")
    heading = [
        "# Original SO-101 recording sessions and Isaac datasets",
        "",
        "The original folder names and bytes are preserved. The merged real training dataset is "
        "in the sibling Yandex project datasets folder and is documented in the parent data guide.",
        "",
        "- `real-recordings/` contains the original dated LeRobot sessions.",
        "- `isaac-exports/` contains the LeRobot simulation and camera pilot datasets.",
        "- `isaac-recordings/` contains the raw Isaac rollouts, states, command arrays, and available previews.",
        "",
        "The early Isaac exports and rollouts use different camera and action settings from the "
        "real training dataset. Consult the [synthetic data plan](../../evidence/local-docs/synthetic-data-plan.md) "
        "before mixing them into training.",
        "",
        "| Archived folder | Files | Size (MiB) |",
        "|---|---:|---:|",
    ]
    heading.extend(
        f"| `{move['target']}` | {len(move['files'])} | {sum(f['size'] for f in move['files']) / 2**20:.1f} |"
        for move in moves
    )
    index = "\n".join(heading) + "\n"
    (DESTINATION / "README.md").write_text(index, encoding="utf-8")
    (LOCAL / "project-datasets-index.md").write_text(index, encoding="utf-8")
    update_catalog_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "verify-online-only"))
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.action == "publish":
        publish_datasets()
    else:
        if not (DESTINATION / "SHA256SUMS.txt").is_file():
            raise ValueError("The project datasets archive is incomplete")
        ready = wait_online_only(
            files(DESTINATION), LOCAL / "project-datasets-online-only.json", args.wait_seconds
        )
        raise SystemExit(0 if ready else 2)


if __name__ == "__main__":
    main()
