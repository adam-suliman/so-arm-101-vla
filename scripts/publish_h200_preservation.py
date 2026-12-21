"""Publish a verified H200 archive and check Windows cloud-sync receipts."""

import argparse
import os
from datetime import datetime, timezone
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import shutil
import time

from fetch_h200_preservation import sha256, verify_artifacts


PROJECT = Path(__file__).resolve().parent.parent
CATALOG = Path(os.getenv("SO101_ARCHIVE", str(PROJECT / "outputs" / "archive" / "h200")))
SOURCE_DATASET = CATALOG.parent / "datasets" / "flora-rabbit-real-v2"
STAGING = PROJECT / "outputs" / "h200-preservation-staging"
NOTES = PROJECT / "outputs" / "h200-preservation-notes"
LOCAL = PROJECT / "outputs" / "h200-preserved-outputs"
CHECKSUMS = "SHA256SUMS.txt"
DEPLOYMENT_MODEL = "real-baseline-step-007500"


def files(directory: Path):
    return sorted(path for path in directory.rglob("*") if path.is_file())


def shared_files(catalog: Path) -> list[dict]:
    return json.loads(
        (catalog / "data" / "shared-dataset-manifest.json").read_text(encoding="utf-8")
    )


def verify_dataset(catalog: Path) -> None:
    for row in shared_files(catalog):
        path = SOURCE_DATASET / row["path"]
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(
                f"The existing Yandex dataset differs from the H200 data: {row['path']}"
            )
    print("The existing Yandex dataset matches the shared H200 files byte for byte", flush=True)


def verify_catalog(catalog: Path) -> None:
    rows = (catalog / CHECKSUMS).read_text(encoding="utf-8").splitlines()
    for line in rows:
        digest, relative = line.split("  ", 1)
        if sha256(catalog / relative) != digest:
            raise ValueError(f"Yandex folder copy failed verification: {relative}")
    print(f"Verified {len(rows)} catalog files by SHA-256", flush=True)


def publish() -> None:
    source = STAGING / "artifacts"
    verify_artifacts(source)
    verify_dataset(source)
    if CATALOG.exists() or LOCAL.exists():
        raise FileExistsError("Expected a new Yandex catalog and a new local evidence folder")
    for path in files(NOTES):
        destination = source / path.relative_to(NOTES)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    local_docs = source / "evidence" / "local-docs"
    local_docs.mkdir()
    for name in ("smolvla-validation-audit.md", "resource-pilot.md", "synthetic-data-plan.md"):
        shutil.copy2(PROJECT / "docs" / name, local_docs / name)

    checksums = [f"{sha256(path)}  {path.relative_to(source).as_posix()}" for path in files(source)]
    (source / CHECKSUMS).write_text("\n".join(checksums) + "\n", encoding="utf-8")

    LOCAL.mkdir()
    shutil.copytree(source / "models" / DEPLOYMENT_MODEL, LOCAL / "models" / DEPLOYMENT_MODEL)
    for directory in ("data", "evidence"):
        shutil.copytree(source / directory, LOCAL / directory)
    for path in files(LOCAL):
        if sha256(path) != sha256(source / path.relative_to(LOCAL)):
            raise ValueError(f"Local backup failed verification: {path}")
    (LOCAL / "README.md").write_text(
        "# SO-101 Flora Rabbit local preservation copy\n\n"
        "This folder preserves the recommended step-7,500 checkpoint for first physical trials, "
        "the original evaluation scores, and the training records and data split metadata.\n\n"
        f"The complete four-model catalog is at `{CATALOG}`.\n\n"
        f"[Recommended model](models/{DEPLOYMENT_MODEL}/README.md) · [Scores](evidence/metrics/) · "
        "[Training environment](evidence/training-environment.txt)\n",
        encoding="utf-8",
    )
    checksums = [f"{sha256(path)}  {path.relative_to(LOCAL).as_posix()}" for path in files(LOCAL)]
    (LOCAL / CHECKSUMS).write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"Verified the local trial checkpoint and evidence in {LOCAL}", flush=True)

    if (
        source.resolve(strict=True) != source
        or CATALOG.parent.resolve(strict=True) != CATALOG.parent
    ):
        raise ValueError("Archive source or Yandex parent resolved to an unexpected path")
    try:
        source.rename(CATALOG)
    except OSError as error:
        if getattr(error, "winerror", None) != 17:  # Different filesystem.
            raise
        shutil.copytree(source, CATALOG)
    verify_catalog(CATALOG)
    print(f"Published the full catalog to {CATALOG}", flush=True)


def cloud_status(files_to_check: list[Path]) -> list[dict]:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    cloud = ctypes.WinDLL("CldApi")
    create_file = kernel.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    info = cloud.CfGetPlaceholderInfo
    info.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    info.restype = ctypes.c_long
    invalid = ctypes.c_void_p(-1).value

    results = []
    for path in files_to_check:
        # Read attributes on the placeholder instead of opening its content.
        handle = create_file(str(path), 0x80, 7, None, 3, 0x02200000, None)
        if handle == invalid or not handle:
            results.append(
                {"path": str(path), "in_sync": False, "winerror": ctypes.get_last_error()}
            )
            continue
        buffer = ctypes.create_string_buffer(4096)
        count = wintypes.DWORD()
        try:
            result = info(handle, 0, buffer, len(buffer), ctypes.byref(count))
            synced = (
                result == 0 and count.value >= 8 and int.from_bytes(buffer.raw[4:8], "little") == 1
            )
        finally:
            kernel.CloseHandle(handle)
        results.append(
            {"path": str(path), "in_sync": synced, "hresult": f"0x{result & 0xFFFFFFFF:08x}"}
        )
    return results


def wait_for_sync(max_elapsed: int) -> int:
    paths = [CATALOG, *files(CATALOG), SOURCE_DATASET]
    paths.extend(SOURCE_DATASET / row["path"] for row in shared_files(CATALOG))
    deadline = time.monotonic() + max_elapsed
    previous_pending = None
    while True:
        status = cloud_status(paths)
        pending = [row for row in status if not row["in_sync"]]
        if len(pending) != previous_pending or time.monotonic() >= deadline:
            missing = ", ".join(Path(row["path"]).name for row in pending[:8])
            print(f"Yandex in sync: {len(paths) - len(pending)}/{len(paths)} {missing}", flush=True)
            previous_pending = len(pending)
        if not pending or time.monotonic() >= deadline:
            receipt = {
                "checked_utc": datetime.now(timezone.utc).isoformat(),
                "catalog": str(CATALOG),
                "all_in_sync": not pending,
                "files": status,
            }
            (LOCAL / "yandex-sync-report.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
            return 0 if not pending else 2
        time.sleep(min(20, max(1, deadline - time.monotonic())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "verify-sync"])
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.action == "publish":
        publish()
    else:
        raise SystemExit(wait_for_sync(args.wait_seconds))


if __name__ == "__main__":
    main()
