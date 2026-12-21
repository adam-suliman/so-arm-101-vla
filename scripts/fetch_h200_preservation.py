"""Receive and verify the selected H200 checkpoint archive in bounded chunks."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


SCP = [
    "scp.exe",
    "-q",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=25",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=4",
    "-o",
    "StrictHostKeyChecking=yes",
    "-X",
    "nrequests=128",
    "-X",
    "buffer=131072",
]
ORIGIN = os.getenv("SO101_ARCHIVE_SCP", "")


def sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def download(name: str, expected: str, chunks: Path) -> Path:
    target = chunks / name
    if target.is_file() and sha256(target) == expected:
        return target
    partial = chunks / (name + ".incoming")
    for attempt in range(1, 5):
        result = subprocess.run([*SCP, ORIGIN + name, str(partial)], capture_output=True, text=True)
        if result.returncode == 0 and sha256(partial) == expected:
            partial.replace(target)
            return target
        print(
            f"{name}: retry {attempt}/4, {result.stderr.strip() or 'checksum mismatch'}", flush=True
        )
        time.sleep(attempt * 2)
    raise RuntimeError(f"Unable to receive a verified copy of {name}")


def extract(parts: list[Path], destination: Path, decoder: Path | None) -> None:
    destination.mkdir(exist_ok=False)
    command = ["tar.exe", "-xf", "-", "-C", str(destination)]

    def send(stream):
        try:
            for path in parts:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, stream, 1024 * 1024)
        finally:
            stream.close()

    if decoder is None:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as archive:
            send(archive.stdin)
            if archive.wait() != 0:
                raise RuntimeError("tar could not extract the verified archive")
        return

    decode_command = [str(decoder), "-d", "-c", "-q", "--long=30", "-"]
    with subprocess.Popen(decode_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as decoded:
        with subprocess.Popen(command, stdin=decoded.stdout) as archive:
            decoded.stdout.close()
            send(decoded.stdin)
        if decoded.wait() != 0:
            raise RuntimeError("Zstandard could not decode the verified archive")
        if archive.wait() != 0:
            raise RuntimeError("tar could not extract the verified archive")


def verify_artifacts(directory: Path) -> None:
    manifest = directory / "evidence" / "server-artifact-manifest.json"
    artifacts = json.loads(manifest.read_text(encoding="utf-8"))
    expected_paths = {row["path"] for row in artifacts}
    actual_paths = {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }
    if actual_paths != expected_paths | {"evidence/server-artifact-manifest.json"}:
        raise ValueError("The preserved artifact list does not match its manifest")
    for row in artifacts:
        path = directory / row["path"]
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(f"Artifact verification failed: {row['path']}")
    print(
        f"Verified {len(artifacts)} preserved files against the server SHA-256 manifest", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--prefetch-from", type=int)
    args = parser.parse_args()
    if not (args.verify_only or args.extract_only) and (not ORIGIN or not ORIGIN.endswith("/")):
        parser.error("Set SO101_ARCHIVE_SCP to host:path/to/chunks/")
    staging = args.staging.resolve()
    if args.verify_only:
        verify_artifacts(staging / "artifacts")
        return
    chunks = staging / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    manifest = chunks / "TRANSFER-SHA256SUMS.txt"
    if not args.extract_only and args.prefetch_from is None:
        subprocess.run([*SCP, ORIGIN + manifest.name, str(manifest)], check=True)
    rows = [line.split() for line in manifest.read_text(encoding="ascii").splitlines()]
    names = [name for _, name in rows]
    if not rows or names != [f"archive.part-{index:03d}" for index in range(len(rows))]:
        raise ValueError("Unexpected archive chunk names or order")
    if any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest, _ in rows):
        raise ValueError("Invalid checksum in transport manifest")
    if args.prefetch_from is not None:
        if not 0 <= args.prefetch_from < len(rows):
            parser.error("--prefetch-from must index an archive chunk")
        auxiliary = chunks / "prefetch"
        auxiliary.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [
                pool.submit(download, name, digest, auxiliary)
                for digest, name in rows[args.prefetch_from :]
                if not (chunks / name).exists()
            ]
            for received in as_completed(pending):
                path = received.result()
                target = chunks / path.name
                if not target.exists():
                    path.rename(target)
                print(f"Prefetched {path.name}", flush=True)
        return
    if args.extract_only:
        for digest, name in rows:
            if sha256(chunks / name) != digest:
                raise ValueError(f"Invalid local archive chunk: {name}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(download, name, digest, chunks): name for digest, name in rows}
            for index, received in enumerate(as_completed(pending), start=1):
                file = received.result()
                print(
                    f"{index}/{len(rows)} verified {file.name} ({file.stat().st_size:,} bytes)",
                    flush=True,
                )
    destination = staging / "artifacts"
    extract([chunks / name for name in names], destination, args.decoder)
    verify_artifacts(destination)


if __name__ == "__main__":
    main()
