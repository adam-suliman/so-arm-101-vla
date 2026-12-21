"""Скачать фиксированную ревизию π0.5 или π0 и штатный токенизатор OpenPI."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "simv4-pi"
REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
BASE = f"https://huggingface.co/lerobot/pi05_base/resolve/{REVISION}/"
MODEL = "model.safetensors"
SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
SIZE = 14_467_165_872
PI0_REVISION = "6e245399ad403ccf02b8112b73cfdc2633068f38"
PI0_SHA = "8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303"
PI0_SIZE = 14_005_618_584
SO_REVISION = "56325bafcca9ec3155b8bfdf655be7df17e7f09f"
SO_SHA = "16c1bbbb9ea55315dafb5d793e08818844bd9ebb8b14bd05bb6eb693da6439e5"
SO_SIZE = 7_481_485_688
TOKENIZER = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKEN_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(session, url, path, size, sha, chunk):
    if path.exists():
        if path.stat().st_size != size or (sha and digest(path) != sha):
            raise ValueError(f"Проверьте существующий файл {path.name}")
        return
    partial = path.with_suffix(path.suffix + ".part")
    n = partial.stat().st_size if partial.exists() else 0
    if shutil.disk_usage(path.parent).free < size - n + 20 * 2**30:
        raise RuntimeError("Мало места на диске")
    start = time.monotonic()
    first = n
    failures = 0
    while n < size:
        end = min(n + chunk, size) - 1
        ranged = bool(n or end < size - 1)
        headers = {"Range": f"bytes={n}-{end}"} if ranged else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(10, 55)) as r:
                if r.status_code not in (200, 206):
                    raise ValueError(f"HTTP {r.status_code}")
                if ranged and r.headers.get("Content-Range") != f"bytes {n}-{end}/{size}":
                    raise ValueError("Некорректный Content-Range")
                with partial.open("ab") as stream:
                    for data in r.iter_content(2**20):
                        if n + len(data) > end + 1:
                            raise ValueError("Ответ длиннее заявленного")
                        stream.write(data)
                        n += len(data)
                if n != end + 1:
                    raise ValueError("Неполный блок")
        except (requests.RequestException, ValueError) as exc:
            failures += 1
            print("RETRY", partial.name, n, type(exc).__name__, flush=True)
            if failures >= 10:
                raise RuntimeError(f"Не удалось загрузить {path.name} на байте {n}") from None
            time.sleep(min(30, 2**failures))
            continue
        failures = 0
        print(
            path.name,
            n,
            size,
            round((n - first) / max(0.001, time.monotonic() - start) / 2**20, 2),
            "MiB/s",
            flush=True,
        )
    if n != size or (sha and digest(partial) != sha):
        raise ValueError(f"Размер или SHA-256 не совпали у {path.name}")
    partial.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-mib", type=int, default=128)
    parser.add_argument("--metadata-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pi0", action="store_true", help="π0 вместо π0.5")
    group.add_argument(
        "--so101", action="store_true", help="Вариант π0.5 со специальной ветвью состояния"
    )
    args = parser.parse_args()
    if not 1 <= args.chunk_mib <= 1024:
        parser.error("--chunk-mib must be 1..1024")
    folder = CACHE / "pi0" if args.pi0 else CACHE
    revision = PI0_REVISION if args.pi0 else REVISION
    base = f"https://huggingface.co/lerobot/pi0_base/resolve/{revision}/" if args.pi0 else BASE
    if args.so101:
        folder = CACHE / "so101"
        revision = SO_REVISION
        base = f"https://huggingface.co/dongyoonkim/so101-pi05-base/resolve/{revision}/"
    folder.mkdir(exist_ok=True, parents=True)
    session = requests.Session()
    sizes = [1895, 1218, 565] if args.pi0 else [1896, 1241, 567]
    names = ["config.json", "policy_preprocessor.json", "policy_postprocessor.json"]
    if args.so101:
        names, sizes = ["config.json", "LICENSE", "NOTICE"], [2288, 9220, 6504]
    for name, size in zip(names, sizes, strict=True):
        fetch(session, base + name, folder / name, size, None, 2**20)
        if name.endswith(".json"):
            json.loads((folder / name).read_bytes())
    fetch(session, TOKENIZER, CACHE / "tokenizer.model", 4_264_023, TOKEN_SHA, 2**24)
    if not args.metadata_only:
        size, sha = (PI0_SIZE, PI0_SHA) if args.pi0 else (SIZE, SHA)
        if args.so101:
            size, sha = SO_SIZE, SO_SHA
        fetch(session, base + MODEL, folder / MODEL, size, sha, args.chunk_mib * 2**20)
    print("OK", revision, flush=True)


if __name__ == "__main__":
    main()
