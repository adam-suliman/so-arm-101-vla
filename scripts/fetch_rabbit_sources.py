"""Скачать исходные записи на локальный диск, сверяя размеры и SHA-256."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

API = "https://cloud-api.yandex.net/v1/disk/public/resources"
ARCHIVE = Path("outputs/h200-preserved-outputs")
MODEL = "models/real-baseline-step-007500/pretrained_model/"
DATA = Path("datasets/flora-rabbit-real-v2")
EXP = Path("experiments/rabbit-search-v1")


def public(link, path, suffix=""):
    url = API + suffix + "?" + urlencode({"public_key": link, "path": path, "limit": 100})
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def verify(path, row):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != row["size"] or sha != row["sha256"]:
        raise ValueError(f"Размер или SHA-256 не совпадает у {path}")


def download(job):
    link, remote, dst, row = job
    if dst.exists():
        verify(dst, row)
        print("OK", dst, flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        try:
            href = public(link, remote, "/download")["href"] if link else remote
            if urlsplit(href).scheme != "https":
                raise ValueError("Ожидается HTTPS")
            offset = part.stat().st_size if part.exists() else 0
            if offset < row["size"]:
                request = Request(href, headers={"Range": f"bytes={offset}-"})
                with urlopen(request, timeout=35) as response:
                    if response.status == 206:
                        if not response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("Смещение HTTP не совпадает")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise ValueError("Неожиданный ответ")
                    with part.open("ab" if offset else "wb") as stream:
                        shutil.copyfileobj(response, stream, length=65536)
            if part.stat().st_size < row["size"]:
                raise ValueError("Неполный файл")
            try:
                verify(part, row)
            except ValueError:
                part.rename(part.with_name(part.name + f".bad-{time.time_ns()}"))
                raise
            part.rename(dst)
            print("OK", dst, flush=True)
            return
        except (OSError, HTTPException, ValueError) as exc:
            print(f"Попытка {attempt + 1}, {dst}, {type(exc).__name__}", flush=True)
            if attempt == 5:
                raise RuntimeError(f"Не удалось получить {remote}") from None
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="store_true", help="Также скачать SmolVLA 007500")
    parser.add_argument(
        "--backbone", action="store_true", help="Получить базовую SmolVLM2 для LeRobot"
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Получить три исходные модели COCO для сравнения скорости",
    )
    parser.add_argument(
        "--nov", default=os.getenv("SO101_NOV_URL"), help="Источник первого набора записей"
    )
    parser.add_argument(
        "--dec", default=os.getenv("SO101_DEC_URL"), help="Источник второго набора записей"
    )
    args = parser.parse_args()
    if not args.nov or not args.dec:
        parser.error("Укажите --nov и --dec или SO101_NOV_URL и SO101_DEC_URL")
    rows = json.loads(
        (ARCHIVE / "data/shared-dataset-manifest.json").read_text(encoding="utf-8-sig")
    )
    jobs = []
    for row in rows:
        dst = DATA / row["path"]
        jobs.append((args.nov, "/" + dst.as_posix(), dst, row))
    dec = json.loads((EXP / "archives.json").read_text(encoding="utf-8"))
    for row in dec:
        name = row["path"]
        if not (
            name.startswith("flora-rabbit-real-20261210-")
            and name.endswith("-usable.zip")
            and Path(name).name == name
        ):
            raise ValueError(name)
        jobs.append((args.dec, "/" + name, Path("datasets/recordings-20261210") / name, row))
    if args.checkpoint:
        archive = json.loads(
            (ARCHIVE / "evidence/server-artifact-manifest.json").read_text(encoding="utf-8-sig")
        )
        for row in archive:
            if row["path"].startswith(MODEL):
                jobs.append(
                    (
                        args.nov,
                        "/SO101-FloraRabbit-SmolVLA-H200/" + row["path"],
                        Path(row["path"]),
                        row,
                    )
                )
    if len(jobs) != 19 + (7 if args.checkpoint else 0) or len({j[2] for j in jobs}) != len(jobs):
        raise ValueError("Проверьте состав манифестов источников v1")
    if args.backbone:
        hf = json.loads((EXP / "backbone.json").read_text(encoding="utf-8"))
        revision = hf["revision"]
        for row in hf["files"]:
            url = f"https://huggingface.co/{hf['repo']}/resolve/{revision}/{row['path']}"
            jobs.append((None, url, Path(".cache/backbone") / revision / row["path"], row))
    if args.yolo:
        base = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        for name, size in {"yolo26n": 5544453, "yolo26s": 20422725, "yolo11s": 19313732}.items():
            record = json.loads((EXP / f"{name}.json").read_text(encoding="utf-8"))
            filename = f"{name}.pt"
            jobs.append(
                (
                    None,
                    base + filename,
                    Path(".cache/yolo") / filename,
                    {"sha256": record["sha256"], "size": size},
                )
            )
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(download, job) for job in jobs]
        for result in pending:
            result.result()


if __name__ == "__main__":
    main()
