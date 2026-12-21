"""Объединение непересекающихся эпизодов. Без повторного кодирования изображений и запуска CUDA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
import numpy as np
from safetensors.numpy import load_file, save_file
from src.simv4_manifest import digest
from src.benchmark_sources import matches_source
from src.simv4_cases import save
from src.simv4_horizon import HORIZON, XT

HERE = Path(__file__).resolve()
SETS = ("train", "val")


def read(p):
    return json.loads(p.read_bytes())


def inspect(folder):
    meta = read(folder / "index.json")
    assert meta["schema"] == "horizon-vision-1"
    for path, sha in meta["files"].items():
        assert matches_source(path, digest(ROOT / path), sha), path
    for split in SETS:
        part = meta["sets"][split]
        assert part["width"] == meta["width"] and part["times"] == XT.tolist()
        assert part["shape"] == [part["n"], len(XT), (part["width"] // 64) ** 2, 960]
        images = folder / (split + ".bf16")
        labels = folder / (split + ".safetensors")
        assert (
            images.stat().st_size == 2 * np.prod(part["shape"]) and digest(images) == part["visual"]
        )
        assert digest(labels) == part["numeric"]
    return meta


def merged_files(folders, items):
    files = {HERE.relative_to(ROOT).as_posix(): digest(HERE)}
    for folder, info in zip(folders, items, strict=True):
        assert info["width"] == items[0]["width"] and info["source"] == items[0]["source"]
        for k, v in info["files"].items():
            if files.setdefault(k, v) != v:
                raise ValueError("Версии не совпадают " + k)
        files[(folder / "index.json").relative_to(ROOT).as_posix()] = digest(folder / "index.json")
    return files


def layout(folders, items):
    used = set()
    schedule = {}
    for s in SETS:
        schedule[s] = []
        for folder, meta in zip(folders, items, strict=True):
            n = meta["sets"][s]["n"]
            data = load_file(str(folder / (s + ".safetensors")))
            assert data["q"].shape == (n, len(XT), 6) and data["feat"].shape == (n, 2, 3)
            assert data["target"].shape == (n, len(XT), HORIZON, 6)
            assert data["seed"].shape == (n,) and np.issubdtype(data["seed"].dtype, np.integer)
            assert all(np.isfinite(x).all() for x in data.values())
            ids = data["seed"].tolist()
            del data
            if len(set(ids)) != n or used.intersection(ids):
                raise ValueError(f"Пересечение эпизодов в {s} у {folder.name}")
            used.update(ids)
            schedule[s].extend(ids)
    return schedule


def assemble(folders, items, schedule, dest, files, initial):
    begin = perf_counter()
    dest.mkdir(exist_ok=False)
    spec = dict(
        schema="horizon-vision-1",
        source=items[0]["source"],
        width=items[0]["width"],
        args=dict(parts=[d.name for d in folders]),
        initial=initial,
        files=files,
        sets={},
        method="Order-preserving binary append within each partition. No resampling and no new RGB.",
    )
    for s in SETS:
        n = len(schedule[s])
        img = dest / (s + ".bf16")
        num = dest / (s + ".safetensors")
        dimension = [n, *items[0]["sets"][s]["shape"][1:]]
        data = {}
        cursor = 0
        with img.open("xb") as stream:
            for folder in folders:
                src = load_file(str(folder / num.name))
                size = len(src["seed"])
                if not data:
                    data = {k: np.empty((n, *v.shape[1:]), v.dtype) for k, v in src.items()}
                assert src.keys() == data.keys()
                for k, buf in data.items():
                    assert buf.dtype == src[k].dtype
                    buf[cursor : cursor + size] = src[k]
                del src
                with (folder / img.name).open("rb") as f:
                    shutil.copyfileobj(f, stream, 4 << 20)
                cursor += size
        assert cursor == n and data["seed"].tolist() == schedule[s]
        save_file(data, str(num))
        del data
        spec["sets"][s] = dict(
            n=n,
            width=spec["width"],
            files=files,
            times=XT.tolist(),
            shape=dimension,
            visual=digest(img),
            numeric=digest(num),
            wall=perf_counter() - begin,
        )
        save(dest / (s + ".json"), spec["sets"][s])
    save(dest / "index.json", spec)


def validate(dest, folders, schedule, files):
    meta = inspect(dest)
    assert meta["files"] == files and meta["args"]["parts"] == [p.name for p in folders]
    for s in SETS:
        target = load_file(str(dest / (s + ".safetensors")))
        assert target["seed"].tolist() == schedule[s]
        cursor = 0
        with (dest / (s + ".bf16")).open("rb") as img:
            for folder in folders:
                part = load_file(str(folder / (s + ".safetensors")))
                n = len(part["seed"])
                for name, buf in part.items():
                    np.testing.assert_array_equal(buf, target[name][cursor : cursor + n])
                del part
                with (folder / (s + ".bf16")).open("rb") as src:
                    while chunk := src.read(4 << 20):
                        assert img.read(len(chunk)) == chunk
                cursor += n
            assert not img.read(1) and cursor == len(schedule[s])
        del target
        print("VERIFIED", s, cursor, meta["sets"][s]["visual"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if (
        not __debug__
        or len(set(a.parts)) != len(a.parts)
        or len(a.parts) < 2
        or a.run in a.parts
        or not all(re.fullmatch("horizon-[a-z0-9-]+", x) for x in [a.run, *a.parts])
    ):
        p.error("Укажите разные имена horizon-*")
    paths = [OUT / x for x in a.parts]
    size = sum(
        (d / (s + ext)).stat().st_size
        for s in SETS
        for ext in (".bf16", ".safetensors")
        for d in paths
    )
    initial = check(
        3660, 0, 480 + size // 2**20 if not a.verify and not a.plan else 330, commit=3410
    )
    metadata = [inspect(d) for d in paths]
    files = merged_files(paths, metadata)
    schedule = layout(paths, metadata)
    print(
        "MERGE", a.parts, {k: len(v) for k, v in schedule.items()}, "MiB", size // 2**20, flush=True
    )
    if a.plan:
        return
    if not a.verify:
        assemble(paths, metadata, schedule, OUT / a.run, files, initial)
    validate(OUT / a.run, paths, schedule, files)


if __name__ == "__main__":
    main()
