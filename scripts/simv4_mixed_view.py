"""Восстановить ссылки на сырые демонстрации для финальной сверки predict_action_chunk.

У первого формата horizon-vision-1 поле data указывает на один исходный каталог.
После последовательного объединения у кэша несколько источников. Здесь формируется
отдельное представление с тем же порядком и с сохранением всех исходных хешей.
Модель и исходные каталоги не изменяются.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
import numpy as np
from safetensors.numpy import load_file

from simv4_horizon_cache import samples, load
from simv4_horizon_join import inspect, read, save, SETS, digest

HERE = Path(__file__).resolve()


def directory(name):
    if not re.fullmatch(r"horizon-[a-z0-9-]+", name):
        raise ValueError(name)
    d = OUT / name
    if d.resolve() != OUT.resolve() / name:
        raise ValueError(d)
    return d


def ordered(source, meta):
    result = {}
    keep = dict(meta["files"])
    keep[HERE.relative_to(ROOT).as_posix()] = digest(HERE)
    keep[(source / "index.json").relative_to(ROOT).as_posix()] = digest(source / "index.json")
    used = set()
    for split in SETS:
        result[split] = []
        for name in meta["args"]["parts"]:
            p = directory(name) / "index.json"
            assert keep[p.relative_to(ROOT).as_posix()] == digest(p)
            original = read(p)
            d = directory(original["args"]["data"])
            assert keep[(d / "result.json").relative_to(ROOT).as_posix()] == digest(
                d / "result.json"
            )
            items = samples(d, split == "val", original["args"]["pilot"])
            assert len(items) == original["sets"][split]["n"]
            for row in items:
                path = d / row["file"]
                assert path.resolve().is_relative_to(d.resolve()) and digest(path) == row["sha256"]
                assert row["success"] and row["case"]["seed"] not in used
                used.add(row["case"]["seed"])
                result[split].append(dict(row, file="../" + path.relative_to(OUT).as_posix()))
        assert len(result[split]) == meta["sets"][split]["n"]
        seed = load_file(str(source / (split + ".safetensors")))["seed"]
        assert seed.tolist() == [r["case"]["seed"] for r in result[split]]
    return result, keep


def materialize(source, dest, meta, parts, keep):
    dest.mkdir(exist_ok=False)
    # "edges" is an optional second training group read by samples, all merged rows are in "train".
    save(dest / "run.json", dict(files=keep, source=source.name, order=meta["args"]["parts"]))
    records = {}
    for key, rows in dict(**parts, edges=[]).items():
        f = dest / (key + ".jsonl")
        with f.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        records[key] = dict(n=len(rows), sha=digest(f))
    save(
        dest / "result.json",
        dict(schema="horizon-1", spec=digest(dest / "run.json"), parts=records),
    )
    files = dict(keep)
    files[(dest / "result.json").relative_to(ROOT).as_posix()] = digest(dest / "result.json")
    ready = dict(meta, args=dict(**meta["args"], data=dest.name, pilot=False), files=files, sets={})
    for split in SETS:
        # Store independent copies. This directory can be removed after training without changing its sources.
        for ext in (".safetensors", ".bf16"):
            shutil.copyfile(source / (split + ext), dest / (split + ext))
        ready["sets"][split] = dict(meta["sets"][split], files=files)
        save(dest / (split + ".json"), ready["sets"][split])
    save(dest / "index.json", ready)


def validate(dest, meta, parts):
    ready = inspect(dest)
    assert ready["args"] == dict(**meta["args"], data=dest.name, pilot=False)
    for split in SETS:
        rows = samples(dest, split == "val", False)
        assert rows == parts[split]
        for key in ("shape", "numeric", "visual", "width", "times", "n"):
            assert ready["sets"][split][key] == meta["sets"][split][key]
        ref = load_file(str(dest / (split + ".safetensors")))
        assert ref["seed"].tolist() == [r["case"]["seed"] for r in rows]
        indices = [0]
        for name in meta["args"]["parts"]:
            n = read(directory(name) / "index.json")["sets"][split]["n"]
            indices += [indices[-1] + n - 1, indices[-1] + n]
        assert indices.pop() == len(rows)
        for k in sorted(set(indices)):
            pixels, q, f, y, seed = load(dest, rows[k])
            assert pixels.shape == (45, 480, 640, 3) and seed == ref["seed"][k]
            for raw, label in ((q, "q"), (f, "feat"), (y, "target")):
                np.testing.assert_array_equal(raw.astype("f"), ref[label][k])
            del pixels
        print("VIEW", split, len(rows), "raw boundaries", sorted(set(indices)), flush=True)
        del ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.source == a.run:
        p.error("Нужны разные каталоги и включённые проверки")
    source, dest = map(directory, (a.source, a.run))
    size = sum((source / (k + e)).stat().st_size for k in SETS for e in (".safetensors", ".bf16"))
    check(3550, 0, 650 + (0 if a.verify else size // 2**20), commit=3110)
    meta = inspect(source)
    parts, keep = ordered(source, meta)
    if not a.verify:
        materialize(source, dest, meta, parts, keep)
    validate(dest, meta, parts)
    print("READY", dest.name, digest(dest / "index.json"))


if __name__ == "__main__":
    main()
