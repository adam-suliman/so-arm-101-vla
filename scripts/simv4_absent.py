"""Проверка допуска к захвату на сохранённых обзорах и их отрицательных парах, без движения."""

from pathlib import Path
import sys
import argparse
import json
import hashlib
import time
import collections
import numpy as np
from simv4_budget import check, free, OUT, ROOT

sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
from src.simv4_cases import SETUP, save
from src.simv4_render import Renderer, LABELS
from src.simv4_online import can_finish
from simv4_graph_service import GraphClient, validate
from src.simv4_manifest import digest
from so101_kinematics import SO101Kinematics

SOURCE = "ry4dev"
TYPES = ("both", "no_rabbit", "no_goal", "blank")


def inputs(renderer, states, goal, which):
    flags = {"goal": which in ("both", "no_rabbit"), "rabbit": which in ("both", "no_goal")}
    cover = collections.Counter()
    views = []
    for state in states:
        q = state[:6].copy()
        pose = state[6:13].copy()
        if not flags["rabbit"]:
            pose[2] = 2.0
        rgb, mask, _ = renderer.debug(q, pose, goal if flags["goal"] else [-3.0, -3.0])
        for k in flags:
            cover[k] += int((mask == LABELS[k]).sum())
        views.append((q, rgb))
    for key, expected in flags.items():
        assert bool(cover[key]) == expected, (which, key, cover)
    return views, dict(cover)


def response(model, views):
    calls = []
    for n in (3, 6, 9):
        data = model.predict(views[:n])
        calls.append(
            dict(n=n, error=data.get("error"), hash=data["rgb_sha256"], issued="actions" in data)
        )
        if n == 9 or can_finish(data):
            break
    return dict(allowed="actions" in data, early=n < 9, queries=calls, error=data.get("error"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--images-only", action="store_true")
    a = p.parse_args()
    if (
        not __debug__
        or not a.run.replace("-", "").isalnum()
        or not 0 <= a.begin < a.begin + a.count <= 128
    ):
        p.error("Ожидается имя нового прогона и диапазон из 128 сцен")
    check(2000, 0, 120, commit=1740) if a.images_only else check(6200, 3950, 1024, commit=5920)
    source = OUT / SOURCE
    target = OUT / a.run
    base = json.loads((source / "run.json").read_bytes())
    rows = [json.loads(line) for line in (source / "episodes.jsonl").read_bytes().splitlines()]
    assert base["args"]["split"] == "dev" and base["args"]["mode"] == "learned" and len(rows) == 128
    selected = validate("key4")
    assert json.loads((source / "policy.json").read_bytes())["sha256"] == selected
    target.mkdir(exist_ok=False)
    spec = dict(
        args=vars(a),
        key4=selected,
        script=digest(Path(__file__)),
        source=SOURCE,
        cases=digest(source / "run.json"),
        logs=digest(source / "episodes.jsonl"),
        engine=digest(ROOT / "scripts/simv4_graph_service.py"),
        gate=digest(ROOT / "src/simv4_online.py"),
        kinds=TYPES,
        scheme="Original q at 9 stations, RGB rerender, verify mask; only q+RGB cross process boundary",
    )
    save(target / "protocol.json", spec)
    render = Renderer(SO101Kinematics(), SETUP, fast=True)
    results = []
    model = None if a.images_only else GraphClient("key4", target)
    t = time.perf_counter()
    try:
        with (target / "observations.jsonl").open("x", encoding="utf-8", buffering=1) as f:
            for i in range(a.begin, a.begin + a.count):
                r = rows[i]
                c = base["cases"][i]
                assert c["id"] == r["id"]
                with np.load(source / (c["id"] + ".npz")) as pack:
                    states = pack["scan_track"][pack["observations"] - 1]
                assert states.shape == (9, 21)
                for kind in TYPES:
                    frames, cover = inputs(render, states, c["goal"], kind)
                    sha = hashlib.sha256(np.stack([im for _, im in frames]).tobytes()).hexdigest()
                    if kind == "both":
                        assert sha == r["prediction"]["rgb_sha256"]
                    prediction = {} if model is None else response(model, frames)
                    item = dict(id=c["id"], kind=kind, counts=cover, hash=sha, **prediction)
                    f.write(json.dumps(item, allow_nan=False) + "\n")
                    results.append(item)
                if i % 8 == 0:
                    m = free()
                    print("PAIRS", i - a.begin + 1, m, flush=True)
                    if m.get("commit", 1e6) < 1280 or m["ram"] < 1700:
                        raise MemoryError(m)
    finally:
        if model is not None:
            model.close()
    report = {}
    for kind in TYPES:
        group = [r for r in results if r["kind"] == kind]
        g = dict(n=len(group), unique=len({r["hash"] for r in group}))
        if model is not None:
            g.update(
                authorized=sum(r["allowed"] for r in group),
                any_actions=sum(any(x["issued"] for x in r["queries"]) for r in group),
                outcomes=dict(collections.Counter(r["error"] or "prediction" for r in group)),
            )
        report[kind] = g
    save(
        target / "result.json",
        dict(
            summary=report, wall=time.perf_counter() - t, log=digest(target / "observations.jsonl")
        ),
    )
    print("PAIRED", report, flush=True)


if __name__ == "__main__":
    main()
