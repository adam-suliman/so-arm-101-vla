"""Парные запуски PhysX. Один обзор YOLO и идентичные наблюдения для key4 и обеих π."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import os
import sys
import time
import traceback
import hashlib

import simv4_piwide_base as b
from simv4_piwide_base import need
from simv4_budget import kit

VARIANTS = ("key4", "geometry", "pi0", "pi05", "pi0-blind", "pi05-blind")


def raw_hash(value):
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def compress(images):
    """INTER_AREA при масштабе ровно 2 с целочисленным округлением OpenCV."""
    import numpy as np

    need(images.shape == (2, 480, 640, 3) and images.dtype == np.uint8)
    blocks = images.reshape(2, 240, 2, 320, 2, 3)
    return ((blocks.sum(axis=(2, 4), dtype=np.uint16) + 2) >> 2).astype(np.uint8)


def handoff(q, rgb, estimate):
    """На входе только измеренные запястные снимки, углы и ответ замороженной локализации."""
    import numpy as np
    from src.simv4_features import observed_features

    need(q.shape == (9, 6) and rgb.shape == (9, 480, 640, 3))
    names = np.array([estimate["frame"], estimate["goal_frame"]], dtype=int)
    need((names >= 0).all() and (names < 9).all(), "Ошибочный номер камеры")
    features = observed_features(estimate)
    need(features.shape == (2, 3) and np.isfinite(features).all())
    return dict(
        q_rad=q[names].copy(), rgb=compress(rgb[names]), x=features.astype("f")
    ), names.tolist()


def dependencies():
    from types import SimpleNamespace
    from src.simv4_manifest import files

    spec = b.selection()
    result = files(SimpleNamespace(mode="learned", checkpoint=b.KEY, vision=b.VISION))
    for file, digest in result.items():
        need(spec["files"].get(file) == digest, "Изменён исходник ориентира " + file)
    result.update(
        {
            "experiments/rabbit-sim-v4/selection-primary.json": b.sha(b.SELECTION),
            "outputs/rabbit-sim-v4/key4/best.safetensors": spec["policy_sha256"],
            "scripts/simv4_piwide_sim.py": b.sha(__file__),
            "scripts/simv4_piwide_base.py": b.sha(b.__file__),
        }
    )
    return result


def replay_data(stage, variant):
    import numpy as np

    base = b.OUT / stage / "key4"
    config = b.read(base / "run.json")
    ledger = b.read(base / "result.json")
    need(ledger["run_sha256"] == b.sha(base / "run.json"))
    need(ledger["episodes_sha256"] == b.sha(base / "episodes.jsonl"))
    first = [json.loads(line) for line in (base / "episodes.jsonl").read_bytes().splitlines()]
    path = b.OUT / stage / "predictions" / (variant + ".npz")
    source = b.read(path.with_suffix(".json"))
    inputs = b.source(stage) / "index.json"
    need(source["stage"] == stage and source["variant"] == variant)
    need(
        source["sha256"] == b.sha(path)
        and source["input_sha256"] == b.sha(inputs) == ledger["input_sha256"]
    )
    expected = [r["source"] for r in b.read(inputs)["rows"]]
    with np.load(path, allow_pickle=False) as data:
        uid = data["uid"].tolist()
        pred = data["key_rad"]
    need(uid == expected and pred.shape == (len(expected), 8, 6) and np.isfinite(pred).all())
    return config, first, dict(zip(uid, pred, strict=True)), source


def inspect_prefix(base, row, initial, trajectory):
    import numpy as np

    need(b.sha(base) == row["track_sha256"], "Нарушена целостность исходного обхода")
    with np.load(base, allow_pickle=False) as check:
        old = check["scan"]
        ref = check["initial"]
    need(
        np.array_equal(initial, ref) and np.array_equal(trajectory, old),
        "Не воспроизводится физическая история " + row["id"],
    )


def repeat_search(sim, base, preceding, history, scan, home):
    """Восстановить только историю решателя до контрольного обзора при несовпадении."""
    import numpy as np

    print("PIWIDE_HISTORY", preceding[-1]["id"], len(preceding) - 1, flush=True)
    sim.close()
    sim.__init__()
    for j, case in enumerate(preceding):
        initial, delay, stable = reset(sim, case, home)
        measured = sim.step(scan) if stable else np.zeros((0, 21), dtype="f")
        if j == len(preceding) - 1:
            return initial, delay, stable, measured
        f = base / (case["id"] + ".npz")
        need(b.sha(f) == history[j]["track_sha256"], f)
        with np.load(f, allow_pickle=False) as z:
            if len(z["track"]):
                sim.step(z["commands"])
    raise ValueError("Для восстановления требуется хотя бы один эпизод")


def reset(sim, case, home):
    import numpy as np
    from src.simv4_cases import reset_pose

    p = sim.reset(reset_pose(case), home, case["goal"])
    ticks = 0
    while (np.linalg.norm(p[13:16]) > 0.025 or np.linalg.norm(p[16:19]) > 0.5) and ticks < 90:
        p = sim.step(np.tile(home, (15, 1)))[-1]
        ticks += 15
    stable = bool(np.linalg.norm(p[13:16]) <= 0.025 and np.linalg.norm(p[16:19]) <= 0.5)
    return p, ticks, stable


def series(sim, stage, variant):
    import numpy as np
    from src.simv4_cases import cases, fingerprint
    from src.simv4_wrist import stations
    from src.simv4_action import motion, scan_motion
    from src.simv4_score import score, summary
    from simv4_client import Client

    split = b.split(stage)
    tests = cases(split["split"], split["count"], split["begin"])
    digest = fingerprint(tests)
    files = dependencies()
    scan, marks = scan_motion(stations())
    home = stations()[0]
    detect = variant == "key4"
    root = b.OUT / stage / variant
    root.mkdir(parents=True, exist_ok=False)
    config = dict(
        schema="piwide-sim-v1",
        variant=variant,
        stage=stage,
        split=split,
        physics=b.SETUP,
        scene_sha256=digest,
        files=files,
        search=b.VISION,
        count=len(tests),
        ids=[r["id"] for r in tests],
        marks=marks.tolist(),
        scan_sha256=raw_hash(scan),
    )
    client = None
    entries = []
    if detect:
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        camera = Renderer(SO101Kinematics(), b.SETUP, fast=True)
        source = b.source(stage)
        source.mkdir(parents=True, exist_ok=False)
    else:
        original, records, actions, source = replay_data(stage, variant)
        need(original == dict(config, variant="key4"), "Контракт двух запусков не совпадает")
    b.save(root / "run.json", config)
    results = []
    started = time.perf_counter()
    try:
        if detect:
            client = Client(b.KEY, root)
            need(client.sha == b.selection()["policy_sha256"], b.KEY)
        with (root / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as logfile:
            for i, case in enumerate(tests):
                halt = os.environ.get("PIWIDE_HOST_PAUSE")
                if (b.OUT / "pause").exists() or (halt and Path(halt).exists()):
                    raise RuntimeError("Остановка по запросу")
                uid = case["id"]
                t0 = time.perf_counter()
                initial, delay, stable = reset(sim, case, home)
                measured = sim.step(scan) if stable else np.zeros((0, 21), dtype="f")
                rebuilt = False
                if (
                    not detect
                    and raw_hash(np.vstack([initial, measured])) != records[i]["physical_prefix"]
                ):
                    initial, delay, stable, measured = repeat_search(
                        sim, b.OUT / stage / "key4", tests[: i + 1], records, scan, home
                    )
                    rebuilt = True
                meta = dict(
                    id=uid,
                    reset_steps=delay,
                    stable=stable,
                    scan_steps=len(measured),
                    physical_prefix=raw_hash(np.vstack([initial, measured])),
                    history_rebuilt=rebuilt,
                )
                response = None
                keys = None
                if detect and stable:
                    images = np.stack(
                        [camera.wrist(s[:6], s[6:13], case["goal"]) for s in measured[marks - 1]]
                    )
                    q = measured[marks - 1, :6]
                    response = client.predict(list(zip(q, images, strict=True)))
                    need(response["rgb_sha256"] == raw_hash(images), "Нарушена передача RGB")
                    meta.update(rgb_sha256=response["rgb_sha256"], q_sha256=raw_hash(q))
                    if "error" not in response:
                        packet, pair = handoff(q, images, response["estimate"])
                        name = f"{len(entries):04d}"
                        filename = source / (name + ".npz")
                        b.save_npz(filename, **packet)
                        item = dict(key=name, source=uid, sha256=b.sha(filename))
                        entries.append(item)
                        keys = np.asarray(response["actions"], float)
                        meta.update(
                            selected=pair,
                            estimate=response["estimate"],
                            input_sha256=item["sha256"],
                            inference_ms=response["policy_ms"],
                            vision_ms=response["vision_ms"],
                            peak_vram_mb=response["peak_vram_mb"],
                        )
                    else:
                        meta["search_error"] = response["error"]
                if not detect:
                    ref = records[i]
                    need(
                        ref["id"] == uid
                        and ref["stable"] == stable
                        and ref["reset_steps"] == delay,
                        uid,
                    )
                    inspect_prefix(b.OUT / stage / "key4" / (uid + ".npz"), ref, initial, measured)
                    need(ref["physical_prefix"] == meta["physical_prefix"], uid)
                    keys = actions.get(uid)
                    if keys is not None:
                        meta["input_sha256"] = ref["input_sha256"]
                    else:
                        need("input_sha256" not in ref, uid)
                commands = np.zeros((0, 6), dtype="f")
                ends = np.zeros(0, dtype=np.int64)
                track = np.zeros((0, 21), dtype="f")
                if keys is None:
                    result = dict(
                        outcome="no_search" if stable else "reset_unstable",
                        success=False,
                        full=False,
                    )
                else:
                    need(keys.shape == (8, 6) and np.isfinite(keys).all(), uid)
                    try:
                        commands, ends = motion(scan[-1], keys)
                        if len(commands) + len(scan) > 75 * 30:
                            raise ValueError("timeout")
                    except ValueError as error:
                        result = dict(
                            outcome="unreachable", success=False, full=False, detail=str(error)
                        )
                    else:
                        track = sim.step(commands)
                        result = score(track, case["goal"])
                path = root / (uid + ".npz")
                b.save_npz(
                    path,
                    initial=initial,
                    scan=measured,
                    scan_commands=scan,
                    marks=marks,
                    keys=np.asarray(keys) if keys is not None else np.zeros((0, 6)),
                    track=track,
                    commands=commands,
                    ends=ends,
                )
                row = dict(
                    **meta,
                    **result,
                    track_sha256=b.sha(path),
                    wall_s=round(time.perf_counter() - t0, 3),
                )
                print(json.dumps(row, allow_nan=False), file=logfile)
                results.append(row)
                print("PIWIDE_EP", variant, i + 1, uid, row["outcome"], row["wall_s"], flush=True)
    finally:
        if client is not None:
            client.close()
    if detect:
        b.save(
            source / "index.json",
            dict(
                schema="piwide-input-v1",
                stage=stage,
                task=b.ORIGINAL_TASK,
                rows=entries,
                origin=b.VISION,
                scan_sha256=raw_hash(scan),
            ),
        )
    need(files == dependencies(), "Смена кода во время физики")
    report = dict(
        **summary(results),
        stage=stage,
        variant=variant,
        input_sha256=b.sha(b.source(stage) / "index.json"),
        run_sha256=b.sha(root / "run.json"),
        episodes_sha256=b.sha(root / "episodes.jsonl"),
        prediction_sha256=None if detect else source["sha256"],
        wall_s=round(time.perf_counter() - started, 3),
    )
    b.save(root / "result.json", report)
    b.log("PIWIDE_RESULT", **report)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", action="store_true")
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--stage", choices=b.COUNTS, required=True)
    args = ap.parse_args()
    root = b.OUT / args.stage / args.variant
    need(not root.exists(), "Укажите новый, ещё не использованный выпуск")
    os.environ["SIMV4_VISION"] = b.VISION
    need("SIMV4_PIPE" not in os.environ, "Изолированная политика")
    if not args.kit:
        if args.stage == "test":
            from simv4_piwide_register import verify

            verify()
        if args.variant == "key4":
            b.preflight()
        else:
            b.preflight(commit=3300, vram=0, disk=600, ram=3300)
            replay_data(args.stage, args.variant)
        dependencies()
        rc = kit(Path(__file__).resolve(), sys.argv[1:])
        need((root / "result.json").exists() and rc == 0, f"Не получен результат {root}, exit {rc}")
        return
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            series(sim, args.stage, args.variant)
        finally:
            sim.close()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
