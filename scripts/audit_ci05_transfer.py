"""Сравнение прогноза для первого смыкания SO-101. Только локальные записи, без управления."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 45 тактов подхода, 9 тактов на смыкание и запас для всех фаз блока из 10.
OFFSETS = np.arange(-54, 9)
SEEDS = [2047, 2048, 2049]
BATCH = 40


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def onset(command):
    """Первый устойчивый переход после открытия по правилу из possible-regrasps.csv."""
    if len(command) < 10:
        return None
    w = np.lib.stride_tricks.sliding_window_view(command, 5)
    opened = np.flatnonzero(w.min(axis=1) >= 22)
    if len(opened):
        closed = np.flatnonzero(w.max(axis=1) <= 10)
        after = closed[closed >= opened[0] + 5]
        if len(after):
            return int(after[0])
    return None


def windows():
    import av
    import pyarrow.parquet as pq
    from rabbit_v3_runtime import DEST, DATA, STATE, WRIST, digest, TASK

    end = max(e["start"] + e["frames"] for e in DATA["episodes"] if e["split"] in ("train", "val"))
    table = pq.read_table(DEST / "data/chunk-000/file-000.parquet").slice(0, end)
    action, state = [np.array(table[k].to_pylist(), np.float32) for k in ("action", STATE)]
    counts, items, rows, excluded = {}, [], [], []
    for split in ("train", "val"):
        subset = [e for e in DATA["episodes"] if e["split"] == split]
        count = dict(total=len(subset), starts_le10=0, events=0)
        for e in subset:
            i = e["start"]
            a = action[i : i + e["frames"], 5]
            count["starts_le10"] += int(a[0] <= 10)
            t = onset(a)
            if t is None:
                if split == "val":
                    excluded.append(e["uid"])
                continue
            count["events"] += 1
            if split != "val":
                continue
            assert 0 <= t + OFFSETS[0] and t + OFFSETS[-1] < e["frames"] and e["task"] == TASK
            assert np.all(table["episode_index"].to_numpy()[i + t + OFFSETS] == e["episode_index"])
            assert np.array_equal(table["frame_index"].to_numpy()[i + t + OFFSETS], t + OFFSETS)
            rows.append(i + t + OFFSETS)
            items.append(
                dict(
                    uid=e["uid"],
                    episode=e["episode_index"],
                    onset=t,
                    video=e["video_id"],
                    start=int(e["video_start"] + t + OFFSETS[0]),
                    sha=e["video_sha256"],
                )
            )
        counts[split] = count
    images = np.empty((len(items), len(OFFSETS), 480, 640, 3), np.uint8)
    for video in sorted({e["video"] for e in items}):
        frame_map = {
            e["start"] + j: (n, j)
            for n, e in enumerate(items)
            if e["video"] == video
            for j in range(len(OFFSETS))
        }
        path = DEST / f"videos/{WRIST}/chunk-000/file-{video:03d}.mp4"
        assert {e["sha"] for e in items if e["video"] == video} == {digest(path)}
        with av.open(str(path)) as container:
            for k, frame in enumerate(container.decode(video=0)):
                if k in frame_map:
                    assert abs(frame.time * 30 - k) < 0.01
                    images[frame_map.pop(k)] = frame.to_ndarray(format="rgb24")
                if not frame_map:
                    break
        assert not frame_map
    other = np.empty(len(items), int)
    for month in ("202611", "202612"):
        ids = [k for k, e in enumerate(items) if month in e["uid"]]
        assert len(ids) > 1
        other[ids] = np.roll(ids, -1)
    assert np.all(other != np.arange(len(items)))
    for e, n in zip(items, other, strict=True):
        e["swap_uid"] = items[n]["uid"]
    idx = np.stack(rows)
    return (
        images,
        other,
        action[idx],
        state[idx],
        dict(events=items, counts=counts, excluded=excluded),
    )


def infer(dest):
    from rabbit_v3_runtime import (
        torch,
        load,
        read,
        autocast,
        digest,
        EXP,
        DEST,
        SPLIT,
        STATE,
        WRIST,
        TASK,
        REV,
    )

    selection = read(EXP / "selection.json")
    assert selection["split"] == digest(DEST / SPLIT)
    chosen = selection["candidates"]["extended"]
    path = Path(chosen["path"])
    assert digest(path / "model.safetensors") == chosen["sha256"]
    rgb, other, actions, states, manifest = windows()
    print("validation", manifest["counts"], "RGB", rgb.shape, flush=True)
    n, t, _ = states.shape
    policy, pre, post = load(path)
    policy.eval()
    flat = torch.from_numpy(rgb.reshape(n * t, 480, 640, 3))
    state = torch.from_numpy(states.reshape(n * t, 6))
    order = np.arange(n * t)
    swapped = order.reshape(n, t)[other].ravel()

    @torch.inference_mode()
    def predict(ids, lookup, noise):
        image = flat[lookup[ids]].permute(0, 3, 1, 2).float().div_(255)
        batch = {WRIST: image, STATE: state[ids], "task": [TASK] * len(ids)}
        policy.reset()
        with autocast():
            y = post(policy.predict_action_chunk(pre(batch), noise=noise[ids].cuda()))
        out = y.float().cpu().numpy()
        assert out.shape == (len(ids), 50, 6) and np.isfinite(out).all()
        return out[:, :24].copy()

    report = dict(
        manifest,
        seeds=SEEDS,
        batch=BATCH,
        model=chosen,
        base=REV,
        split=selection["split"],
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        offsets=[-54, 8],
        fps=30,
        parquet=digest(DEST / "data/chunk-000/file-000.parquet"),
    )
    np.savez(dest / "expert.npz", action=actions, state=states)
    for seed in SEEDS:
        noise = torch.randn((n * t, 50, 32), generator=torch.Generator().manual_seed(seed))
        if seed == SEEDS[0]:
            times = []
            for j in range(25):
                start = time.perf_counter()
                predict(order[j : j + 1], order, noise)
                if j >= 5:
                    times.append(round(1000 * (time.perf_counter() - start), 3))
            report["warm_ms"] = times
            print("batch1 p50/p95 ms", np.percentile(times, [50, 95]), flush=True)
            save(dest / "inputs.json", report)
        for name, lookup in (("real", order), ("swap", swapped)):
            start = time.perf_counter()
            y = np.concatenate(
                [predict(order[i : i + BATCH], lookup, noise) for i in range(0, n * t, BATCH)]
            )
            np.save(dest / f"{name}-{seed}.npy", y.reshape(n, t, 24, 6))
            print(seed, name, round(time.perf_counter() - start, 2), flush=True)


def sequences(chunks, states, stride, phase, model, config, smooth):
    """Блоки приходят без задержки, наблюдения всегда взяты из демонстрации."""
    from src.rabbit_sim import MotionPlan, action_for_sim, state_for_policy

    # Индекс 9 — начало сравниваемого окна, последняя команда до t0 — индекс 53.
    idx = np.arange(9, len(OFFSETS))
    age = (idx - 9 + phase) % stride
    raw = chunks[:, idx - age, age]
    if not smooth:
        return raw
    trace = []
    for pred, state in zip(chunks, states, strict=True):
        start = 9 - phase
        plan = MotionPlan(config, model.limits, action_for_sim(state[start], config))
        result = []
        for i in range(start, len(state), stride):
            result.extend(
                state_for_policy(q, config)
                for q, _, _ in plan.block(pred[i], min(stride, len(state) - i))
            )
        trace.append(result[phase:])
    return np.stack(trace)


def starts(folder):
    import cv2
    from sim_rabbit_worker import detector, CONFIG
    from src.rabbit_search import Search, Detection

    detect, sha = detector()
    split = json.loads((ROOT / "experiments/rabbit-real-v3/split.json").read_bytes())
    results = []
    video = None
    cap = None
    cursor = 0
    try:
        for e in split["episodes"]:
            if e["split"] != "train":
                continue
            if cap is None or video != e["video_id"] or cursor > e["video_start"]:
                if cap is not None:
                    cap.release()
                video, cursor = e["video_id"], 0
                path = (
                    ROOT
                    / "datasets/flora-rabbit-real-v3/videos/observation.images.wrist/chunk-000"
                    / f"file-{video:03d}.mp4"
                )
                assert hashlib.sha256(path.read_bytes()).hexdigest() == e["video_sha256"]
                cap = cv2.VideoCapture(str(path))
                assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 0.01
            while cursor < e["video_start"]:
                assert cap.grab()
                cursor += 1
            gate = Search(CONFIG, [0], 0)
            gate.settled(0, 0)
            hist = []
            for i in range(CONFIG["gate"]["max_station_frames"]):
                ok, bgr = cap.read()
                assert ok and bgr.shape == (480, 640, 3) and i < e["frames"]
                cursor += 1
                rows = detect(bgr[:, :, ::-1], {})["boxes"]
                candidates = [Detection(gate.label, b[4], tuple(b[:4])) for b in rows if b[5] == 0]
                hist.append([list(map(float, r[:5])) for r in rows if r[5] == 0])
                if gate.phase == "VERIFY":
                    t = (i + 1) * 1000 / 30
                    gate.observe(t, t, t, candidates, image_size=(640, 480), pose_ok=True)
            results.append(dict(uid=e["uid"], boxes=hist, handoff=gate.phase == "HANDOFF"))
    finally:
        if cap is not None:
            cap.release()
    counts = dict(
        train=len(results),
        first=sum(bool(e["boxes"][0]) for e in results),
        any_of_eight=sum(any(e["boxes"]) for e in results),
        handoff=sum(e["handoff"] for e in results),
    )
    print(counts, flush=True)
    save(
        folder / "starts.json", dict(counts=counts, sha256=sha, gate=CONFIG["gate"], train=results)
    )


def coverage(folder):
    """Ищем сходные положения среди любых кадров train. Сохраняем только индексы."""
    import pyarrow.parquet as pq

    split = json.loads((ROOT / "experiments/rabbit-real-v3/split.json").read_bytes())
    path = ROOT / "datasets/flora-rabbit-real-v3/data/chunk-000/file-000.parquet"
    data = pq.read_table(path).slice(0, split["train_frames"])
    states = np.array(data["observation.state"].to_pylist())
    ep = data["episode_index"].to_numpy()
    result = {}
    for name in ("vla-npfmr80x", "vla-ir9vav0j"):
        paths = sorted((ROOT / "outputs/sim" / name).glob("episode-*/inference.json"))
        group = []
        for file in paths:
            q = json.loads(file.read_bytes())[0]["state"]
            delta = np.abs(states - q)
            err = delta[:, :5].max(axis=1)
            err[delta[:, 5] > 10] = np.inf
            group.append(
                dict(
                    id=file.parent.name,
                    state=q,
                    min_deg=float(err.min()),
                    indices=np.flatnonzero(err <= 10).tolist(),
                )
            )
        result[name] = group
    assert list(map(len, result.values())) == [5, 20]
    candidates = {}
    for i in sorted({i for group in result.values() for r in group for i in r["indices"]}):
        e = split["episodes"][ep[i]]
        assert e["split"] == "train"
        candidates[i] = dict(
            uid=e["uid"], video=e["video_id"], frame=i - e["start"], start=e["video_start"]
        )
    save(folder / "nearby.json", dict(groups=result, candidates=candidates))


def check_rgb(folder):
    import cv2
    from src.rabbit_search import Search, Detection
    from sim_rabbit_worker import detector, CONFIG

    obj = json.loads((folder / "nearby.json").read_bytes())
    detect, sha = detector()
    frames = {}
    for e in obj["candidates"].values():
        frames.setdefault(e["video"], set()).update(
            range(e["start"] + max(0, e["frame"] - 2), e["start"] + e["frame"] + 1)
        )
    boxes = {}
    for vid, indices in frames.items():
        path = (
            ROOT
            / f"datasets/flora-rabbit-real-v3/videos/observation.images.wrist/chunk-000/file-{vid:03d}.mp4"
        )
        cap = cv2.VideoCapture(str(path))
        try:
            for k in range(max(indices) + 1):
                assert cap.grab()
                if k in indices:
                    ok, bgr = cap.retrieve()
                    assert ok and bgr.shape == (480, 640, 3)
                    boxes[vid, k] = detect(bgr[:, :, ::-1], {})["boxes"]
        finally:
            cap.release()
    for e in obj["candidates"].values():
        idx = e["start"] + e["frame"]
        gate = Search(CONFIG, [0], 0)
        gate.settled(0, 0)
        for f in range(max(e["start"], idx - 2), idx + 1):
            b = boxes[e["video"], f]
            candidates = [Detection(gate.label, x[4], tuple(x[:4])) for x in b if x[5] == 0]
            t = (3 - idx + f) * 1000 / 30
            gate.observe(t, t, t, candidates, image_size=(640, 480), pose_ok=True)
        e.update(
            detected=bool(candidates),
            roi=bool(gate.history),
            stable=gate.phase == "HANDOFF",
            boxes=b,
        )
    for name, group in obj["groups"].items():
        for row in group:
            for k in ("detected", "roi", "stable"):
                row[k] = sum(obj["candidates"][str(i)][k] for i in row["indices"])
        print(
            name,
            {
                k: sum(bool(row[k]) for row in group)
                for k in ("indices", "detected", "roi", "stable")
            },
        )
    obj["sha256"] = sha
    save(folder / "coverage.json", obj)


def score(folder):
    from so101_kinematics import SO101Kinematics
    from src.rabbit_sim import action_for_sim
    from scipy.spatial.transform import Rotation

    config = json.loads((ROOT / "configs/sim_rabbit_vla_smooth.json").read_bytes())
    model = SO101Kinematics()
    info = json.loads((folder / "inputs.json").read_bytes())
    with np.load(folder / "expert.npz") as data:
        states, actions = data["state"], data["action"]
    target, actual = actions[:, 9:], states[:, 9:]
    assert np.all(target[:, 45:50, 5] <= 10)
    assert len(target) == len(info["events"]) and info["seeds"] == SEEDS

    def tip(u):
        # Координаты одной точки неподвижного пальца не зависят от раскрытия.
        q = np.deg2rad(u[..., :5] + config["sim_zero_deg"]).reshape(-1, 5)
        f = {"base": model.base}
        rot = np.tile(np.eye(4), (len(q), 1, 1))
        for angle, (parent, child, before, after, axis) in zip(q.T, model.links[:5], strict=True):
            rot[:, :3, :3] = Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
            f[child] = f[parent] @ before @ rot @ after
        return ((f["gripper"] @ model.fixed_tip)[:, :3] * 1000).reshape(*u.shape[:-1], 3)

    reference = tip(target)
    for j, frame in enumerate(target[:, 0]):
        fixed = model.forward(action_for_sim(frame, config))["gripper"] @ model.fixed_tip
        np.testing.assert_allclose(reference[j, 0], fixed[:3] * 1000, atol=1.0e-6, rtol=0)
    early_mask = (target[:, :45, 5] >= 22) & (actual[:, :45, 5] >= 22)
    assert np.all(early_mask.sum(1) > 0)

    def metrics(result):
        assert result.shape == target.shape and np.isfinite(result).all()
        mm = np.linalg.norm(reference - tip(result), axis=-1)
        grip_error = np.abs(result[..., 5] - target[..., 5])
        early = (result[:, :45, 5] <= 10) & early_mask
        decision = result[:, 45:, 5] <= 10
        return dict(
            approach_mm=mm[:, :45].mean(1),
            last_half_second_mm=mm[:, 30:45].mean(1),
            grip_mae_pp=grip_error[:, 36:].mean(1),
            early_rate=early.sum(1) / early_mask.sum(1),
            close_within_300ms=decision.any(1).astype(float),
            close_at_t0=decision[:, 0].astype(float),
        )

    def summarize(runs):
        # Сначала усреднение фаз блока и шума внутри эпизода, затем по эпизодам.
        return {k: np.stack([r[k] for r in runs]).mean(0) for k in runs[0]}

    samples = {"hold": metrics(actual)}
    # Дополнительная проверка: один прогноз из ещё открытого захвата за 0,3 с.
    lead = int(np.flatnonzero(OFFSETS == -9)[0])
    opened = (actions[:, lead, 5] >= 22) & (states[:, lead, 5] >= 22)
    ahead = {
        "eligible": [item["uid"] for item, take in zip(info["events"], opened, strict=True) if take]
    }
    for condition in ("real", "swap"):
        results = {}
        ahead[condition] = {}
        for seed in SEEDS:
            chunks = np.load(folder / f"{condition}-{seed}.npy", allow_pickle=False)
            ahead[condition][seed] = int((chunks[opened, lead, 9:18, 5] <= 10).any(1).sum())
            for stride in (1, 3, 10):
                for phase in range(stride):
                    for smooth in [False, True] if condition == "real" else [False]:
                        name = f"{condition}-{'filtered' if smooth else 'raw'}-{stride}"
                        y = sequences(chunks, states, stride, phase, model, config, smooth)
                        results.setdefault(name, []).append(metrics(y))
        samples.update({k: summarize(runs) for k, runs in results.items()})
    rows = {
        name: {m: float(s.mean()) for m, s in values.items()} for name, values in samples.items()
    }
    per_episode = [
        {
            **e,
            "rows": {
                name: {m: float(s[i]) for m, s in metrics_.items()}
                for name, metrics_ in samples.items()
            },
        }
        for i, e in enumerate(info["events"])
    ]
    summary = dict(
        inputs=info,
        batch1_ms_p50_p95=np.percentile(info["warm_ms"], [50, 95]).tolist(),
        t0_still_open=int((actual[:, 45, 5] >= 22).sum()),
        early_frames=int(early_mask.sum()),
        rows=rows,
        per_episode=per_episode,
        single_forecast_300ms_before=ahead,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save(folder / "results.json", summary)
    print("batch1 p50/p95", summary["batch1_ms_p50_p95"])
    print(*rows["hold"])
    for name, values in rows.items():
        print(name, *[round(v, 4) for v in values.values()], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["infer", "starts", "coverage", "check-rgb", "score"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    output = args.folder.resolve()
    if args.mode == "infer":
        output.mkdir(parents=True, exist_ok=False)
        infer(output)
    elif args.mode == "starts":
        starts(output)
    elif args.mode == "coverage":
        coverage(output)
    elif args.mode == "check-rgb":
        check_rgb(output)
    else:
        score(output)
