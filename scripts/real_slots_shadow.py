"""Проверка первого пакета slots-4 по исходным RGB и энкодерам реальных обзоров.
Только файлы. COM, камера, исполнитель движения и физические команды отсутствуют.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".cache/simv4-extra")]
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
from simv4_budget import check

BASE = ROOT / "outputs/real-ik"
WEIGHT = "9b7ca20ebf3ffd753e610902e834a9476ea79c822d52f183ff947d98fc6a00ce"


def read(path):
    return json.loads(path.read_bytes())


def observations():
    import cv2
    import numpy as np

    for log in sorted(BASE.glob("*/events.jsonl")):
        for line in log.read_bytes().splitlines():
            r = json.loads(line)
            if r.get("event") != "seen" or not r.get("obs"):
                continue
            obs = r["obs"]
            src = log.parent / r["folder"]
            history = read(src / "detections.json")
            d = history["history"][-1]
            rgb = cv2.cvtColor(cv2.imread(str(src / "detected.png")), cv2.COLOR_BGR2RGB)
            if rgb.shape != (480, 640, 3) or hashlib.sha256(rgb).hexdigest() != d["rgb_sha256"]:
                raise ValueError(f"Несовпадение RGB в {src}")
            if history["model"] != obs["sha256"] or abs(d["cam"] - obs["observed_at"]) > 0.0001:
                raise ValueError(f"Другой детектор или время кадра в {src}")
            x = np.asarray(d["state"], float)
            if x.shape != (6,) or not np.isfinite(x).all():
                raise ValueError("Ожидались шесть показаний руки")
            yield (
                dict(
                    source=src.relative_to(ROOT).as_posix(),
                    rgb_sha256=d["rgb_sha256"],
                    detector_sha256=obs["sha256"],
                    state=x.tolist(),
                    cam_state_ms=1000 * (d["state_time"] - d["cam"]),
                    confidence=obs["confidence"],
                    xy=obs["xy"],
                    angle=obs["angle"],
                ),
                rgb,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Только входные данные без запуска CUDA")
    args = ap.parse_args()
    import numpy as np
    from src.rabbit_sim import action_for_sim, state_for_policy
    from src.simv4_cases import SETUP
    from src.simv4_features import observed_features
    from src.simv4_intent import prepare_observation
    from src.simv4_wrist import stations
    from src.simv4_horizon import STRIDE

    if not __debug__:
        raise RuntimeError("Нужны проверки Python")
    goal = (
        np.asarray(read(ROOT / "configs/real_rabbit_ik.json")["measured_goal_mm"]) * 0.001
    ).tolist()
    samples = list(observations())
    print("Синхронизированные RGB и положения", len(samples), "цель стенда, м", goal, flush=True)
    if not samples:
        raise ValueError("Нет исходных наблюдений")
    if args.check:
        return
    check(5500, 4400, 240, commit=5700)
    from simv4_slots_model import Wrist

    network = Wrist("slots-4")
    if network.sha != WEIGHT:
        raise RuntimeError("Контрольная сумма адаптера slots-4")
    path = Path(tempfile.mkdtemp(prefix="shadow-slots-", dir=BASE))
    print("OUTPUT", path, flush=True)
    results = []
    poses = []
    with (path / "probes.jsonl").open("x", encoding="utf8") as stream:
        for item, rgb in samples:
            x = np.asarray(item["state"])
            q = action_for_sim(x, SETUP)
            np.testing.assert_allclose(state_for_policy(q, SETUP), x, atol=1e-7)
            # У реальной серии есть геометрия запястного детектора и измеренный квадрат.
            # Это адаптация входа. Иная поза обзора не равнозначна штатному девятому ракурсу.
            loc = prepare_observation(
                dict(xy=item["xy"], angle=item["angle"], goal=goal), True, True
            )
            features = observed_features(loc)
            out = network.act(q, rgb, features, 0)
            values = np.asarray(out["actions"])
            if values.shape != (50, 6) or not np.isfinite(values).all():
                raise ValueError("Прогноз модели должен быть конечным 50×6")
            poses.append(values)
            first = np.abs(np.rad2deg(values[0, :5] - q[:5]))
            station = np.abs(np.rad2deg(stations()[-1, :5] - q[:5]))
            row = dict(
                **item,
                goal_m=goal,
                features=features.tolist(),
                probe_tick=0,
                handoff_error_deg=station.tolist(),
                first_raw_delta_deg=first.tolist(),
                ms=out["ms"],
                initial_sha256=out["initial_sha"],
            )
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            results.append(row)
    np.save(path / "raw_predictions_rad.npy", np.stack(poses), allow_pickle=False)

    def spread(key):
        z = np.max([r[key] for r in results], axis=1)
        return np.percentile(z, [0, 50, 100]).tolist()

    summary = dict(
        checkpoint="slots-4",
        sha256=network.sha,
        source="recorded_real_yolo_fixed_target",
        probes=len(results),
        shape=list(np.shape(poses)),
        stride=STRIDE,
        commands_sent=0,
        handoff_max_axis_deg_min_median_max=spread("handoff_error_deg"),
        first_raw_max_axis_deg_min_median_max=spread("first_raw_delta_deg"),
        latency_ms_after_warmup_p50_p95=np.percentile(
            [r["ms"] for r in results[1:]], [50, 95]
        ).tolist()
        if len(results) > 1
        else None,
    )
    data = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    (path / "summary.json").write_text(data + "\n", encoding="utf8")
    print(data, flush=True)


if __name__ == "__main__":
    main()
