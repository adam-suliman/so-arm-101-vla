"""Стратифицированные случайные старты для прогона LeIsaac с выбранной real-v3."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import secrets

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "configs/sim_rabbit_vla_smooth.json"
SELECTION = "experiments/rabbit-real-v3/selection.json"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def starts(seed, count, cell):
    # Радиус семплируем равномерно по площади кольцевого сектора, азимут по отдельным секторам.
    rng = random.Random(seed)
    low, high = -11, 34
    inner, outer = 0.192, 0.251
    mat = cell["mat_center_xy_m"]
    goal = cell["goal_center_xy_m"]
    radius = math.hypot(*cell["figure_size_xyz_m"][:2]) / 2
    poses = []
    for i in range(count):
        angle = math.radians(low + (high - low) * (i + rng.random()) / count)
        r = math.sqrt(rng.uniform(inner**2, outer**2))
        xy = [round(r * f(angle), 6) for f in (math.cos, math.sin)]
        yaw = round(rng.uniform(-math.pi / 3, math.pi / 3), 6)
        if any(abs(x - c) + radius > w / 2 for x, c, w in zip(xy, mat, cell["mat_size_xy_m"])):
            raise ValueError("Старт вне коврика")
        if all(abs(x - c) <= w / 2 + radius for x, c, w in zip(xy, goal, cell["goal_size_xy_m"])):
            raise ValueError("Старт пересекает цель")
        poses.append([*xy, yaw])
    rng.shuffle(poses)
    return poses, dict(
        seed=seed,
        radius_m=[inner, outer],
        bearing_deg=[low, high],
        yaw_deg=[-60, 60],
        angular_strata=count,
        shuffled=True,
        radial_distribution="uniform_area",
    )


def bundle():
    selection = read(SELECTION)
    name = selection["winner"]
    chosen = selection["candidates"][name]
    path = ROOT / chosen["path"]
    cfg = read(path / "local_train_config.json")
    if cfg["selected_step"] != chosen["step"] or cfg["split_sha256"] != selection["split"]:
        raise ValueError("Шаг или выборка не соответствует проверенной модели")
    files = []
    for file in sorted(path.iterdir()):
        if file.is_file() and file.suffix in (".json", ".safetensors"):
            with file.open("rb") as stream:
                sha = file_digest(stream, "sha256").hexdigest()
            files.append(dict(path=file.name, sha256=sha, size=file.stat().st_size))
    if len(files) != 7 or not any(
        f["path"] == "model.safetensors" and f["sha256"] == chosen["sha256"] for f in files
    ):
        raise ValueError("Модель real-v3 не совпадает с зафиксированным выбором")
    return dict(
        checkpoint=chosen["path"],
        step=chosen["step"],
        variant=name,
        sha256=chosen["sha256"],
        files=files,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--placement",
        type=Path,
        help="Параметры гибридного переноса после начального подхода SmolVLA",
    )
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbelow(2**30)
    if not (0 <= seed <= 2147482647 and 1 <= args.count <= 1000):
        parser.error("Недопустимое число эпизодов или seed")
    setup = read(PROFILE)
    setup["reset_xy_yaw"], setup["sampling"] = starts(
        seed, args.count, read("configs/sim_workcell.json")
    )
    setup["policy_bundle"] = bundle()
    if args.placement:
        settings = read(args.placement)
        setup["assist"] = settings["assist"]
        setup["scan_extra_deg"] = settings["scan_extra_deg"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(setup, out, indent=2, allow_nan=False)
        out.write("\n")
    print("Seed", seed, "step", setup["policy_bundle"]["step"], "starts", setup["reset_xy_yaw"])


if __name__ == "__main__":
    main()
