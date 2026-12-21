"""Только симулятор и оценка. Протокол случайных сцен и геометрия физической оболочки."""

from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CELL = json.loads((ROOT / "configs/sim_workcell.json").read_bytes())
SETUP = json.loads((ROOT / "configs/sim_rabbit_vla_smooth.json").read_bytes())
TABLE = CELL["table_surface_z_m"]
HZ = 30
OUT = ROOT / "outputs/rabbit-sim-v4"
EXP = ROOT / "experiments/rabbit-sim-v4"
# Положение покоя из симуляции 12.12, см. nvidia-aspire/isaac_series.py.
REST_WXYZ = [0.7827087640762329, -0.5628934502601624, -0.19045279920101166, -0.18505577743053436]
SEEDS = dict(
    train=41000000,
    dev=42000000,
    fixed_dev=43000000,
    test=44000000,
    fixed_test=45000000,
    edge=46000000,
    near=47000000,
    replay=48000000,
    vision=49000000,
    rtx_dev=50000000,
    rtx_test=51000000,
    audit=52000000,
    sector=53000000,
)
CORNERS_PATH = EXP / "hull.json"


def save(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False, ensure_ascii=False) + "\n", "utf8")
    tmp.replace(path)


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def requested_cases(args):
    explicit = getattr(args, "scene", None)
    if explicit is None:
        return cases(args.split, args.count, args.begin)
    if (
        args.count != 1
        or args.split != "demo"
        or len(explicit) != 5
        or not np.isfinite(explicit).all()
    ):
        raise ValueError("Для явной расстановки нужен один эпизод demo и пять чисел")
    x, y, yaw, tx, ty = map(float, explicit)
    item = dict(
        id="demo-" + fingerprint(explicit)[:12] + f"-{args.begin:06d}",
        source="sim",
        task=CELL["task_instruction"],
        seed=65000000 + args.begin,
        start=[x / 1000, y / 1000],
        goal=[tx / 1000, ty / 1000],
        yaw=float(np.deg2rad(yaw)),
    )
    center = np.asarray(CELL["mat_center_xy_m"])
    size = np.asarray(CELL["mat_size_xy_m"]) / 2
    if (np.abs(vertices(reset_pose(item))[0, :, :2] - center) > size + 1e-8).any():
        raise ValueError("В этой позе фигурка выйдет за коврик")
    if (
        np.abs(np.array(item["goal"]) - center) + np.array(CELL["goal_size_xy_m"]) / 2 > size + 1e-8
    ).any():
        raise ValueError("Белый квадрат выходит за коврик")
    return [item]


def cases(split, n, begin=0):
    if split.startswith("sides_"):
        from src.simv4_support import samples

        return samples(split, n, begin, CELL)
    if split in (
        "dev_flush",
        "dev_anywhere",
        "train_flush",
        "train_anywhere",
        "test_flush",
        "test_anywhere",
        "demo_anywhere",
    ):
        return wide_cases(split, n, begin)
    if split == "pi_val":
        # Пять отдельных контрольных передач из старого запуска. Кватернионы восстановлены.
        assert n == 5 and begin == 0
        folder = OUT.parent / "rabbit-sim-v4-pi"
        base = json.loads((folder / "initial_5.json").read_bytes())
        with np.load(folder / "initial_5.npz") as saved:
            return [
                dict(
                    id=f"pi_val-{i:06d}",
                    seed=57000000 + i,
                    source="sim",
                    task=CELL["task_instruction"],
                    start=c["center_m"][:2],
                    goal=saved["goal"][i].tolist(),
                    yaw=c["reset_yaw"],
                    original=c["uid"],
                    reconstruction=base["note"],
                )
                for i, c in enumerate(base["cases"])
            ]
    dev_seeds = dict(
        dev_base=54000000, dev_tip=55000000, dev_goal=56000000, dev_near=64000000, demo=65000000
    )
    assert (
        (split in SEEDS or split in dev_seeds) and n > 0 and begin >= 0 and n + begin <= 1_000_000
    )
    m = np.asarray(CELL["mat_center_xy_m"])
    edge = np.asarray(CELL["mat_size_xy_m"]) / 2
    records = []
    for i in range(begin, begin + n):
        seed = (SEEDS[split] if split in SEEDS else dev_seeds[split]) + i
        rng = np.random.default_rng(seed)
        yaw = rng.uniform(-np.pi, np.pi)
        for _ in range(10000):
            a = m + rng.uniform(-1, 1, 2) * (edge - 0.038)
            b = m + rng.uniform(-1, 1, 2) * (edge - 0.040)
            if split in dev_seeds:
                o = np.array([0.0230745, 0.0207909])
                if split == "dev_base" and np.linalg.norm(a - o) > 0.113:
                    continue
                if split == "dev_tip" and np.linalg.norm(a - o) < 0.310:
                    continue
                if split == "dev_goal" and 0.113 < np.linalg.norm(b - o) < 0.310:
                    continue
            if split.startswith("fixed"):
                b = np.asarray(CELL["goal_center_xy_m"])
            if split == "sector":
                # Сравнение при заданном кадре передачи, отдельное от полного поиска.
                r = np.sqrt(rng.uniform(0.186**2, 0.253**2))
                b = np.asarray(CELL["goal_center_xy_m"])
                phi = np.deg2rad(rng.uniform(-9.0, 36.0))
                a = np.array([np.cos(phi), np.sin(phi)]) * r + [0.005, 0.020]
                yaw = rng.uniform(-np.pi / 3, np.pi / 3)
            if split == "edge":
                direction = np.array(
                    [[1, 1], [1, -1], [-1, -1], [-1, 1], [-1, 0], [0, 1], [1, 0], [0, -1]]
                )[i // 2 % 8]
                if i % 2:
                    b = m + direction * (edge - 0.040)
                else:
                    a = m + direction * (edge - 0.038)
            if split in ("near", "dev_near"):
                b = a + rng.uniform(-1, 1, 2) * 0.055
                if (np.abs(b - m) <= edge - 0.040).all() and np.linalg.norm(a - b) > 0.025:
                    break
            elif np.linalg.norm(a - b) >= 0.085:
                break
        else:
            raise ValueError("Cannot sample scene")
        records.append(
            dict(
                id=f"{split}-{i:06d}",
                seed=seed,
                source="sim",
                task=CELL["task_instruction"],
                start=a.tolist(),
                goal=b.tolist(),
                yaw=yaw,
            )
        )
    return records


def hull():
    points = np.array(json.loads(CORNERS_PATH.read_bytes()))
    assert points.shape == (46, 3)
    return points


def wide_cases(split, n, begin=0):
    """Вся площадь с учётом истинных габаритов при данном угле. Включает размещение у кромки."""
    assert n > 0 and begin >= 0 and n + begin <= 1000000
    seeds = dict(
        dev_flush=58000000,
        dev_anywhere=59000000,
        train_flush=60000000,
        train_anywhere=61000000,
        test_flush=62000000,
        test_anywhere=63000000,
        demo_anywhere=66000000,
    )
    center = np.array(CELL["mat_center_xy_m"])
    half = np.array(CELL["mat_size_xy_m"]) / 2
    mark = np.array(CELL["goal_size_xy_m"]) / 2
    base = Rotation.from_quat(np.roll(REST_WXYZ, -1))
    vertices = hull()
    out = []
    for i in range(begin, n + begin):
        seed = seeds[split] + i
        rng = np.random.default_rng(seed)
        yaw = rng.uniform(-np.pi, np.pi)
        bound = np.ptp((Rotation.from_euler("z", yaw) * base).apply(vertices)[:, :2], axis=0) * 0.5
        margin = 0.0005 if split.endswith("flush") else 0.0
        direction = rng.uniform(-1, 1, 2)
        if split.endswith("flush"):
            which = i % 12
            if which < 4:
                direction = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]])[which]
            elif which in (4, 5):
                direction = np.array([(-1.0 if which == 4 else 1.0), 0.1])
            else:
                direction[0 if which < 10 else 1] = -1.0 if which % 2 else 1.0
        xy = center + direction * (half - bound - margin)
        for _ in range(10000):
            goal = center + rng.uniform(-1, 1, 2) * (half - mark)
            if np.linalg.norm(xy - goal) >= 0.085:
                break
        else:
            raise ValueError("goal sample")
        out.append(
            dict(
                id=f"{split}-{i:06d}",
                seed=seed,
                source="sim",
                task=CELL["task_instruction"],
                start=xy.tolist(),
                goal=goal.tolist(),
                yaw=yaw,
            )
        )
    return out


def reset_pose(case):
    resting = REST_WXYZ
    if "side" in case:
        from src.simv4_support import poses

        resting = poses()[case["side"]]
    r = Rotation.from_euler("z", case["yaw"]) * Rotation.from_quat(np.roll(resting, -1))
    c = r.apply(hull())
    return np.r_[
        case["start"] - (c.min(0) + c.max(0))[:2] / 2,
        TABLE - c[:, 2].min() + 0.001,
        np.roll(r.as_quat(), 1),
    ]


def vertices(poses):
    p = np.atleast_2d(poses)
    r = Rotation.from_quat(np.roll(p[:, 3:7], -1, axis=1)).as_matrix()
    return hull() @ r.transpose(0, 2, 1) + p[:, None, :3]


def labels(poses):
    v = vertices(poses)
    xy = v[:, :, :2]
    center = (xy.min(1) + xy.max(1)) * 0.5
    pts = xy - xy.mean(1, keepdims=True)
    e, axes = np.linalg.eigh(pts.transpose(0, 2, 1) @ pts)
    return center, np.arctan2(axes[:, 1, 0], axes[:, 0, 0])


if __name__ == "__main__":
    from types import SimpleNamespace
    from run_leisaac_pick_place import cube_geometry

    corners = cube_geometry(
        ROOT / "sim/workcell.usda",
        SimpleNamespace(prim_path="/Scene/cube/cube", init_state=SimpleNamespace()),
        CELL["figure_center_xyz_m"],
    )
    assert len(corners) == 46
    save(CORNERS_PATH, corners)
    bench = {}
    for k, n in [("test", 256), ("fixed_test", 128), ("edge", 48), ("near", 48), ("rtx_test", 100)]:
        rows = cases(k, n)
        bench[k] = dict(count=n, sha256=fingerprint(rows))
    save(
        EXP / "benchmark.json",
        dict(
            splits=bench,
            seeds=SEEDS,
            hz=HZ,
            scene=CELL,
            minimum_lift_m=0.020,
            min_lift_steps=6,
            settled_steps=30,
            contact_threshold_n=0.005,
            stable_linear=0.025,
            stable_angular=0.5,
            height_epsilon=0.008,
            open_rad=0.8,
            timeout_seconds=75,
            objective="overlap_and_full_separately",
        ),
    )
    print(bench)
