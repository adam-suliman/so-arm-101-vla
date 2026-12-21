"""Сопоставить журнал трёх проб в симуляторе и реальные демонстрации без подключения оборудования."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rabbit_sim import action_for_sim, state_for_policy, limited_target

RUN = ROOT / "outputs/sim/vla-cu96h0fx"
DATA = ROOT / "datasets/flora-rabbit-real-v2"
SPLIT = (
    ROOT
    / "outputs/h200-preserved-outputs/data/training-splits/baseline/meta/train_validation_split.json"
)
DEST = ROOT / "experiments/rabbit-vla-audit-v1"
FK = ROOT / "outputs/sim/vla-probe-spceqkm2/kin.npz"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lower_finger(img):
    # Левая граница светлой области, связанной с точкой (466, 360) на неподвижном пальце.
    mask = (img[250:400, 325:510].min(axis=2) > 128).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask)
    idx = labels[110, 141]
    if not idx:
        raise ValueError("Палец отсутствует в ожидаемой точке")
    y, x = np.where(labels == idx)
    left = x.min()
    return [int(left + 325), int(round(np.median(y[x < left + 4]))) + 250]


def compare_wrist(s, ep, frames):
    directory = ROOT / "datasets/rabbit-search-v1"
    simulation, real = [], []
    for path in sorted(RUN.glob("episode-*")):
        rgb = np.memmap(path / "wrist.rgb", mode="r", dtype=np.uint8).reshape(-1, 480, 640, 3)[0]
        with (path / "trajectory.jsonl").open("rb") as f:
            opening = json.loads(f.readline())["state"][5]
        simulation.append(dict(episode=path.name, opening=opening, pixel=lower_finger(rgb)))
    with (directory / "manifest.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["pool"] == "background"
                and row["split"] == "train"
                and row["dataset"] == DATA.name
            ):
                (index,) = np.flatnonzero(
                    (ep == int(row["episode_index"])) & (frames == int(row["frame_index"]))
                )
                real.append(dict(file=row["file"], opening=float(s[index, 5])))
    nearest = sorted(real, key=lambda r: abs(r["opening"] - simulation[0]["opening"]))[:10]
    for r in nearest:
        r["pixel"] = lower_finger(cv2.imread(str(directory / "images" / r["file"])))

    def median(items):
        return np.median([e["pixel"] for e in items], axis=0)

    return dict(
        real=nearest, sim=simulation, delta_px=(median(simulation) - median(nearest)).tolist()
    )


def check_calibration(path, arrays, order):
    cfg = read(ROOT / "configs/sim_real_alignment.json")["real_calibrations"]
    summary = {"archive_sha256": digest(path)}
    with ZipFile(path) as z:
        for arm, key in [("follower", "robots/so_follower"), ("leader", "teleoperators/so_leader")]:
            name = "sylvanian_" + arm + "_arm.json"
            data = z.read(key + "/" + name)
            doc = json.loads(data)
            local = ROOT / "outputs/calibration" / arm / name
            assert data == local.read_bytes() and digest(local) == cfg[arm]["calibration_sha256"]
            assert doc == cfg[arm]["motors"]
            bounds = np.array([[doc[n]["range_min"], doc[n]["range_max"]] for n in order])
            # Проверка сетки углов и процентов. Совпадение сетки само по себе не определяет абсолютный ноль.
            values = arrays[arm].copy()
            values[:, :5] = values[:, :5] * 4095 / 360 + bounds.mean(axis=1)[:5]
            values[:, 5] = values[:, 5] * np.ptp(bounds[5]) / 100 + bounds[5, 0]
            err = np.abs(values - np.rint(values))
            summary[arm] = dict(
                sha256=digest(local),
                identical=True,
                span_deg=(np.ptp(bounds, axis=1) * 360 / 4095).tolist(),
                frames=len(values),
                matching_frames=int((err.max(axis=1) < 0.002).sum()),
                max_error_ticks=float(err.max()),
            )
    return summary


def check_processors(a, s):
    model = ROOT / "models/real-baseline-step-007500/pretrained_model"
    errors = {}
    for path in sorted(model.glob("*normalizer*.safetensors")):
        data = path.read_bytes()
        n = int.from_bytes(data[:8], "little")
        keys = json.loads(data[8 : 8 + n])
        diff = {}
        for key, values in (("action", a), ("observation.state", s)):
            for stat in ("mean", "std"):
                name = f"{key}.{stat}"
                tensor = keys[name]
                assert tensor["dtype"] == "F32" and tensor["shape"] == [6]
                start, end = tensor["data_offsets"]
                saved = np.frombuffer(data[8 + n + start : 8 + n + end], dtype="<f4")
                diff[name] = float(np.abs(saved - getattr(values, stat)(axis=0)).max())
        assert max(diff.values()) < 0.001
        errors[path.name] = diff
    assert len(errors) == 2
    return errors


def tcp(q, kin):
    matrix = kin["base"].copy()
    for i, (angle, axis, before, after) in enumerate(
        zip(q, kin["axes"], kin["before"], kin["after"])
    ):
        tr = np.eye(4)
        tr[:3, :3] = cv2.Rodrigues(angle * axis)[0]
        matrix = matrix @ before @ tr @ after
        if i == 4:
            fixed = matrix @ kin["fixed"]
    moving = matrix @ kin["jaw"]
    return (fixed[:3] + moving[:3]) / 2, np.linalg.norm(fixed[:3] - moving[:3])


def closure(command):
    for i in range(30, len(command) - 30):
        if (
            command[i, 5] <= 5
            and np.max(command[i - 30 : i, 5]) >= 20
            and np.median(command[i : i + 15, 5]) <= 5
        ):
            return i
    return None


def rms_d2(positions):
    return float(np.mean(np.diff(positions[:, :5], n=2, axis=0) ** 2) ** 0.5)


def stats(a):
    return {
        k: float(v)
        for k, v in zip(
            ("p10", "median", "p90", "p95", "max", "mean"),
            [*np.percentile(a, [10, 50, 90, 95, 100]), np.mean(a)],
        )
    }


def around_close(state, command, i, opts, kin, z):
    q = np.array([action_for_sim(x, opts) for x in state[i - 15 : i + 45]])
    heights = np.array([1000 * (tcp(v, kin)[0][2] - z) for v in q])
    return dict(
        frame=i,
        height_mm=float(heights[15]),
        lowest_mm=float(np.min(heights[10:27])),
        measured_opening_after=float(np.median(state[i + 7 : i + 22, 5])),
        state_d2=rms_d2(state[i - 15 : i + 45]),
        command_d2=rms_d2(command[i - 15 : i + 45]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    assert digest(FK) == "2bf05b7a24495bc44a292c4506212927f93f6dc526fc1aa3ae516d05d32abfc9"
    with np.load(FK) as fk:
        kin = dict(fk)
    meta = read(RUN / "run.json")
    z = meta["scene"]["table_surface_z_m"]
    setup = meta["setup"]
    info = read(DATA / "meta/info.json")
    assert info["fps"] == 30 and meta["config"]["policy"]["control_hz"] == 30
    data = pq.read_table(
        DATA / "data", columns=["episode_index", "frame_index", "action", "observation.state"]
    )
    names = [j + ".pos" for j in meta["joint_names"]]
    for key in ("action", "observation.state"):
        assert info["features"][key]["names"] == names
    a, s = (np.stack(data[k].to_pylist()).astype(float) for k in ("action", "observation.state"))
    ep = np.asarray(data["episode_index"])
    result = {
        "kinematics_sha256": digest(FK),
        "run_sha256": digest(RUN / "run.json"),
        "calibration": check_calibration(
            args.calibration, dict(follower=s, leader=a), meta["joint_names"]
        ),
    }
    mask = np.isin(ep, read(SPLIT)["train_episode_indices"])
    result["processor_errors"] = check_processors(a[mask], s[mask])
    result["camera"] = compare_wrist(s, ep, data["frame_index"].to_numpy())
    demonstrations = []
    for n in read(SPLIT)["train_episode_indices"]:
        inds = ep == n
        assert np.array_equal(data["frame_index"].to_numpy()[inds], np.arange(inds.sum()))
        k = closure(a[inds])
        if k is not None:
            demonstrations.append(
                dict(episode=n, **around_close(s[inds], a[inds], k, setup, kin, z))
            )
    result["real"] = demonstrations
    result["real_stats"] = {
        k: stats([r[k] for r in demonstrations])
        for k in demonstrations[0]
        if k not in ("episode", "frame")
    }
    result["sim"] = []
    boundaries, interior, changes, grip, effects = [], [], [], [], []
    for trial in meta["runs"]:
        folder = RUN / trial["id"]
        rows = [json.loads(x) for x in (folder / "trajectory.jsonl").read_bytes().splitlines()]
        log = read(folder / "inference.json")
        hand = trial["handoff"]
        positions = np.array([r["q_rad"] for r in rows])
        states = np.array([r["state"] for r in rows])
        targets = np.array([r["target_rad"] for r in rows])
        actual = np.array([state_for_policy(t, setup) for t in targets])
        raw = np.array([r["raw_action"] for r in rows[hand:]])
        chunk = np.array([r["actions"] for r in log])
        assert np.array_equal(raw, chunk[:, :10].reshape(-1, 6))
        for j, r in enumerate(rows[hand:]):
            output, clipped, limited = limited_target(
                raw[j], targets[hand + j - 1], meta["limits_rad"], setup
            )
            assert (
                np.allclose(targets[hand + j], output)
                and clipped == r["clipped"]
                and limited == r["limited"]
            )
        k = closure(np.vstack([actual[:hand], raw]))
        assert hand < k < hand + 60
        meas = around_close(states, np.vstack([actual[:hand], raw]), k, setup, kin, z)
        k_limited = closure(actual)
        metric = around_close(states, actual, k_limited, setup, kin, z)
        maxdelta = np.abs(np.diff(raw[:, :5], axis=0)).max(axis=1)
        edge = np.arange(1, len(raw)) % 10 == 0
        boundaries.extend(maxdelta[edge])
        interior.extend(maxdelta[~edge])
        changes.extend(np.abs(chunk[1:, 0, :5] - chunk[:-1, 10, :5]).max(axis=1))
        grip.extend(np.abs(np.diff(raw[:, 5]))[edge])
        true_step = np.abs(np.diff(states[hand:, :5], axis=0)).max(axis=1)
        effects.extend(true_step[:590].reshape(-1, 10))
        points = [tcp(q, kin) for q in positions[hand : hand + 80]]
        touch = next(i for i, (p, w) in enumerate(points) if w <= 0.01)
        offset = 1000 * (points[touch][0] - rows[hand + touch]["center_m"])
        h = np.array([tcp(q, kin)[0][2] - z for q in positions[hand : hand + 60]]) * 1000
        open_pct = states[hand : hand + 60, 5]
        out = dict(
            id=trial["id"],
            handoff=hand,
            detected=rows[hand]["boxes"][0][4],
            raw_close=meas,
            applied_close=metric,
            first_10mm_gap_s=touch / 30,
            offset_mm=offset.tolist(),
            min_height_first_2s_mm=float(h.min()),
            opening_at_min_pct=float(open_pct[np.argmin(h)]),
            trajectory_rms_d2=dict(
                search=rms_d2(states[:hand]),
                policy=rms_d2(states[hand:]),
                model=rms_d2(raw),
                target=rms_d2(actual[hand:]),
            ),
            clipped=trial["clipped_steps"],
            limited=trial["limited_steps"],
            scan_duration=hand / 30,
            wall_seconds=trial["wall_s"],
        )
        result["sim"].append(out)
    result["jumps"] = dict(
        boundary=stats(boundaries),
        within=stats(interior),
        same_time_different_plans=stats(changes),
        grip_boundary=stats(grip),
        observed_mean_by_phase=np.mean(effects, axis=0).tolist(),
    )
    (DEST / "audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print("events", len(demonstrations), "RMS", result["real_stats"]["state_d2"]["median"])
    for r in result["sim"]:
        print(r["id"], r["raw_close"], r["applied_close"]["height_mm"], r["trajectory_rms_d2"])
    print(result["jumps"])


if __name__ == "__main__":
    main()
