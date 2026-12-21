"""Проверка гипотез о нулях осей без снятия ограничений USD. Нужен USD Python."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fit_so101_drives import CACHE, DEST, REF, ROOT, dump, paired, read, spacing
from report_wrist_fit import DATA, SO101Kinematics, square_test, table_test


def closing(model, folder):
    result = []
    for run in read(folder / "run.json")["runs"]:
        frames = (folder / run["id"] / "trajectory.jsonl").read_bytes().splitlines()
        entry = dict(id=run["id"], first_gap_le10mm=None)
        for step, raw in enumerate(frames[run["handoff"] : run["handoff"] + 60]):
            row = json.loads(raw)
            links = model.forward(row["q_rad"])
            p, q = links["gripper"] @ model.fixed_tip, links["jaw"] @ model.jaw_tip
            gap = np.linalg.norm(p - q) * 1000
            if gap <= 10:
                delta = ((p[:3] + q[:3]) / 2 - row["center_m"]) * 1000
                entry.update(
                    first_gap_le10mm=step,
                    gap_mm=float(gap),
                    delta_mm=delta.tolist(),
                    horizontal_mm=float(np.linalg.norm(delta[:2])),
                )
                break
        result.append(entry)
    return result


def main(replay, rollouts):
    model = SO101Kinematics()
    source = dict(np.load(CACHE / "motion.npz"))
    base = read(DEST / "soft.json")
    cfg = read(ROOT / "configs/sim_workcell.json")
    data = pq.read_table(DATA / "data", columns=["observation.state", "action", "episode_index"])
    limits = np.rad2deg(model.limits[:5])
    np.testing.assert_allclose(model.limits, read(REF / "run.json")["limits_rad"])
    frames = np.arange(source["state"].shape[1])
    all_frames = frames[None, :] < source["count"][:, None]
    train = source["state"][all_frames & (source["split"][:, None] == "train")]
    lo, hi = np.percentile(train[:, :5], [0.1, 99.9], axis=0)
    lower, upper = limits[:, 0] - lo, limits[:, 1] - hi
    assert np.all(lower <= upper)
    closest = np.clip(base["sim_zero_deg"], lower, upper)
    setups = {
        "".join(map(str, mask)): dict(
            base, sim_zero_deg=np.where([0, *mask, 0], closest, base["sim_zero_deg"]).tolist()
        )
        for mask in itertools.product([0, 1], repeat=3)
    }
    square = square_test(model, data, cfg, setups)
    result = dict(
        train_p001=lo.tolist(),
        train_p999=hi.tolist(),
        limits=limits.tolist(),
        outside={},
        offsets={},
        replay=replay.name if replay else None,
    )
    for part in ("train", "val", "test"):
        valid = all_frames & (source["split"][:, None] == part) & (frames[None, :] >= 30)
        by_type = {}
        for key in ("state", "action"):
            v = source[key][valid][:, :5] + base["sim_zero_deg"]
            excess = np.abs(v - np.clip(v, limits[:, 0], limits[:, 1]))
            by_type[key] = dict(
                total=len(v),
                clipped=(excess > 0).sum(0).tolist(),
                clipped_any=int((excess.max(1) > 0).sum()),
                mean_excess_deg=excess.mean(0).tolist(),
                max_excess_deg=excess.max(0).tolist(),
            )
        result["outside"][part] = by_type
    for key, setup in setups.items():
        c = table_test(model, data, setup, cfg["table_surface_z_m"])
        pixel = np.concatenate([e[key]["corner_error_px"] for e in square.values()])
        stats = dict(
            zero=setup["sim_zero_deg"],
            below_5mm=c["below_5mm"],
            events=c["events"],
            z_min_mm=c["min_mm"],
            goal_median_px=float(np.median(pixel)),
        )
        if replay and (replay / (key + ".npz")).exists():
            assert read(replay / "grid.json")[key]["zero"] == stats["zero"]
            pred, real, _, valid = paired(source, replay / (key + ".npz"), "val")
            diff = pred - real
            err = np.abs(diff[valid])
            stats.update(
                val_arm=float(err[:, :5].mean()),
                val_jaw=float(err[:, 5].mean()),
                val_vel=float(30 * np.abs(spacing(diff, valid, 1)[:, :5]).mean()),
            )
        result["offsets"][key] = stats
        print(key, stats)
    dump(DEST / "alignment.json", result)
    if replay:
        measured = [k for k, row in result["offsets"].items() if "val_arm" in row]
        assert len(measured) == 4
        best = min(measured, key=lambda k: result["offsets"][k]["val_arm"])
        dump(DEST / "offset.json", setups[best])
    if rollouts:
        assert read(rollouts / "run.json")["setup"] == read(DEST / "offset.json")
        dump(
            DEST / "closing.json",
            dict(run=rollouts.name, first_frames=60, episodes=closing(model, rollouts)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--rollouts", type=Path)
    args = parser.parse_args()
    main(args.replay, args.rollouts)
