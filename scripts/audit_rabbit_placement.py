"""Повторить команды по сохранённому RGB и входам управления, проверить исходы без привода."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from prepare_rabbit_rollouts import read, starts
from so101_kinematics import ROOT, SO101Kinematics

sys.path.insert(0, str(ROOT))
from src.rabbit_placement import estimate, trajectory, waypoints
from src.rabbit_sim import MotionPlan, stations, state_for_policy


def replay(model, episode, setup, scene, limits, trace, h, query):
    """Восстановить управление после подтверждения. Позиция тела и обзорная камера не нужны."""
    frame = trace[h]
    rgb = np.memmap(episode / "wrist.rgb", dtype=np.uint8, mode="r").reshape(-1, 480, 640, 3)[h]
    assert sha256(rgb).hexdigest() == frame["yolo_rgb_sha256"] == query["rgb_sha256"]
    assert query["frame"] == h and frame["phase"] == "policy"
    q = frame["q_rad"]
    np.testing.assert_allclose(state_for_policy(q, setup), query["state"])
    box = max(frame["boxes"], key=lambda b: b[4])
    table, goal = scene["table_surface_z_m"], scene["goal_center_xy_m"]
    params, motion = setup["assist"], setup["motion"]
    n = params["vla_steps"]
    start = stations(setup)[frame["station"]]
    block = MotionPlan(setup, limits, start).block(query["actions"], n)
    predicted = [("policy", c[0]) for c in block]
    info = dict(station=frame["station"] + 1, vla_ms=round(query["ms"], 2))
    try:
        pose = estimate(model, q, rgb, box, setup["wrist"], table)
        phases = waypoints(model, block[-1][0], pose, table, goal, params)
    except ValueError as exc:
        info["planner_error"] = str(exc)
    else:
        generated = list(
            trajectory(block[-1][0], phases, motion["speed_deg"], motion["acceleration_deg"])
        )
        predicted.extend(generated)
        info["completed"] = len(predicted) <= setup["policy_steps"]
        predicted = predicted[: setup["policy_steps"]]
    assert [name for name, _ in predicted] == [t["phase"] for t in trace[h:]]
    replayed = np.stack([c for _, c in predicted])
    saved = np.asarray([t["target_rad"] for t in trace[h:]])
    np.testing.assert_allclose(replayed, saved, atol=1e-5, rtol=0)
    assert ((saved >= limits[:, 0]) & (saved <= limits[:, 1])).all()
    path = np.rad2deg(np.vstack([start, start, saved]))
    assert (np.abs(np.diff(path, axis=0)) <= np.asarray(motion["speed_deg"]) + 1e-7).all()
    # Проверяем отдельно стык планировщиков и участки с нулевой начальной скоростью.
    dd = np.abs(np.diff(path, n=2, axis=0))
    accel = np.asarray(motion["acceleration_deg"])
    over = np.where((dd > accel + 1e-7).any(axis=1))[0].tolist()
    assert all(i == n for i in over)
    info["junction_accel_excess_deg_per_tick2"] = (
        round(float(max(0, np.max(dd[n] - accel))), 5) if over else 0.0
    )
    info["replayed_steps"] = len(predicted)
    info["max_command_error_rad"] = float(np.max(abs(replayed - saved)))
    return info


def audit_episode(model, run, manifest, result):
    ep = run / result["id"]
    rows = [json.loads(line) for line in (ep / "trajectory.jsonl").read_bytes().splitlines()]
    assert len(rows) == result["frames"] and result == read(ep / "result.json")
    cfg, scene = manifest["setup"], manifest["scene"]
    h = result["handoff"]
    detail = {}
    if h is not None:
        (query,) = read(ep / "inference.json")
        detail = replay(model, ep, cfg, scene, np.array(manifest["limits_rad"]), rows, h, query)
    final = result["final"]
    corr = result["correction"]
    if detail.get("completed"):
        tail = rows[-cfg["stable_placement_steps"] :]
        observations = tail + [final]
        above = model.tcp(tail[-1]["q_rad"])[2] - scene["table_surface_z_m"]
        released = (
            all(t["phase"] == "retreat" and t["q_rad"][5] > 0.8 for t in tail) and above > 0.055
        )
        lifted = max(t["bottom_mm"] for t in rows if t["phase"] in ("lift", "transfer")) > 10
        settled = all(t["resting"] for t in observations)
        inside = all(t["placed"] for t in observations)
        intersection = min(t["overlap_mm2"] for t in observations) > 1e-6
        assert corr["transport_lift"] == lifted and corr["released"] == released
        assert corr["strict"] == (released and lifted and inside)
        assert (
            result["success"]
            == corr["intersection"]
            == (released and lifted and settled and intersection)
        )
        detail["withdraw_height_mm"] = round(float(above * 1000), 1)
        detail["min_overlap_mm2"] = round(min(t["overlap_mm2"] for t in observations), 2)
    else:
        assert not result["success"]
        assert detail.get("planner_error") == corr.get("error")
    return dict(
        id=result["id"],
        outcome=result["outcome"],
        wall_s=result["wall_s"],
        duration_s=round(result["duration_s"], 2),
        handoff_frame=h,
        initial_xy_mm=[round(x * 1000, 1) for x in result["initial"][:2]],
        peak_mm=result["max_bottom_mm"],
        final_distance_mm=final["distance_mm"],
        final_overlap_mm2=round(final["overlap_mm2"], 2),
        **detail,
    )


def audit(run):
    manifest = read(run / "run.json")
    cfg = manifest["setup"]
    sample = cfg["sampling"]
    count, seed = sample["angular_strata"], sample["seed"]
    assert len(manifest["runs"]) == count
    assert starts(seed, count, manifest["scene"]) == (cfg["reset_xy_yaw"], sample)
    assert cfg["policy_bundle"]["sha256"] == manifest["model_sha256"]["policy"]
    assert cfg["assist"]["vla_steps"] == manifest["config"]["policy"]["actions_per_replan"]
    model = SO101Kinematics()
    episodes = []
    for i, result in enumerate(manifest["runs"]):
        assert result["seed"] == seed + i and result["reset"] == cfg["reset_xy_yaw"][i]
        episodes.append(audit_episode(model, run, manifest, result))
    outcomes = Counter(r["outcome"] for r in episodes)
    return dict(
        schema=1,
        source=run.relative_to(ROOT).as_posix(),
        seed=seed,
        models=manifest["model_sha256"],
        outcomes=outcomes,
        attempts=count,
        intersection=outcomes["overlap"] + outcomes["placed"],
        fully_inside=outcomes["placed"],
        episodes=episodes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.run.resolve())
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}))
