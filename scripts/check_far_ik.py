"""Проверка наклонного захода по сохранённым кадрам. Нет доступа к камере или шине."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from real_ik_pilot import (
    PROFILE,
    IK,
    OUT,
    JOINTS,
    TABLE,
    SO101Kinematics,
    read,
    dump,
    insist,
    action_for_sim,
    state_for_policy,
    build,
    edges,
    miss_phases,
    waypoints,
)


def fixed_wrist(model, seed, point, angle, height, wrist_deg=89.0):
    unit = np.array([np.cos(angle), np.sin(angle)])

    def joints(x):
        return np.r_[x[:3], np.deg2rad(wrist_deg), x[3], IK["assist"]["plan_rad"]]

    def error(x):
        q = joints(x)
        f = model.forward(q)
        gap = (f["jaw"] @ model.jaw_tip - f["gripper"] @ model.fixed_tip)[:2]
        return np.r_[
            model.tcp(q) - np.r_[point, TABLE + height], gap[0] * unit[1] - gap[1] * unit[0]
        ]

    ix = [0, 1, 2, 4]
    low, high = model.limits[ix, :].T
    result = least_squares(error, seed[ix], bounds=(low, high), gtol=1.0e-11)
    insist(
        result.success and np.linalg.norm(result.fun) < 0.0001,
        "Нет точного решения наклонного подхода",
    )
    q = joints(result.x)
    p = edges(model, q)
    insist((p[3, :2] - p[0, :2]) @ unit > 0, "Переворот пальцев")
    return q


def check(model, cal, meta, obs, initial):
    xy = np.array(obs["xy"])
    axis = np.array([np.cos(obs["angle"]), np.sin(obs["angle"])])
    params = IK["assist"]
    point = xy + np.array(IK["pickup_offset_mm"]) * 0.001 + params["cross_mm"] * 0.001 * axis
    start = action_for_sim(initial, PROFILE)
    baseline = "solved"
    try:
        waypoints(
            model,
            start,
            dict(obs, xy=xy + np.array(IK["pickup_offset_mm"]) * 0.001),
            TABLE,
            np.asarray(IK["drop_mm"]) * 0.001,
            params,
        )
    except ValueError as err:
        baseline = str(err)
    above = fixed_wrist(model, start, point, obs["angle"], 0.078)
    pre = fixed_wrist(model, above, point, obs["angle"], 0.039)
    low = fixed_wrist(model, pre, point, obs["angle"], 0.029)
    opened = 0.55
    closed = params["close_rad"]

    def jaw(q, v):
        return np.r_[q[:5], v]

    phases = [
        ("align", jaw(above, opened), 92, 10),
        ("pregrasp", jaw(pre, opened), 90, 10),
        ("descend", jaw(low, opened), 55, 12),
        ("close", jaw(low, closed), 65, 11),
        ("lift", jaw(above, closed), 136, 10),
    ]
    # Укладка в ту же цель из проверенной траектории, контроль конфигурации до расчёта.
    insist(
        meta["config"] == IK and tuple(meta["joints"]) == JOINTS and meta["stage"] == "pick",
        "Не совпадает конфигурация укладки",
    )
    dest = dict(meta["endpoints"])
    for name, t, h in [
        ("transfer", 164, 9),
        ("lower", 40, 8),
        ("release", 28, 12),
        ("retreat", 99, 30),
    ]:
        phases.append((name, action_for_sim(dest[name], PROFILE), t, h))
    plan = build(model, initial, phases, cal)
    recovery = build(model, state_for_policy(phases[3][1], PROFILE), miss_phases(phases), cal)
    p = edges(model, jaw(low, opened))
    lo, hi = (p[[0, 3], :2] - xy) @ axis
    tilt = [
        np.rad2deg(np.arccos(np.clip(model.forward(q)["gripper"][2, 2], -1, 1)))
        for q in (above, low)
    ]
    return dict(
        xy_mm=(1000 * xy).round(2).tolist(),
        vertical=baseline,
        approach_tilt_deg=np.round(tilt, 2).tolist(),
        steps=len(plan),
        empty_recovery_steps=len(recovery),
        min_edge_z_mm=round(float(min(p[2:, 2].min() for _, u, p in plan) * 1000), 2),
        max_edge_x_mm=round(float(max(p[2:, 0].max() for _, u, p in plan) * 1000), 2),
        min_nominal_margin_mm=round(float(min(hi, -lo) * 1000 - obs["size_mm"][0] / 2), 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    cfg = read("configs/hardware.local.json")["follower"]
    cal = {
        k: SimpleNamespace(**v)
        for k, v in read("outputs/calibration/follower/" + cfg["id"] + ".json").items()
    }
    model = SO101Kinematics()
    meta = read(OUT / "pick-nk9kl_i6" / "plan.json")
    report = []
    for source in args.sources:
        prev = None
        for e in (json.loads(line) for line in (source / "events.jsonl").read_bytes().splitlines()):
            if e["event"] == "end":
                prev = e["run"]
            if e["event"] != "seen" or e["obs"] is None:
                continue
            initial = (
                read(OUT / prev / "done.json")["goal"]
                if prev
                else read(source / "series.json")["start"]
            )
            result = check(model, cal, meta, e["obs"], np.asarray(initial))
            print(source.name, e["trial"], result, flush=True)
            report.append(dict(series=source.name, trial=e["trial"], **result))
    dump(
        args.output,
        dict(
            schema=1,
            offline_only=True,
            release_reference="pick-nk9kl_i6",
            wrist_deg=89,
            grasp_height_mm=29,
            opening_rad=0.55,
            results=report,
        ),
    )


if __name__ == "__main__":
    main()
