"""Проверка реального старта и девяти станций slots-4 по снимку STS. Без USB."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from real_ik_pilot import (
    SO101Kinematics,
    ROOT,
    PROFILE,
    JOINTS,
    HZ,
    SPEED,
    ACCEL,
    bind_motor_limits,
    action_for_sim,
    build,
    check_view_links,
    pose_check,
    insist,
    read,
    dump,
)
from real_ik_return import plan_view
from src.real_ik_health import verify_calibration
from src.simv4_wrist import stations
from src.simv4_action import scan_motion


def station_path(m, start, index, cal):
    """Реальная интерполяция с проверкой геометрии на каждом такте, фиксированная цель обзора."""
    if not 0 <= index < 9:
        raise ValueError("Номер станции")
    target = stations()[index]
    phases = [("Обзор", target, 26, 10)]
    plan = build(m, start, phases, cal)
    nominal = []
    sagged = []
    for _, command, points in plan:
        q = action_for_sim(command, PROFILE)
        check_view_links(m, q)
        # Та же проверка просадки, что у реального IK при поиске.
        qs = q + np.deg2rad([0, 4, 2.5, 0, 0, 0])
        check_view_links(m, qs)
        lower = pose_check(m, qs, 0.053, True)
        nominal.append(float(points[:, 2].min()))
        sagged.append(float(lower[:, 2].min()))
    insist(min(nominal) > 0.067, "Недостаточный зазор на маршруте обзора")
    np.testing.assert_allclose(action_for_sim(plan[-1][1], PROFILE), target, atol=1e-8, rtol=0.0)
    summary = dict(
        station=index + 1,
        steps=len(plan),
        min_mm=1000 * min(nominal),
        sagged_min_mm=1000 * min(sagged),
        goal=plan[-1][1].tolist(),
    )
    return phases, plan, summary


def evaluate(snapshot):
    from hashlib import sha256

    insist(
        snapshot["read_only"] and set(snapshot["packets"]) <= {"PING", "READ", "SYNC_READ"},
        "Требуется снимок rabbit-limits",
    )
    profile = snapshot["profile"]
    insist(tuple(snapshot["joints"]) == tuple(profile["joints"]) == JOINTS, "Порядок осей")
    fid = read("configs/hardware.local.json")["follower"]["id"]
    src = ROOT / "outputs/calibration/follower" / (fid + ".json")
    digest = sha256(src.read_bytes()).hexdigest()
    insist(
        digest
        == read("configs/sim_real_alignment.json")["real_calibrations"]["follower"][
            "calibration_sha256"
        ],
        "Изменилась калибровка",
    )
    cal = {k: SimpleNamespace(**v) for k, v in read(src).items()}
    verify_calibration(profile, cal)
    model = bind_motor_limits(SO101Kinematics(), cal)
    x = np.asarray(snapshot["actual"], float)
    enabled = np.asarray(snapshot["enabled"])
    insist(
        enabled.shape == (6,) and (np.all(enabled == 1) or np.all(enabled == 0)),
        "Частичное удержание",
    )
    # Цель, оставшаяся в регистре без удержания, может относиться к другому положению.
    held = bool(np.all(enabled == 1))
    initial = np.asarray(snapshot["goal"], float) if held else x.copy()
    phases, plan = plan_view(model, initial, x, cal)
    u = plan[-1][1] if plan else initial
    result = dict(
        mode="geometry_only",
        commands_sent=0,
        held=held,
        calibration_sha256=digest,
        initial=initial.tolist(),
        view_steps=len(plan),
        view_phases=[r[0] for r in phases],
        view_min_edge_mm=1000 * min(float(p[2:, 2].min()) for _, _, p in plan) if plan else None,
    )
    sequence = [action_for_sim(u, PROFILE)]
    summary = []
    for i in range(9):
        _, p, row = station_path(model, u, i, cal)
        sequence.extend(action_for_sim(v, PROFILE) for _, v, _ in p)
        summary.append(row)
        u = p[-1][1]
    seq = np.rad2deg(np.asarray(sequence))
    v_max = np.max(np.abs(np.diff(seq, axis=0)), axis=0) * HZ
    a_max = np.max(np.abs(np.diff(seq, n=2, axis=0)), axis=0) * HZ**2
    insist(np.all(v_max <= SPEED + 1.0e-5) and np.all(a_max <= ACCEL + 1.0e-5), "Стык станций")
    sim, _ = scan_motion(stations())
    result.update(
        stations=summary,
        scan_steps=len(seq) - 1,
        scan_seconds=(len(seq) - 1) / HZ,
        hz=HZ,
        scan_min_mm=min(r["min_mm"] for r in summary),
        scan_sagged_min_mm=min(r["sagged_min_mm"] for r in summary),
        max_velocity_deg_s=v_max.tolist(),
        max_acceleration_deg_s2=a_max.tolist(),
        sim_max_velocity_deg_s=(
            np.max(abs(np.rad2deg(np.diff(sim, axis=0))), axis=0) * HZ
        ).tolist(),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    args = p.parse_args()
    src = args.snapshot.resolve()
    report = evaluate(json.loads(src.read_bytes()))
    out = src.parent / "slots-route.json"
    if out == src:
        raise ValueError("Проверка не может менять снимок")
    dump(out, report)
    print("Только расчёт ·", out)
    print(
        "В обзор",
        report["view_steps"],
        "тактов · обход",
        report["scan_steps"],
        "тактов ·",
        round(report["scan_seconds"], 1),
        "с без задержек детектора",
    )
    print(
        "Минимальный зазор на обходе, мм",
        round(report["scan_min_mm"], 1),
        "с просадкой",
        round(report["scan_sagged_min_mm"], 1),
    )


if __name__ == "__main__":
    main()
