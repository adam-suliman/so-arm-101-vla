"""Диагностика только в LeIsaac. Воспроизводим одну и ту же запись команд с одним изменением за раз."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/sim/vla-cu96h0fx"
DEST = ROOT / "experiments/rabbit-vla-audit-v1"
STEPS = 120


def read(path):
    return json.loads(path.read_bytes())


def replay(env, manifest, corners, policy=None):
    import numpy as np
    import torch
    from so101_sim_task import Episode
    from so101_kinematics import SO101Kinematics
    from so101_vla_task import reset_for_search, measure, dump, wrist_rgb
    from src.rabbit_sim import limited_target, state_for_policy

    setup, scene = manifest["setup"], manifest["scene"]
    kin = SO101Kinematics()
    calibration = read(ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json")["gripper"]
    # Возможный полный механический ход по диапазону кодов, при сохранении нижней границы USD.
    span = (calibration["range_max"] - calibration["range_min"]) * 360 / 4095
    variants = ("original", "arm_ema_030", "gripper_span", "elbow_zero_0")
    if policy is not None:
        variants = ("original", "arm_ema_030", "gripper_span", "repeat_seed")
    results = []
    DEST.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        for index, trial in enumerate(manifest["runs"]):
            trajectory = (SOURCE / trial["id"] / "trajectory.jsonl").read_bytes().splitlines()
            rows = [json.loads(line) for line in trajectory]
            k = trial["handoff"]
            expected = rows[k : k + STEPS]
            assert len(expected) == STEPS
            for mode in variants:
                mapping = dict(setup)
                if mode == "gripper_span":
                    mapping["gripper_deg"] = [-10, -10 + span]
                if mode == "elbow_zero_0":
                    mapping["sim_zero_deg"] = [0] * 5
                ep = Episode(env, DEST, scene["task_instruction"])
                reset_for_search(ep, scene, setup, index)
                for row in rows[:k]:
                    ep.step(row["target_rad"], record=False)
                prev = np.array(rows[k - 1]["target_rad"])
                last_limited = prev.copy()
                series, queries = [], []
                for j, row in enumerate(expected):
                    q = ep.state()
                    target = np.array(row["target_rad"])
                    if policy is not None:
                        if j % 10 == 0:
                            msg = {"state": state_for_policy(q, mapping).tolist()}
                            if j == 0 or mode == "repeat_seed":
                                msg["seed"] = trial["seed"]
                            reply = policy.infer(wrist_rgb(env), **msg)
                            queries.append(dict(j=j, **msg, **reply))
                        raw = queries[-1]["actions"][j % 10]
                        target = limited_target(raw, last_limited, kin.limits, mapping)[0]
                        last_limited = target.copy()
                    if mode == "arm_ema_030":
                        target[:5] = 0.3 * target[:5] + 0.7 * prev[:5]
                    elif policy is None and mode != "original":
                        target = limited_target(row["raw_action"], prev, kin.limits, mapping)[0]
                    world = measure(env, corners, scene)
                    links = kin.forward(q)
                    a = (links["gripper"] @ kin.fixed_tip)[:3]
                    b = (links["jaw"] @ kin.jaw_tip)[:3]
                    tcp = (a + b) / 2
                    series.append(
                        dict(
                            q_deg=np.rad2deg(q).tolist(),
                            target_deg=np.rad2deg(target).tolist(),
                            gap_mm=float(np.linalg.norm(a - b) * 1000),
                            delta_mm=((tcp - world["center_m"]) * 1000).tolist(),
                            **world,
                        )
                    )
                    ep.step(target, record=False)
                    prev = target
                a = np.array([r["q_deg"] for r in series])
                ref = np.rad2deg([r["q_rad"] for r in expected])
                jerk = np.diff(a[:, :5], n=2, axis=0)
                ix = next((i for i, r in enumerate(series) if r["gap_mm"] <= 10), None)
                bottom = max(r["bottom_mm"] for r in series)
                result = dict(
                    episode=trial["id"],
                    mode=mode,
                    n=STEPS,
                    max_abs_diff_deg=float(np.abs(a - ref).max()),
                    init_error_deg=float(np.abs(a[0] - ref[0]).max()),
                    arm_rms_d2_deg=float(np.mean(jerk**2) ** 0.5),
                    arm_p95_d2_deg=float(np.percentile(np.abs(jerk).max(axis=1), 95)),
                    peak_bottom_mm=bottom,
                    lifted=bottom > 10,
                    closing_index=ix,
                    closing_offset_mm=series[ix]["delta_mm"] if ix is not None else None,
                    initial_center=series[0]["center_m"],
                )
                if queries:
                    result["policy_calls"] = len(queries)
                    result["initial_rgb_sha256"] = queries[0]["rgb_sha256"]
                    result["initial_command"] = queries[0]["actions"][0]
                    dump(out_dir / (trial["id"] + "-" + mode + "-policy.json"), queries)
                print("REPLAY", json.dumps(result), flush=True)
                results.append(result)
                dump(out_dir / (trial["id"] + "-" + mode + ".json"), series)
                dump(DEST / ("closed_loop.json" if policy is not None else "replay.json"), results)


if __name__ == "__main__":
    import tempfile

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--closed-loop", action="store_true")
    options = parser.parse_args()
    from run_leisaac_pick_place import TASK_ID, make_env_config

    os.environ["LEISAAC_ASSETS_ROOT"] = (ROOT / "sim/vendor/leisaac/assets").as_posix()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device="cuda:0",
        rendering_mode="performance",
        multi_gpu=False,
        width=640,
        height=480,
        kit_args="--/app/vulkan=false",
    ).app
    try:
        import gymnasium as gym
        from so101_vla_task import add_wrist

        out_dir = Path(tempfile.mkdtemp(prefix="vla-audit-", dir=ROOT / "outputs/sim"))
        print("REPLAY_OUTPUT", out_dir, flush=True)
        manifest = read(SOURCE / "run.json")
        args = Namespace(
            scene=ROOT / "sim/workcell.usda",
            robot=ROOT / "sim/robot.usda",
            seed=42,
            device="cuda:0",
            task="vla",
            rendering_mode="performance",
        )
        cfg, corners = make_env_config(args, manifest["scene"])
        add_wrist(cfg, manifest["setup"])
        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            if options.closed_loop:
                from so101_vla_task import LocalModel

                policy = LocalModel("policy", out_dir)
                try:
                    assert policy.ready() == manifest["model_sha256"]["policy"]
                    replay(env, manifest, corners, policy)
                finally:
                    policy.close()
            else:
                replay(env, manifest, corners)
        finally:
            env.close()
    finally:
        app.close()
