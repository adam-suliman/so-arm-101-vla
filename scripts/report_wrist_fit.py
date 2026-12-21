"""Локальные проверки камеры, поз и трёх записанных запусков. Работа без оборудования."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from audit_vla_trajectory import DATA, RUN, closure, lower_finger, read, rms_d2
from fit_wrist_camera import CHECK, DEST, ROOT, GL_TO_CV
from so101_kinematics import SO101Kinematics
from src.rabbit_sim import action_for_sim


def fingers():
    stage = Usd.Stage.Open(str(ROOT / "sim/so101_pick_place.usda"))
    cache = UsdGeom.XformCache()
    result = {}
    for link, name in [("gripper", "wrist_roll_follower_so101_v1"), ("jaw", "moving_jaw_so101_v1")]:
        parent = stage.GetPrimAtPath("/World/Robot/" + link)
        mesh = stage.GetPrimAtPath(f"/World/Robot/{link}/visuals/{name}/mesh")
        transform = np.asarray(cache.ComputeRelativeTransform(mesh, parent)[0])
        raw = np.array(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        vertices = raw @ transform[:3, :3] + transform[3, :3]
        # Все вершины дистальной части пальца. Координаты вдоль звена в метрах.
        mask = vertices[:, 2] < -0.086 if link == "gripper" else vertices[:, 1] < -0.062
        result[link] = np.unique(vertices[mask], axis=0)
        assert len(result[link]) > 100
    return result


def clearance(model, state, profile, cloud, table):
    def lowest(angles):
        frames = model.forward(angles)
        z = min(
            np.min(points @ frames[link][2, :3] + frames[link][2, 3])
            for link, points in cloud.items()
        )
        return float((z - table) * 1000)

    q = action_for_sim(state, profile)
    clipped = np.clip(q, model.limits[:, 0], model.limits[:, 1])
    return lowest(q), bool(np.any(clipped != q)), lowest(clipped)


def table_test(model, data, profile, table):
    cloud = fingers()
    episodes = data["episode_index"].to_numpy()
    states = np.stack(data["observation.state"].to_pylist())
    actions = np.stack(data["action"].to_pylist())
    events = read(ROOT / "experiments/rabbit-vla-audit-v1/audit.json")["real"]
    results = []
    for item in events:
        ix = episodes == item["episode"]
        k = closure(actions[ix])
        assert k == item["frame"]
        values = [clearance(model, s, profile, cloud, table) for s in states[ix][k - 12 : k + 16]]
        j = int(np.argmin([v[0] for v in values]))
        results.append(
            dict(
                episode=item["episode"],
                frame=k - 12 + j,
                z_mm=values[j][0],
                outside_limits=values[j][1],
                clipped_z_mm=min(v[2] for v in values),
            )
        )
    return dict(
        events=len(results),
        below_5mm=sum(r["z_mm"] < -5 for r in results),
        clipped_below_5mm=sum(r["clipped_z_mm"] < -5 for r in results),
        min_mm=min(r["z_mm"] for r in results),
        details=results,
    )


def square_test(model, data, scene, setups):
    # Фиксированные контрольные кадры. В 44 и 47 палец скрывает ближнюю кромку.
    control = {
        44: [None, None, (471, 91), (372, 126)],
        47: [None, None, (471, 86), (389, 139)],
        48: [(446, 212), (547, 181), (487, 73), (386, 90)],
    }
    xy = (
        np.array(scene["goal_center_xy_m"])
        + np.array(scene["goal_size_xy_m"]) * np.array([[-1, 1], [-1, -1], [1, -1], [1, 1]]) / 2
    )
    points = np.c_[xy, np.full(4, scene["table_surface_z_m"] + 0.0006)]
    results = {}
    for ep, truth in control.items():
        s = np.stack(
            data["observation.state"].filter(data["episode_index"].to_numpy() == ep).to_pylist()
        )
        assert np.linalg.norm(s[4, :5] - s[0, :5]) < 0.01
        seen = [i for i, p in enumerate(truth) if p is not None]
        results[ep] = {"frame": 4, "reference_px": truth}
        for label, setup in setups.items():
            kin = model.forward(action_for_sim(s[4], setup))["gripper"]
            cam = setup["wrist"]
            rot = (
                Rotation.from_quat(np.roll(cam["rotation_opengl_wxyz"], -1)).as_matrix() @ GL_TO_CV
            )
            v = ((points - kin[:3, 3]) @ kin[:3, :3] - cam["position"]) @ rot
            assert np.min(v[:, 2]) > 0
            f = 320 / np.tan(np.deg2rad(cam["horizontal_fov_deg"] / 2))
            pred = v[:, :2] * f / v[:, 2:] + [320, 240]
            error = pred[seen] - np.array([truth[j] for j in seen])
            results[ep][label] = dict(
                predicted=pred.tolist(),
                corner_error_px=np.linalg.norm(error, axis=1).tolist(),
                mean_delta_xy_px=error.mean(0).tolist(),
            )
    return results


def trial(model, directory, result, table):
    path = directory / result["id"]
    rows = [json.loads(line) for line in (path / "trajectory.jsonl").read_bytes().splitlines()]
    k = result["handoff"]
    assert k is not None and len(rows) == result["frames"]
    poses = np.array([r["q_rad"] for r in rows[k:]])
    points = []
    for pose in poses[:60]:
        links = model.forward(pose)
        p, q = links["gripper"] @ model.fixed_tip, links["jaw"] @ model.jaw_tip
        points.append(((p[:3] + q[:3]) / 2, np.linalg.norm(p - q)))
    j = next(i for i, (_, gap) in enumerate(points) if gap <= 0.01)
    raw = next(i for i, r in enumerate(rows[k:]) if r["raw_action"][5] <= 5)
    delta = (points[j][0] - rows[k + j]["center_m"]) * 1000
    shift = np.subtract(result["final"]["center_m"], result["initial"]) * 1000
    wrist = np.memmap(path / "wrist.rgb", dtype=np.uint8, mode="r").reshape(-1, 480, 640, 3)
    assert len(wrist) == len(rows)
    return dict(
        id=result["id"],
        handoff=k,
        station=rows[k]["station"] + 1,
        detection=rows[k]["boxes"][0],
        fixed_px=lower_finger(wrist[60]),
        close_step=j,
        first_command_le5_step=raw,
        height_at_command_mm=(points[raw][0][2] - table) * 1000,
        min_tcp_height_2s_mm=(min(p[2] for p, _ in points) - table) * 1000,
        tcp_minus_object_mm=delta.tolist(),
        horizontal_error_mm=float(np.linalg.norm(delta[:2])),
        arm_rms_d2_first_120=float(rms_d2(np.rad2deg(poses[:120]))),
        final_shift_xy_mm=float(np.linalg.norm(shift[:2])),
        max_bottom_mm=result["max_bottom_mm"],
        lifted=result["lifted_10mm"],
        placed=result["success"],
        calls=result["model_calls"],
    )


def frame(path, k):
    with path.open("rb") as f:
        f.seek(k * 640 * 480 * 3)
        return Image.frombytes("RGB", (640, 480), f.read(640 * 480 * 3))


def illustrate(run, summary):
    canvas = Image.new("RGB", (1512, 906), "#F4F7FA")
    draw = ImageDraw.Draw(canvas)
    ink, mute, teal, orange = "#10273D", "#475F74", "#007965", "#B74A14"

    def text(x, y, msg, size, color=ink, bold=False):
        font = ImageFont.truetype(
            "C:/Windows/Fonts/" + ("seguisb" if bold else "segoeui") + ".ttf", size
        )
        draw.text((x, y), msg, font=font, fill=color, anchor="lt")

    text(30, 22, "Где в кадре находится неподвижный палец", 36, bold=True)
    text(
        31,
        80,
        "Одинаковый фрагмент RGB 640 × 480. Кольцо отмечает один и тот же край пальца.",
        23,
        mute,
    )
    actual = Image.open(ROOT / ".cache/wrist-fit/40_12.png").convert("RGB")
    imgs = [
        actual,
        frame(RUN / "episode-01/wrist.rgb", 60),
        frame(run / "episode-01/wrist.rgb", 60),
    ]
    for i, (im, label, color) in enumerate(
        zip(imgs, ["Реальная камера", "LeIsaac до", "LeIsaac после"], [ink, orange, teal])
    ):
        x = 32 + i * 490
        px, py = lower_finger(np.asarray(im))
        text(x, 132, label, 26, color, True)
        text(x + 296, 136, f"({px}, {py}) пикс.", 21, mute)
        canvas.paste(im.crop((172, 0, 640, 480)), (x, 178))
        u, v = x + px - 172, 178 + py
        draw.ellipse((u - 13, v - 13, u + 13, v + 13), outline="#FFAE35", width=4)
        draw.line((u - 93, v, u - 13, v), fill="#FFAE35", width=3)
    text(32, 684, "Проверка на пяти реальных кадрах и трёх прогонах симуляции", 25, bold=True)
    text(32, 730, "Медиана координат края пальца", 22, mute)
    for i, (key, color) in enumerate(zip(["real", "original", "fit"], [ink, orange, teal])):
        a, b = summary["median_fixed_px"][key]
        text(32 + i * 490, 770, f"({a}, {b}) пикс.", 32, color, True)
    text(
        32,
        838,
        "Совпадение пальца проверяет ракурс камеры. Для проверки высоты захвата нужны независимые измерения.",
        22,
        mute,
    )
    canvas.save(DEST / "camera-comparison.png")


def main(run):
    baseline, current = (read(folder / "run.json") for folder in (RUN, run))
    assert baseline["scene"] == current["scene"] and baseline["config"] == current["config"]
    assert baseline["model_sha256"] == current["model_sha256"]
    assert len(current["runs"]) == len(baseline["runs"]) == 3
    assert [r["seed"] for r in baseline["runs"]] == [r["seed"] for r in current["runs"]]
    for key, value in baseline["setup"].items():
        if key not in {"wrist", "gripper_deg"}:
            assert current["setup"][key] == value
    assert read(DEST / "profile.json") == current["setup"]
    model = SO101Kinematics()
    scene, table = current["scene"], current["scene"]["table_surface_z_m"]
    setups = dict(original=baseline["setup"], fit=current["setup"])
    data = pq.read_table(DATA / "data", columns=["observation.state", "action", "episode_index"])
    content = dict(
        source_run=run.name,
        camera_control=square_test(model, data, scene, setups),
        clearance=table_test(model, data, setups["fit"], table),
    )
    real = [lower_finger(cv2.imread(str(ROOT / f".cache/wrist-fit/{i}_12.png"))) for i in CHECK]
    medians = dict(real=np.median(real, axis=0).astype(int).tolist())
    for name, folder, records in (("original", RUN, baseline), ("fit", run, current)):
        entries = [trial(model, folder, r, table) for r in records["runs"]]
        medians[name] = np.median([r["fixed_px"] for r in entries], axis=0).astype(int).tolist()
        content[name] = entries
    content["median_fixed_px"] = medians
    (DEST / "comparison.json").write_text(
        json.dumps(content, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    illustrate(run, content)
    print(medians, "below -5 mm:", content["clearance"]["below_5mm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
