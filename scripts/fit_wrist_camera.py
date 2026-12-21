"""Оценка виртуальной камеры по проекциям захвата. Это не аппаратная калибровка."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "experiments/rabbit-wrist-fit-v1"
# Приближённые ориентиры в локальных координатах USD, мм. Кончик,
# углы ступенек рабочей поверхности и центры отверстий крепежа.
FIXED = np.array(
    [[-10, 1.5, -103.9], [-7.9, -5.24, -94.43], [-9.9, -6.54, -84.43], [-11.6, -7.98, -64.77]]
)
JAW = np.array(
    [
        [-10, -81.5, 17.5],
        [-12.3, -72, 23.82],
        [-10.3, -62, 25.1],
        [4.95, -4.95, -5.1],
        [-4.95, -4.95, -5.1],
    ]
)
# Ручные отсчёты на полном кадре 12 реальных эпизодов, от левого верхнего угла.
# Общий шаблон неподвижной стороны учитывается в подгонке только один раз.
FIXED_PX = np.array([[374, 300], [424, 293], [458, 306], [534, 327]])
FIT = {
    5: [(379, 270), (429, 277), (462, 261), (584, 51), (605, 144)],
    31: [(367, 156), (415, 167), (448, 161), (597, 26), (586, 129)],
    32: [(371, 95), (418, 109), (450, 106), (607, 15), (581, 119)],
    35: [(384, 14), (428, 29), None, None, (580, 100)],
}
CHECK = {
    6: [(375, 244), (424, 252), (456, 240), (588, 47), (603, 142)],
    33: [(371, 225), (420, 234), (453, 223), (588, 41), (598, 136)],
    34: [(368, 122), (413, 135), (448, 131), (601, 21), (585, 123)],
    36: [(374, 72), (421, 88), (448, 86), (616, 15), (583, 111)],
    40: [(379, 35), (424, 52), None, None, (578, 109)],
}
GL_TO_CV = np.diag([1, -1, -1])


def solve(original, rows):
    cam = original["wrist"]
    basis = Rotation.from_quat(np.roll(cam["rotation_opengl_wxyz"], -1)).as_matrix() @ GL_TO_CV
    focal = 320 / np.tan(np.deg2rad(cam["horizontal_fov_deg"] / 2))
    lo, hi = original["gripper_deg"]
    initial = np.r_[np.array(cam["position"]) * 1000, [0, 0, 0], focal, lo, (hi - lo) / 100]
    assert set(FIT).isdisjoint(CHECK)
    # Слабая привязка к предыдущей камере. Масштаб захвата около 1482 * 360/4095 / 100.
    mean = np.r_[initial[:7], -10, 1.303]
    sigma = np.array([10, 20, 15, 10, 10, 10, 75, 2, 0.02])

    def orientation(x):
        return basis @ Rotation.from_rotvec(x[3:6], degrees=True).as_matrix()

    def project(x, vertices, *, validate=False):
        view = (vertices - x[:3]) @ orientation(x)
        if validate and np.min(view[:, 2]) <= 0:
            raise ValueError("Точки за оптическим центром")
        return view[:, :2] / view[:, 2:] * x[6] + [320, 240]

    def moving(x, episode, *, validate=False):
        g = rows[str(episode)]["state"][5]
        # Локальная ось Z шарнира jaw. Родительский поворот вокруг X равен 90°.
        rot = Rotation.from_euler("x", 90, degrees=True) * Rotation.from_euler(
            "z", x[7] + x[8] * g, degrees=True
        )
        return project(x, rot.apply(JAW) + [20.2, 18.8, -23.4], validate=validate)

    def errors(x, points, count=5):
        parts = []
        for ep, obs in points.items():
            seen = [i for i, point in enumerate(obs[:count]) if point is not None]
            parts.append(moving(x, ep)[seen] - np.array([obs[i] for i in seen]))
        return np.vstack(parts)

    def residual(x):
        xy = np.vstack([project(x, FIXED) - FIXED_PX, errors(x, FIT)])
        return np.r_[xy.ravel() / 4, (x - mean) / sigma]

    res = least_squares(residual, initial, loss="soft_l1")
    if not res.success or res.x[6] <= 0 or res.x[8] <= 0:
        raise ValueError(res.message)
    x = res.x
    project(x, FIXED, validate=True)
    for episode in (*FIT, *CHECK):
        moving(x, episode, validate=True)
    profile = dict(original)
    profile["wrist"] = dict(
        position=(x[:3] / 1000).tolist(),
        rotation_opengl_wxyz=np.roll(
            Rotation.from_matrix(orientation(x) @ GL_TO_CV).as_quat(), 1
        ).tolist(),
        horizontal_fov_deg=float(np.rad2deg(2 * np.arctan(320 / x[6]))),
    )
    profile["gripper_deg"] = [x[7], x[7] + x[8] * 100]
    profile["physical_alignment_validated"] = False
    profile["calibration_source"] = "visual_fit_real_v2_frame12_e05_31_32_35"

    def metrics(delta):
        d = np.linalg.norm(delta, axis=1)
        return dict(
            n=len(d),
            median_px=float(np.median(d)),
            rms_px=float(np.mean(d * d) ** 0.5),
            max_px=float(d.max()),
        )

    scores = {}
    for name, model in (
        ("original", initial),
        ("camera_only", np.r_[x[:7], initial[7:]]),
        ("fit", x),
    ):
        scores[name] = dict(
            fixed_template=metrics(project(model, FIXED) - FIXED_PX),
            train_jaw=metrics(errors(model, FIT)),
            check_jaw=metrics(errors(model, CHECK)),
            check_teeth=metrics(errors(model, CHECK, 3)),
            check_tip=metrics(errors(model, CHECK, 1)),
            check_predictions={i: moving(model, i).tolist() for i in CHECK},
        )
    return profile, dict(
        focal_px=float(x[6]), fit_episodes=list(FIT), check_episodes=list(CHECK), scores=scores
    )


if __name__ == "__main__":
    old = json.loads((ROOT / "configs/sim_rabbit_vla.json").read_bytes())
    source = json.loads((DEST / "sources.json").read_bytes())
    setup, report = solve(old, source["selected_from_baseline_train"])
    for filename, content in (("profile.json", setup), ("fit.json", report)):
        (DEST / filename).write_text(
            json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    for mode, item in report["scores"].items():
        print(mode, item["check_teeth"])
