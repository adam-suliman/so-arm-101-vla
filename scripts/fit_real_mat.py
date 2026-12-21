"""Проекция видимых краёв коврика с учётом реальных положений запястья. Только чтение журналов."""

import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from real_ik_pilot import (
    read,
    dump,
    OUT,
    ROOT,
    PROFILE,
    CELL,
    TABLE,
    SO101Kinematics,
    action_for_sim,
    insist,
)
from src.real_rabbit_pose import ground


def fit():
    model = SO101Kinematics()
    source = ROOT / "experiments/real-ik-area-20261213/mat-lines.json"
    rows = []
    for line in read(source)["lines"]:
        folder = OUT / line["source"]
        sample = read(folder / "detections.json")["history"][-1]
        data = cv2.cvtColor(cv2.imread(str(folder / "detected.png")), cv2.COLOR_BGR2RGB)
        insist(hashlib.sha256(data.tobytes()).hexdigest() == sample["rgb_sha256"], "Не совпал кадр")
        q = action_for_sim(sample["state"], PROFILE)
        world = ground(model, q, PROFILE["wrist"], line["pixels"], TABLE) * 1000
        rows.extend([(line["side"], point) for point in world])
    # Номинальный размер из описания установки служит мягким ограничением.
    nominal = np.array(CELL["mat_size_xy_m"]) * 1000

    def errors(x):
        cx, cy, depth, width, yaw = x
        c, s = np.cos(yaw), np.sin(yaw)
        e = []
        for tag, p in rows:
            a, b = np.array([[c, s], [-s, c]]) @ (p - [cx, cy])
            e.append(
                dict(
                    near=a + depth / 2, far=a - depth / 2, left=b - width / 2, right=b + width / 2
                )[tag]
            )
        return np.r_[e, 0.65 * (np.array([depth, width]) - nominal)]

    fit = least_squares(errors, [265, 33, *nominal, 0], loss="soft_l1", f_scale=8)
    insist(fit.success, "Невязка границ")
    e = abs(fit.fun[:-2])
    return dict(
        schema=1,
        model="observed wrist plane, not metrology",
        lines=str(source.relative_to(ROOT).as_posix()),
        center_mm=fit.x[:2].round(3).tolist(),
        size_mm=fit.x[2:4].round(3).tolist(),
        yaw_deg=round(float(np.rad2deg(fit.x[4])), 4),
        points=len(rows),
        median_abs_error_mm=round(float(np.median(e)), 3),
        max_abs_error_mm=round(float(np.max(e)), 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = fit()
    if args.output:
        dump(args.output, result)
    print(result)
