"""Контроль взаимной синхронизации кадров и независимости от скрытой геометрии."""

from __future__ import annotations

import argparse
import numpy as np
from simv4_rgb_data import (
    Calibration,
    setup,
    guard,
    OUT,
    EXP,
    Renderer,
    SETUP,
    scan,
    truth,
    cases,
    save,
    sha,
)
from simv4_rgb_eval import isolate
from src.simv4_rgb import estimate, wrap, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="weights")
    args = parser.parse_args()
    if not args.model.replace("-", "").replace("_", "").isalnum():
        parser.error("Неверное имя модели")
    setup()
    weights = (EXP if args.model == "weights" else OUT) / (args.model + ".npz")
    params = load(weights)
    allowed = {
        "lookup",
        "clearance",
        "minimum_priority",
        "mean",
        "std",
        "scale",
        "affine",
        "yaw_offset",
        "w1",
        "b1",
        "w2",
        "b2",
        "w3",
        "b3",
    }
    if set(params) != allowed:
        raise ValueError("Лишние данные в весах")
    model = Calibration()
    renderer = Renderer(model, SETUP, cache_views=9, fast=True)
    q = scan()
    rng = np.random.default_rng(520112)

    def render(pose, goal):
        return [(s, renderer.wrist(s, pose, goal)) for s in q]

    def infer(frames):
        with isolate():
            return estimate(model, frames, SETUP["wrist"], weights=weights)

    def expect_error(frames, key):
        try:
            infer(frames)
        except ValueError as exc:
            if key in str(exc):
                return 1
            raise
        raise AssertionError(f"Кадры приняты, ожидался {key}")

    rows = []
    for example in cases("vision", 8, 18000):
        pose, _ = truth(example)
        frames = render(pose, example["goal"])
        result = infer(frames)
        if not rows:
            # Для отдельного процесса без доступа к USD, рендереру и меткам сцены.
            np.savez(
                OUT / "observation.npz",
                q=q,
                rgb=np.stack([p[1] for p in frames]),
                **{
                    k: SETUP["wrist"][k]
                    for k in ("horizontal_fov_deg", "position", "rotation_opengl_wxyz")
                },
            )
        perm = rng.permutation(9)
        other = infer([frames[i] for i in perm])
        np.testing.assert_allclose(result["xy"], other["xy"], atol=1.0e-7, rtol=0)
        np.testing.assert_allclose(result["goal"], other["goal"], atol=1.0e-7, rtol=0)
        if abs(wrap(result["angle"] - other["angle"])) > 1.0e-6:
            raise AssertionError("Поворот зависит от номера камеры")
        for label in ("frame", "goal_frame"):
            if result[label] != perm[other[label]]:
                raise AssertionError("Ракурс зависит от номера камеры")
        outside = pose.copy()
        outside[0] -= 5.0
        reject_rabbit = expect_error(render(outside, example["goal"]), "rabbit_missing")
        reject_goal = expect_error(render(pose, [-5.0, -5.0]), "target_missing")
        rows.append(
            dict(
                id=example["id"],
                estimate=result,
                permutation=perm.tolist(),
                reject_missing_rabbit=reject_rabbit,
                reject_missing_goal=reject_goal,
            )
        )
        guard()
    expect_error([(q[0][:5], frames[0][1])], "six finite")
    expect_error([(q[0], frames[0][1][:100])], "RGB uint8")
    data = dict(
        model_sha256=sha(weights),
        rows=rows,
        invalid_inputs_rejected=2,
        blocked_geometry=True,
        weight_keys=sorted(allowed),
    )
    save(OUT / (args.model + "-audit.json"), data)
    print("AUDIT_OK", len(rows), guard(), flush=True)


if __name__ == "__main__":
    main()
