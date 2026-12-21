"""Восстановление исходных состояний пяти сцен только для исполнения предсказаний в PhysX."""

import os
import sys
import json
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""
)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-pi"
sys.path.insert(0, str(ROOT))
from src.simv4_cases import reset_pose, vertices, REST_WXYZ, CELL


def main():
    samples = np.load(OUT / "fixed-val-input.npz", allow_pickle=False)
    poses, commands, meta = [], [], []
    for uid, q in zip(samples["uid"], samples["q_rad"], strict=True):
        folder = ROOT / "outputs/sim" / uid
        result = json.loads((folder / "result.json").read_bytes())
        stream = (folder / "trajectory.jsonl").read_bytes().splitlines()
        h = result["handoff"]
        obs = json.loads(stream[h])
        prev = json.loads(stream[h - 1])
        assert obs["phase"] == "policy" and prev["phase"] == "verify"
        assert np.array_equal(q, obs["q_rad"])
        center = np.asarray(obs["center_m"])
        yaw = result["reset"][2]
        p = reset_pose({"start": center[:2], "yaw": yaw})

        def aabb(pose):
            v = vertices(pose)[0]
            return 0.5 * (v.max(0) + v.min(0))

        p[:3] += center - aabb(p)
        assert np.linalg.norm(aabb(p) - center) < 1e-7
        poses.append(p)
        commands.append(prev["target_rad"])
        meta.append(dict(uid=uid, handoff=h, center_m=center.tolist(), reset_yaw=yaw))
    target = np.tile(CELL["goal_center_xy_m"], (len(poses), 1))
    np.savez(
        OUT / "initial_5.npz",
        pose_wxyz=np.array(poses, np.float32),
        home=np.array(commands),
        q_rad=samples["q_rad"],
        uid=samples["uid"],
        goal=target,
    )
    doc = dict(
        note="Reconstructed. Logged AABB center at handoff. Quaternion absent in the logs. "
        "Yaw at reset multiplied by reference REST_WXYZ. Home is previous commanded target.",
        rest_wxyz=REST_WXYZ,
        cases=meta,
    )
    (OUT / "initial_5.json").write_text(json.dumps(doc, indent=2), encoding="utf8")
    print("Replay states", len(poses))


if __name__ == "__main__":
    main()
