"""Дополнительные проверки четырёх наблюдавшихся в PhysX положений покоя, без доступа к актуаторам."""

from pathlib import Path
import argparse
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simv4_cases import OUT, EXP, REST_WXYZ, CELL, fingerprint, TABLE, vertices, hull
from src.simv4_manifest import digest
from simv4_protocol import seal
from scipy.spatial.transform import Rotation


def build():
    bank = [dict(source="rest", quat=REST_WXYZ, group=0)]
    for folder, index, group in [("feedback1", 1, 1), ("feedback1", 18, 2), ("key2base", 88, 2)]:
        root = OUT / folder
        row = json.loads((root / "episodes.jsonl").read_bytes().splitlines()[index])
        name = row["id"]
        assert name.startswith("dev")
        p = root / (name + ".npz")
        with np.load(p) as d:
            trace = d["track"]
            t = row.get("eval_from", len(trace)) - 1
            quat = trace[t, 9:13]
            assert np.isfinite(quat).all() and abs(np.linalg.norm(quat) - 1.0) < 0.0001
            assert np.linalg.norm(trace[t, 13:16]) < 0.025 and np.linalg.norm(trace[t, 16:19]) < 0.5
        bank.append(
            dict(
                source=folder + "/" + name,
                tick=t + 1,
                group=group,
                quat=quat.tolist(),
                sha256=digest(p),
            )
        )
    for item in bank:
        rot = Rotation.from_quat(np.roll(item["quat"], -1))
        points = rot.apply(hull())
        item.update(
            height_mm=round(np.ptp(points[:, 2]) * 1000, 4), normal=rot.as_matrix()[2].tolist()
        )
    seal(EXP / "supports.json", dict(version=1, frames="wxyz", templates=bank))
    return bank


def protocol():
    from src.simv4_cases import cases, reset_pose

    directions = ["sides_train", "sides_dev", "sides_test", "sides_demo"]
    result = {}
    used = set()
    for split, n in zip(directions, [512, 128, 256, 24]):
        group = cases(split, n)
        ids = {c["seed"] for c in group}
        assert len(ids) == n and not used & ids
        used.update(ids)
        assert np.bincount([c["side"] for c in group]).tolist() == [n // 4] * 4
        pos = vertices(np.stack([reset_pose(c) for c in group]))
        xy = (pos.max(1) + pos.min(1))[:, :2] * 0.5
        np.testing.assert_allclose(xy, np.array([c["start"] for c in group]), atol=1e-9)
        assert (
            np.abs(pos[:, :, :2] - CELL["mat_center_xy_m"])
            <= np.array(CELL["mat_size_xy_m"]) / 2 + 1.0e-9
        ).all()
        np.testing.assert_allclose(pos[:, :, 2].min(1), TABLE + 0.001, atol=1.0e-8)
        result[split] = dict(n=n, sha256=fingerprint(group))
    seal(
        EXP / "supports-protocol.json",
        dict(
            version=1,
            sets=result,
            template_sha256=digest(EXP / "supports.json"),
            initial_surface="same mat, same plot size as random, clearance 38 mm, uniform relative yaw",
            criterion="same physical score, feedback with at most one retry",
            included_in_primary=False,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    a = p.parse_args()
    if a.build:
        print([t["height_mm"] for t in build()])
    else:
        protocol()


if __name__ == "__main__":
    main()
