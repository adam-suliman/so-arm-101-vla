"""Прогноз на тех же одиночных кадрах, что и π-серия. Положение квадрата фиксировано."""

import sys
import hashlib
import argparse
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="key2")
    p.add_argument("--vision", choices=["rgb", "wrist"], default="rgb")
    p.add_argument("--budget", type=int, default=2160)
    a = p.parse_args()
    av = check(5100, a.budget + 1700, 512, commit=5260)
    import numpy as np
    from src.simv4_cases import CELL, save
    from simv4_predict import make_policy

    if a.vision == "rgb":
        from src.simv4_rgb import estimate_object
    else:
        from src.simv4_wrist import estimate_object
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    path = OUT / "sector24/input.npz"
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == {"q_rad", "uid", "rgb"}
        images, q, ids = f["rgb"], f["q_rad"], f["uid"]
    assert len(q) == 24 and images.shape == (len(q), 480, 640, 3)
    assert np.array_equal(CELL["goal_center_xy_m"], [0.22, -0.13])
    model = make_policy(a)

    def fixed(m, frames, wrist):
        loc = estimate_object(m, frames, wrist)
        loc.update(goal=CELL["goal_center_xy_m"], goal_frame=0)
        return loc

    model.localizer = fixed
    results = []
    for state, img in zip(q, images, strict=True):
        result = model.predict([(state, img)])
        results.append(result)
    np.savez(d / "actions.npz", uid=ids, key_rad=np.array([r["actions"] for r in results]))
    save(
        d / "predictions.json",
        dict(
            args=vars(a),
            memory=av,
            checkpoint_sha256=model.sha,
            inputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            results=results,
        ),
    )
    print("WROTE", d / "actions.npz", len(results), flush=True)


if __name__ == "__main__":
    main()
