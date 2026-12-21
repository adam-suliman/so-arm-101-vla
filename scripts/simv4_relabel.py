"""Перерасчёт только обучающих действий. Замороженные признаки, seed и кадры сохраняются."""

import argparse
import json
import hashlib
import sys

from simv4_budget import OUT, ROOT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save, EXP, fingerprint, CELL
from src.simv4_action import LIMITS


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="keyset1")
    p.add_argument("--run", required=True)
    p.add_argument("--params", required=True)
    args = p.parse_args()
    check(2200, disk=1300, commit=1350)
    from safetensors.numpy import save_file
    from safetensors import safe_open
    from simv4_teacher import anchors
    import numpy as np

    profile = json.loads((EXP / args.params).read_bytes())
    src = OUT / args.base
    dest = OUT / args.run
    dest.mkdir(exist_ok=False, parents=True)
    info = dict(
        schema=2,
        parent=args.base,
        parent_index=sha(src / "index.json"),
        profile=profile,
        task=CELL["task_instruction"],
        sets={},
        teacher=sha(ROOT / "scripts/simv4_teacher.py"),
    )
    used = set()
    for name in ("val", "train"):
        origin = src / (name + ".safetensors")
        with safe_open(str(origin), framework="numpy") as d:
            raw = {k: d.get_tensor(k) for k in d.keys()}
            meta = d.metadata()
        scenes = json.loads((src / (name + "-scenes.json")).read_bytes())
        cases = scenes["cases"]
        assert scenes["sha256"] == fingerprint(cases)
        assert np.array_equal([c["seed"] for c in cases], raw["seed"])
        assert not set(raw["seed"]) & used
        used.update(raw["seed"])
        y, ok = anchors(raw["x"].reshape(-1, 2, 3).astype(float), **profile)
        assert y.shape == (len(cases), 8, 6) and np.isfinite(y).all() and ok.all(), np.flatnonzero(
            ~ok
        )[:10]
        assert (y >= LIMITS[:, 0]).all() and (y <= LIMITS[:, 1]).all()
        room = np.minimum(y - LIMITS[:, 0], LIMITS[:, 1] - y).min((0, 1))
        result = y.reshape(-1, 4, 6).astype("f")
        delta = np.abs(result - raw["y"])
        raw["y"] = result
        final = dest / (name + ".safetensors")
        meta["schema"] = "simv4-key-2"
        save_file(raw, str(final), metadata=meta)
        with safe_open(str(final), framework="numpy") as d:
            assert all(np.array_equal(v, d.get_tensor(k)) for k, v in raw.items())
        save(dest / (name + "-scenes.json"), dict(scenes, profile=profile, base=args.base))
        info["sets"][name] = dict(
            count=len(cases),
            valid=int(ok.sum()),
            parent_sha256=sha(origin),
            sha256=sha(final),
            scenes_sha256=scenes["sha256"],
            mean_change_deg=float(np.degrees(delta).mean()),
            max_change_deg=float(np.degrees(delta).max()),
            min_room_deg=np.degrees(room).round(3).tolist(),
        )
        print(name, info["sets"][name], flush=True)
        del raw, result, y, delta
    save(dest / "index.json", info)


if __name__ == "__main__":
    main()
