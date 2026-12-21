"""Выделить калибровочный шаблон собственной кисти из зафиксированной USD-кинематики."""

from __future__ import annotations

import json
from pathlib import Path
from simv4_appearance_test import ROOT, CAL, budget, PROC
import numpy as np
import hashlib

CACHE = ROOT / ".cache/simv4-render"
DEST = ROOT / "outputs/rabbit-sim-v4-selfcal"


def sha(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    print("START", budget(True), flush=True)
    PROC.cpu_affinity(PROC.cpu_affinity()[:1])
    scene = CACHE / "scene.npz"
    lib = CACHE / "raster_fast.dll"
    controls = json.loads(CAL.read_bytes())["links"]
    a, b, first, last, axis = controls[-1]
    if (a, b) != ("gripper", "jaw"):
        raise ValueError("Expected gripper-jaw calibration")
    template = dict(first=np.asarray(first), last=np.asarray(last), axis=np.asarray(axis))
    meshes = []
    with np.load(scene, allow_pickle=False) as z:
        for i, (owner, kind) in enumerate(z["names"].tolist()):
            if owner not in ("gripper", "jaw"):
                continue
            if kind not in ("motor", "link"):
                raise ValueError("Unexpected hand material")
            j = len(meshes)
            meshes.append((owner, kind))
            template[f"v{j}"] = z[f"v{i}"].astype(np.float32)
            template[f"f{j}"] = z[f"f{i}"].astype(np.int32)
    if {m[0] for m in meshes} != {"gripper", "jaw"}:
        raise ValueError("Both jaws are needed")
    template["names"] = np.asarray(meshes)
    DEST.mkdir(parents=True, exist_ok=True)
    f = DEST / "hand.npz"
    if f.exists() or f.with_suffix(".json").exists():
        raise FileExistsError(f)
    np.savez_compressed(f, **template)
    source = [CAL, scene, lib, Path(__file__), ROOT / "sim/so101_pick_place.usda"]
    data = dict(
        schema="simv4-hand-1",
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in source},
        sha256=sha(f),
        nbytes=f.stat().st_size,
        meshes=meshes,
        vertices=sum(len(template[f"v{j}"]) for j in range(len(meshes))),
    )
    f.with_suffix(".json").write_text(json.dumps(data, indent=2), "utf8")
    print("HAND", data, budget(), flush=True)


if __name__ == "__main__":
    build()
