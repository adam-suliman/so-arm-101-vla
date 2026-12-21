"""Read just the standalone USD prim specs. Avoid materializing a stage in the analysis worker."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "experiments/rabbit-sim-v4-clearance"
CAL = ROOT / "outputs/rabbit-sim-v4-rgb/joints.json"
OUTPUT = DOC / "links.json"
ASSET = ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect():
    os.environ["PXR_WORK_THREAD_LIMIT"] = "1"
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    from pxr import Sdf

    paths = [
        Path(__file__).resolve(),
        ASSET,
        CAL,
        ROOT / "sim/robot.usda",
        ROOT / "sim/so101_pick_place.usda",
        ROOT / "scripts/so101_kinematics.py",
        ROOT / "scripts/simv4_teacher.py",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
    ]
    for path in paths[3:5]:
        text = path.read_text("utf8")
        assert "physics:mass" not in text and "physics:centerOfMass" not in text
    calibration = json.loads(CAL.read_bytes())
    assert calibration["sha256"] == [digest(paths[5]), digest(paths[4])]
    layer = Sdf.Layer.FindOrOpen(str(ASSET))
    assert layer.defaultPrim == "so101_new_calib"
    links = []
    for _, body, *_ in calibration["links"]:
        prim = layer.GetPrimAtPath("/" + layer.defaultPrim + "/" + body)
        mass = float(prim.attributes["physics:mass"].default)
        center = list(prim.attributes["physics:centerOfMass"].default)
        assert 0.0 < mass < 1.0 and len(center) == 3 and all(abs(a) < 1.0 for a in center)
        links.append(dict(link=body, mass_kg=mass, center_m=center))
    assert [r["link"] for r in links] == [
        "shoulder",
        "upper_arm",
        "lower_arm",
        "wrist",
        "gripper",
        "jaw",
    ]
    return dict(
        schema="clearance-links-1",
        links=links,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    sample = collect()
    if OUTPUT.exists():
        assert json.loads(OUTPUT.read_bytes()) == sample
    else:
        with OUTPUT.open("x", encoding="utf8") as f:
            json.dump(sample, f, indent=2, allow_nan=False)
            f.write("\n")
    print("LINKS", OUTPUT, digest(OUTPUT))
