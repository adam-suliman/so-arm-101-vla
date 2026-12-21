"""Offline diagnostics only. Recreate the gravity-corrected local7 demonstration in a CPU-only process."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from simv4_clearance_plan import ROOT, DOC, OUT, seal, digest, read
from simv4_clearance_links import OUTPUT as LINKS
from simv4_clearance_rgb_check import robot
from simv4_horizon_collect import profile
from simv4_direct_profile import play_expert
from simv4_teacher import anchors, gfeatures
from src.simv4_action import LIMITS
from src.simv4_cases import SETUP
from src.simv4_inner import load_profile
from src.simv4_horizon import STEPS, start
from src.simv4_wrist import stations
import numpy as np

HERE = Path(__file__).resolve()
EXP = ROOT / "experiments/rabbit-sim-v4"
REFERENCE = DOC / "reference.json"


def calibration():
    """Read the six pinned masses and the local joint matrices without opening a USD stage."""
    links = read(LINKS)
    for f, sha in links["files"].items():
        assert digest(ROOT / f) == sha, f
    rig = robot()
    rig.limits = LIMITS.copy()
    rig.jaw_tip = np.array([-0.021, -0.070, 0.020, 1.0])
    closed = rig.forward(np.r_[np.zeros(5), LIMITS[-1, 0]])
    rig.fixed_tip = np.linalg.inv(closed["gripper"]) @ closed["jaw"] @ rig.jaw_tip
    moments = []
    for link, (_, name, *_) in zip(links["links"], rig.links, strict=True):
        assert link["link"] == name
        moments.append(np.r_[link["center_m"], 1.0] * link["mass_kg"])
    return rig, np.asarray(moments)


def gravity(rig, moments):
    """Same angular interpolation basis and 128 calibration poses as simv4_teacher."""
    k = np.asarray(SETUP["drives"]["stiffness"])
    q = np.random.default_rng(4929).uniform(-1.0, 1.0, (128, 6))
    compensated = q.copy()
    for index, joints in enumerate(q):
        frames = rig.forward(joints)
        mass = np.zeros(4)
        for i in range(5, -1, -1):
            parent, name, before, _, axis = rig.links[i]
            mass += frames[name] @ moments[i]
            pivot = frames[parent] @ before
            weighted_arm = mass[:3] - pivot[:3, 3] * mass[3]
            torque = np.cross(pivot[:3, :3] @ axis, weighted_arm)[2] * 9.81
            if 1 <= i <= 4:
                compensated[index, i] += torque / k[i]
    target = np.clip(compensated, *LIMITS.T) - q
    return np.linalg.lstsq(gfeatures(q), target[:, :5], rcond=1.0e-6)[0]


def tip(rig, q):
    """Compare wrist placement at a common nominal jaw aperture of 0.43 rad, in world mm."""
    return rig.tcp(np.r_[q[:5], 0.43]) * 1000.0


class Reference:
    def __init__(self):
        self.rig, mass = calibration()
        self.gravity = gravity(self.rig, mass)
        self.base = read(EXP / "local7.json")
        self.modes = load_profile()["modes"]
        assert self.modes and load_profile()["base_sha256"] == digest(EXP / "local7.json")

    def keys(self, features, mode):
        """Do not extrapolate a reference when the uncorrected geometry is on a joint limit."""
        f = np.asarray(features, float).reshape((1, 2, 3)).copy()
        assert mode in (0, 1, 2) and np.isfinite(f).all()
        raw, valid = anchors(f, **self.base, scale=0.0)
        if mode:
            settings = self.modes[mode - 1]
            f[:, 0, 0] += settings["radial"]
            f[:, 0, 2] = np.deg2rad(settings["angle"])
            extra, ok = anchors(
                f,
                **dict(self.base, minimum=settings["minimum"], raised=settings["raised"]),
                scale=0.0,
            )
            raw[:, :4] = extra[:, :4]
            valid &= ok
        if (raw <= LIMITS[:, 0]).any() or (raw >= LIMITS[:, 1]).any():
            return None, False
        raw[..., :5] += 0.95 * (gfeatures(raw) @ self.gravity)
        return np.clip(raw[0], *LIMITS.T), bool(valid[0])

    def commands(self, keys):
        if keys is None:
            return None
        raw = profile(stations()[-1], keys)
        return play_expert(start(), raw, STEPS)[1]


def files():
    paths = [
        LINKS,
        HERE,
        HERE.with_name("simv4_clearance_rgb_check.py"),
        EXP / "teacher_reference.py",
        EXP / "inner_train.json",
        EXP / "local7.json",
        ROOT / "src/rabbit_sim.py",
    ]
    paths += [
        ROOT / "scripts" / ("simv4_" + f + ".py")
        for f in ("teacher", "inner_train", "horizon_collect", "direct_profile")
    ]
    paths += [
        ROOT / "src" / ("simv4_" + f + ".py")
        for f in ("action", "cases", "inner", "horizon", "wrist")
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def compare():
    """Use only training demonstrations. All decision modes are represented when available."""
    ref = Reference()
    root = OUT / "horizon-extreme"
    result = read(root / "result.json")
    assert result["schema"] == "horizon-1" and result["spec"] == digest(root / "run.json")
    record = dict(
        schema="clearance-reference-1",
        files=files(),
        training=digest(root / "result.json"),
        neutral_rad=0.43,
        verified=[],
        omitted=[],
    )
    counts = Counter()
    for part in ("train", "edges"):
        path = root / (part + ".jsonl")
        assert result["parts"][part]["sha"] == digest(path)
        with path.open("rb") as lines:
            for i, line in enumerate(lines):
                row = json.loads(line)
                mode = row["mode"]
                if i % 32 and (mode == 0 or counts[mode] >= 4):
                    continue
                assert row["part"] == part and row["file"] == row["case"]["id"] + ".npz"
                archive = root / row["file"]
                assert digest(archive) == row["sha256"]
                item = dict(id=row["case"]["id"], mode=mode, sha=row["sha256"])
                with np.load(archive, allow_pickle=False) as a:
                    assert int(a["mode"]) == mode
                    keys, ok = ref.keys(a["f"], mode)
                    if keys is None:
                        record["omitted"].append(item)
                        continue
                    action = ref.commands(keys)
                    dk = float(abs(keys - a["keys"]).max())
                    dc = float(abs(action - a["commands"]).max())
                    np.testing.assert_allclose(keys, a["keys"], atol=1.0e-9, rtol=0.0)
                    np.testing.assert_allclose(action, a["commands"], atol=1.0e-6, rtol=0.0)
                    record["verified"].append(
                        dict(
                            item,
                            geometry_valid=ok,
                            max_rad=dk,
                            command_rad=dc,
                            exact=bool(np.array_equal(action, a["commands"])),
                        )
                    )
                    counts[mode] += 1
    assert sum(counts.values()) > 32
    record["modes"] = {str(key): value for key, value in sorted(counts.items())}
    return record


def checked():
    evidence = read(REFERENCE)
    assert evidence["files"] == files() and len(evidence["verified"]) > 32
    return Reference()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    report = compare()
    seal(REFERENCE, report)
    print(
        "TEACHER_REFERENCE",
        len(report["verified"]),
        report["modes"],
        len(report["omitted"]),
        sum(row["exact"] for row in report["verified"]),
        digest(REFERENCE),
    )
