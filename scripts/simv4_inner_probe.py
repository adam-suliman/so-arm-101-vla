"""Однократный разбор контактов на проблемных dev-сценах."""

from datetime import datetime
import sys
import json
import time
from pathlib import Path
from simv4_budget import check, kit, ROOT, OUT

sys.path.insert(0, str(ROOT))
STOP = datetime.fromisoformat("2026-12-19T19:13:55+00:00").timestamp()
FOLDER = OUT / "inner_probe"
SOURCES = {
    "rgbwide": [52],
    "rgbflush": [19, 40, 52, 4, 33, 64, 76],
    "flush6b": [4, 19, 33, 40, 52, 64, 76],
}


def main(sim):
    import numpy as np
    from src.simv4_cases import reset_pose, labels, vertices, EXP
    from src.simv4_wrist import stations
    from src.simv4_action import motion
    from src.simv4_score import score
    from src.simv4_features import spatial
    from simv4_teacher import anchors
    from so101_kinematics import SO101Kinematics

    robot = SO101Kinematics()
    params = json.loads((EXP / "local6.json").read_bytes())
    log = (FOLDER / "log.jsonl").open("x", buffering=1)

    def record(**r):
        log.write(json.dumps(r, allow_nan=False) + "\n")

    def pairs():
        rows = [[a.split("/")[-1], b.split("/")[-1]] for a, b in sorted(sim.hits)]
        sim.hits.clear()
        return rows

    jobs = {}
    for name, ids in SOURCES.items():
        d = OUT / name
        cases = json.loads((d / "run.json").read_bytes())["cases"]
        rows = [json.loads(v) for v in (d / "episodes.jsonl").read_text().splitlines()]
        for i in ids:
            c, r = cases[i], rows[i]
            assert c["id"] == r["id"] and c["id"].startswith("dev_")
            pose = reset_pose(c)
            home = stations()[-1 if name == "flush6b" else 0]
            sim.hits.clear()
            ini = sim.reset(pose, home, c["goal"])
            reset_pairs = pairs()
            extra = [np.linalg.norm(ini[16:19]).item()]
            for _ in range(6):
                ini = sim.step(np.tile(home, (15, 1)))[-1]
                extra.append(np.linalg.norm(ini[16:19]).item())
            reset_pairs += pairs()
            if "keys" not in r:
                record(name=name, i=i, orig=r["outcome"], reset_pairs=reset_pairs, w=extra)
                continue
            with np.load(d / (r["id"] + ".npz")) as f:
                scan = f["scan_commands"] if "scan_commands" in f else None
                if scan is not None:
                    sim.step(scan)
                pairs()
                commands = f["commands"]
                ends = f["ends"]
                stages = []
                start = 0
                for end in ends[:4]:
                    t = sim.step(commands[start:end])
                    stages.append(
                        dict(
                            hits=pairs(),
                            height_mm=round(1000 * robot.tcp(t[-1, :6])[2] - 720, 2),
                            forces=t[:, 19:].max(axis=0).round(2).tolist(),
                        )
                    )
                    start = end
                record(
                    name=name,
                    i=i,
                    orig=r["outcome"],
                    reset_pairs=reset_pairs,
                    w=extra,
                    stages=stages,
                )
            if name != "flush6b":
                xy, a = labels(np.array(r["initial"][6:13]))
                jobs[name + str(i)] = (
                    c,
                    pose,
                    home,
                    scan,
                    np.array(r["keys"]),
                    spatial(xy[0], a[0], c["goal"]),
                )

    def trial(
        case,
        mode,
        ang=None,
        rad=0.0,
        shift=-7,
        inward=111,
        z=20.0,
        opened=1.15,
        roll=None,
        minimum=0.082,
        raise_extra=0.0,
    ):
        c, pose, home, scan, base, feat = jobs[case]
        k = base.copy()
        f = feat.copy()
        if ang is not None:
            f[0, 2] = np.radians(ang)
        f[0, 0] += rad * 0.001
        param = dict(
            params,
            shift=(shift * 0.001, -0.006),
            inward=inward,
            z=(z * 0.001, 0.0225),
            opened=opened,
            minimum=minimum,
            raised=0.077 + raise_extra * 0.001,
        )
        new = anchors(f, **param)[0][0]
        k[:4] = new[:4]
        if roll is not None:
            k[:4, 4] = np.radians(roll)
        commands, ends = motion(scan[-1], k)
        sim.hits.clear()
        sim.reset(pose, home, c["goal"])
        if mode == "full":
            sim.step(scan)
        else:
            sim.arm.set_dof_positions(np.array([scan[-1]], np.float32), sim.idx)
            sim.arm.set_dof_velocities(np.zeros((1, 6), np.float32), sim.idx)
            sim.step(np.tile(scan[-1], (20, 1)))
        pairs()
        t = sim.step(commands[: ends[3]])
        h = pairs()
        bottom = vertices(t[:, 6:13])[:, :, 2].min(1) - 0.72
        lifted = bool(bottom.max() > 0.020 and (t[ends[3] - 1, 19:] > 0.005).all())
        summary = {}
        if lifted or mode == "full":
            t = np.vstack([t, sim.step(commands[ends[3] :])])
            summary = score(t, c["goal"])
        tcp = robot.tcp(t[ends[2] - 1, :6])
        record(
            name=mode,
            case=case,
            ang=ang,
            rad=rad,
            shift=shift,
            inward=inward,
            z=z,
            opened=opened,
            roll=roll,
            minimum=minimum,
            raise_extra=raise_extra,
            tcp=(tcp * 1000 - [0, 0, 720]).round(1).tolist(),
            hits=h,
            maxheight=round(float(bottom.max() * 1000), 2),
            lifted=lifted,
            keys=k.tolist() if lifted else None,
            **summary,
        )

    print("INNER_READY", flush=True)
    seen = set()
    while time.time() < STOP:
        candidates = sorted(EXP.glob("inner_jobs_*.json"))
        for file in candidates:
            if file in seen:
                continue
            tasks = json.loads(file.read_bytes())
            seen.add(file)
            print("RUN", file.name, len(tasks), flush=True)
            for t in tasks:
                if time.time() >= STOP or (FOLDER / "DONE").exists():
                    return
                trial(**t)
            print("DONE", file.name, flush=True)
        if (FOLDER / "DONE").exists():
            return
        time.sleep(0.5)


if __name__ == "__main__":
    if time.time() > STOP:
        raise SystemExit("Window closed")
    if "--kit" not in sys.argv:
        check(3100, 0, 512, commit=3601)
        FOLDER.mkdir(exist_ok=False)
        raise SystemExit(kit(Path(__file__).resolve(), []))
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim(debug=True)
        try:
            main(sim)
        finally:
            sim.close()
    finally:
        app.shutdown()
