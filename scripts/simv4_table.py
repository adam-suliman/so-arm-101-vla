"""Подробная таблица отложенных физических эпизодов с проверкой журналов и треков."""

import csv
import argparse
import io
from pathlib import Path
import json
import numpy as np
from simv4_report import OUT, EXP, ROOT, read, digest, HZ, GROUPS, seal
from src.simv4_cases import vertices
from src.simv4_features import PIVOT


def millimeters(centers):
    return np.round(np.asarray(centers) * 1000, 3).tolist()


def position(pose):
    points = vertices(pose)[0, :, :2]
    return (points.max(0) + points.min(0)) * 0.5


def tabulate(folder, category, block):
    directory = OUT / folder
    for name, sha in block["hashes"].items():
        assert digest(directory / name) == sha, name
    trial = read(directory / "run.json")
    tracks = read(directory / "tracks.json")
    rows = [json.loads(x) for x in (directory / "episodes.jsonl").read_bytes().splitlines()]
    assert len(rows) == len(trial["cases"]) == block["n"]
    for c, r in zip(trial["cases"], rows, strict=True):
        assert c["id"] == r["id"]
        tracefile = directory / (r["id"] + ".npz")
        assert digest(tracefile) == tracks[tracefile.name]
        start = position(r["initial"][6:13])
        goal = np.asarray(c["goal"])
        with np.load(tracefile) as disk:
            state = None
            for k in ("track", "scan_track"):
                if k in disk and len(disk[k]):
                    state = disk[k][-1]
                    break
            end = position(state[6:13]) if state is not None else start
        decisions = r.get("decisions", [])
        pred = r.get("prediction", decisions[0]["prediction"] if decisions else {})
        est = pred.get("estimate", {})
        sx, sy = millimeters(start)
        gx, gy = millimeters(goal)
        ex, ey = millimeters(end)
        length = r.get("total_steps", r.get("search_steps", 0) + r.get("steps", 0))
        last = decisions[-1] if decisions else {}
        yield dict(
            id=r["id"],
            seed=c["seed"],
            source=c["source"],
            group=category,
            run=folder,
            support=c.get("side", 0),
            x_mm=sx,
            y_mm=sy,
            reset_yaw_deg=round(np.degrees(c["yaw"]), 3),
            radius_mm=round(1000 * np.linalg.norm(start - PIVOT), 3),
            goal_x_mm=gx,
            goal_y_mm=gy,
            transfer_mm=round(np.linalg.norm(goal - start) * 1000, 3),
            end_x_mm=ex,
            end_y_mm=ey,
            offset_mm=round(np.linalg.norm(goal - end) * 1000, 3),
            outcome=r["outcome"],
            success=int(r["success"]),
            full=int(r["full"]),
            contact=int(r.get("contact", False)),
            lift=int(r.get("lift", False)),
            release=int(r.get("release", False)),
            settled=int(r.get("settled", False)),
            height_mm=r.get("height_mm"),
            margin_mm=r.get("margin_mm"),
            min_overlap_mm2=r.get("overlap_mm2"),
            attempts=r.get("scans", int(bool(pred))),
            home=int(r["returned"]) if "returned" in r else None,
            induced=int(r.get("provoked_loss", False)),
            recovered=int(r.get("recovered", False)),
            reason=last.get("reason", r.get("detail", "")),
            yolo_at=est.get("yolo_attempted"),
            yolo_retry=int(est.get("yolo_retry", False)),
            object_frame=est.get("frame"),
            goal_frame=est.get("goal_frame"),
            sim_seconds=round(length / HZ, 4),
            wall_s=round(r["wall"], 4),
            first_vision_ms=round(pred["vision_ms"], 3) if "vision_ms" in pred else None,
            first_policy_ms=round(pred["policy_ms"], 3) if "policy_ms" in pred else None,
            track=tracefile.relative_to(ROOT).as_posix(),
            task=c["task"],
        )


def main():
    if not __debug__:
        raise RuntimeError("Нужны включённые assert")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="primary")
    a = p.parse_args()
    stem = "results-" + a.name
    one = EXP / (stem + ".json")
    two = EXP / (stem + "-sides.json")
    main = read(one)
    sides = read(two)
    assert main["selection_sha256"] == sides["selection_sha256"]
    rows = []
    for section, names in GROUPS.items():
        for k in names:
            ref = main["sets"][k]
            rows.extend(tabulate(ref["run"], section, ref))
    rows.extend(tabulate(sides["result"]["run"], "sides", sides["result"]))
    assert len(rows) == len({r["seed"] for r in rows}) == len({r["id"] for r in rows})
    assert len(rows) == main["all"] + sides["result"]["n"]
    for zone in [*GROUPS, "sides"]:
        rr = [r for r in rows if r["group"] == zone]
        block = main["groups"][zone] if zone in GROUPS else sides["result"]
        assert len(rr) == block["n"] and sum(x["success"] for x in rr) == block["success"]
        assert sum(x["full"] for x in rr) == block["full"]
    path = EXP / (stem + ".csv")
    sink = io.StringIO()
    writer = csv.DictWriter(sink, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    payload = sink.getvalue().encode("utf-8-sig")
    if path.exists():
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    assert len(list(csv.DictReader(io.StringIO(path.read_text("utf-8-sig"))))) == len(rows)
    seal(
        EXP / (stem + "-table.json"),
        dict(
            count=len(rows),
            inputs=[digest(one), digest(two)],
            csv_sha256=digest(path),
            script_sha256=digest(Path(__file__)),
            unit="mm",
            source="sim",
            total_including_failures=True,
        ),
    )
    print("VERIFIED", path, len(rows))


if __name__ == "__main__":
    main()
