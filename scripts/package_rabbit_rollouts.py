"""Собрать проверенные записи двух камер с главами без повторного кодирования."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_STORED

import av
from prepare_rabbit_rollouts import ROOT, read, starts


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def assemble(run):
    out = run / "videos"
    m = read(run / "run.json")
    setup = m["setup"]
    policy = setup["policy_bundle"]
    sampling = setup["sampling"]
    seed = sampling["seed"]
    count = sampling["angular_strata"]
    poses, _ = starts(seed, count, m["scene"])
    assert len(m["runs"]) == count and poses == setup["reset_xy_yaw"]
    assert policy["sha256"] == m["model_sha256"]["policy"]
    assert m["config"]["policy"]["checkpoint"] == policy["checkpoint"]
    entries = []
    pos = 0
    playlist = ["ffconcat version 1.0"]
    chapters = [";FFMETADATA1", f"title=LeIsaac / SO-101 / YOLO26s + SmolVLA {policy['step']}"]
    if setup.get("assist"):
        chapters[-1] += " + IK"
    for i, r in enumerate(m["runs"]):
        eid = f"episode-{i + 1:02d}"
        assert r["id"] == eid and r["seed"] == seed + i and r["reset"] == poses[i]
        assert read(run / eid / "result.json") == r and r["fps"] == 30
        assert r["controller"].startswith(f"YOLO26s -> SmolVLA {policy['step']}")
        checks = read(out / (eid + "-checks.json"))
        for view in ("dual", "wrist", "side"):
            saved = checks[view]
            assert saved["frames"] == r["frames"] and saved["fps"] == 30
            assert sha(out / saved["file"]) == saved["sha256"]
        n = r["frames"]
        playlist += [f"file '{eid}-dual.mp4'", f"duration {n / 30:.9f}"]
        chapters += [
            "[CHAPTER]",
            "TIMEBASE=1/30",
            f"START={pos}",
            f"END={pos + n}",
            f"title=Эпизод {i + 1:02d}",
        ]
        trace = [
            json.loads(line) for line in (run / eid / "trajectory.jsonl").read_bytes().splitlines()
        ]
        assert len(trace) == n
        k = r["handoff"]
        assert r["policy_steps"] == sum(t["phase"] == "policy" for t in trace)
        entries.append(
            dict(
                id=eid,
                start_frame=pos,
                frames=n,
                handoff=k,
                outcome=r["outcome"],
                initial_xyz_m=r["initial"],
                reset=r["reset"],
                final=r["final"],
                max_bottom_mm=r["max_bottom_mm"],
                min_distance_mm=min(t["distance_mm"] for t in trace),
                yolo_calls=r["yolo_calls"],
                model_calls=r["model_calls"],
                yolo_p50_p95_ms=r["yolo_p50_p95_ms"],
                policy_p50_p95_ms=r["policy_p50_p95_ms"],
                handoff_score=(max(box[4] for box in trace[k]["boxes"]) if k is not None else None),
            )
        )
        pos += n
    (out / "episodes.ffconcat").write_text("\n".join(playlist) + "\n", encoding="utf8")
    (out / "episodes.ffmeta").write_text("\n".join(chapters) + "\n", encoding="utf8")
    (exe,) = (ROOT.parent / "nvidia-aspire/.venv/Lib/site-packages/imageio_ffmpeg/binaries").glob(
        "ffmpeg-*.exe"
    )
    movie = out / "all-episodes.mp4"
    if not movie.exists():
        subprocess.run(
            [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                "episodes.ffconcat",
                "-f",
                "ffmetadata",
                "-i",
                "episodes.ffmeta",
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                movie.name,
            ],
            cwd=out,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    with av.open(str(movie)) as merged:
        stream = merged.streams.video[0]
        assert stream.codec_context.name == "h264" and stream.average_rate == 30
        frames = 0
        for frame in merged.decode(video=0):
            assert (
                frame.width == 1440 and frame.height == 704 and abs(frame.time - frames / 30) < 1e-5
            )
            frames += 1
        assert frames == pos
    result = dict(
        source=run.relative_to(ROOT).as_posix(),
        model_sha256=m["model_sha256"],
        seed=seed,
        policy=policy["checkpoint"],
        successes=sum(r["success"] for r in m["runs"]),
        movie=movie.name,
        sha256=sha(movie),
        frames=pos,
        fps=30,
        episodes=entries,
    )
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    archive = out / "episodes-and-cameras.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as package:
        package.write(out / "summary.json", "summary.json")
        for e in entries:
            eid = e["id"]
            for view in ("dual", "wrist", "side"):
                package.write(out / f"{eid}-{view}.mp4", f"{eid}/{eid}-{view}.mp4")
    with ZipFile(archive) as package:
        assert package.testzip() is None and len(package.namelist()) == 1 + 3 * count
    print("Verified", movie, frames, "frames", pos / 30, "seconds", result["successes"], "placed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    assemble(parser.parse_args().run.resolve())
