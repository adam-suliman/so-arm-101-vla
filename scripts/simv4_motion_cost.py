"""Проверка траекторий. Шаг команды и частота изменений на 30 Гц, без вывода о приводах реального робота."""

from __future__ import annotations
from pathlib import Path
import re
import sys
import argparse
import json
import hashlib
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
import numpy as np
from src.simv4_cases import HZ, save, EXP
from src.simv4_manifest import digest


def records(folder):
    settings = json.loads((folder / "run.json").read_bytes())
    rows = folder / "episodes.jsonl"
    if "cases" not in settings:
        from src.simv4_cases import cases, fingerprint

        assert settings["split"] == "sector"
        settings["cases"] = cases("sector", settings["count"], settings["begin"])
        assert fingerprint(settings["cases"]) == settings["hash"]
    ids = [r["id"] for r in settings["cases"]]
    for uid, line in zip(ids, rows.read_bytes().splitlines(), strict=True):
        row = json.loads(line)
        assert row["id"] == uid
        file = folder / (uid + ".npz")
        sha = digest(file)
        for key in ("track_sha", "track_sha256", "sha256"):
            if key in row:
                assert sha == row[key]
        with np.load(file) as f:
            cmd = f["issued"] if "issued" in f else f["commands"]
            actual = f["track"][:, :6]
        assert cmd.shape == actual.shape and np.isfinite(cmd).all() and np.isfinite(actual).all()
        if "events" in row:
            windows = []
            for section in row["events"]:
                phase = section.get("phase", section.get("name"))
                if phase in ("scan", "home", "retry", "scan_ready", "rescan"):
                    continue
                a, b = section["begin"], section["end"]
                if windows and windows[-1][1] == a:
                    windows[-1][1] = b
                else:
                    windows.append([a, b])
        else:
            windows = [[0, len(cmd)]]
        assert all(0 <= a < b <= len(cmd) for a, b in windows)
        yield (
            uid,
            sha,
            [
                (np.degrees(cmd[a:b].astype(float)), np.degrees(actual[a:b].astype(float)))
                for a, b in windows
                if b - a >= 4
            ],
        )


def measure(cmd, actual):
    delta = np.diff(cmd, axis=0)

    def accel(tr):
        return np.diff(tr, n=2, axis=0)

    def rms(tr):
        return np.sqrt(np.mean(np.square(tr), axis=0))

    return dict(
        peak_step_deg=np.abs(delta).max(axis=0),
        peak_measured_step_deg=np.max(abs(np.diff(actual, axis=0)), axis=0),
        rms_d2_cmd_deg=rms(accel(cmd)),
        rms_d2_measured_deg=rms(accel(actual)),
        p95_tracking_deg=np.quantile(abs(cmd - actual), 0.95, axis=0),
        jitter_count=np.sum(
            (delta[1:] * delta[:-1] < 0) & (abs(delta[1:]) > 0.1) & (abs(delta[:-1]) > 0.1), axis=0
        ),
    )


def stats(data):
    x = np.asarray(data)
    return dict(
        p50=np.median(x, axis=0).round(5).tolist(),
        p95=np.percentile(x, 95, axis=0).round(5).tolist(),
        maximum=np.max(x, axis=0).round(5).tolist(),
    )


def table(name):
    d = OUT / name
    items = []
    track = hashlib.sha256()
    n = 0
    for uid, sha, segments in records(d):
        track.update(sha.encode())
        n += 1
        for cmd, actual in segments:
            items.append(dict(steps=len(cmd), **measure(cmd, actual)))
    keys = items[0].keys()
    return dict(
        name=name,
        n=n,
        movements=len(items),
        traces=track.hexdigest(),
        logs=digest(d / "episodes.jsonl"),
        **{k: stats([r[k] for r in items]) for k in keys},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--id", required=True)
    a = p.parse_args()
    if not __debug__ or not all(re.fullmatch("[a-z0-9_-]+", n) for n in (a.id, *a.runs)):
        raise ValueError("Имя набора")
    check(2360, 0, 120, commit=2170)
    rows = {}
    for n in a.runs:
        r = table(n)
        print(
            n,
            r["n"],
            "d2",
            r["rms_d2_cmd_deg"]["p50"],
            "rev",
            r["jitter_count"]["p50"],
            "tracking",
            r["p95_tracking_deg"]["p50"],
        )
        rows[n] = r
    path = EXP / ("motion-" + a.id + ".json")
    out = dict(
        script=digest(Path(__file__)),
        hz=HZ,
        axes=["base", "shoulder", "elbow", "wrist_flex", "wrist_roll", "gripper"],
        rule="One row per contiguous predicted movement, excluding scan, home and retry. "
        "d2 = RMS of q[t+2]-2*q[t+1]+q[t] at control rate, in degrees. "
        "jitter_count = opposing adjacent command changes, both >0.1 deg in magnitude. "
        "Do not infer torque, continuous acceleration or energy from these measurements.",
        samples=rows,
    )
    if path.exists():
        assert out == json.loads(path.read_bytes())
    else:
        save(path, out)


if __name__ == "__main__":
    main()
