"""Сопоставление записей, воспроизведения команд на стенде и полного инференса в LeIsaac."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_so101_drives import read, dump, paired, spacing, rms, CACHE, DEST, REF


def describe(s, valid):
    d1, d2 = [spacing(s, valid, n) for n in (1, 2)]
    peak = np.max(np.abs(d2[:, :5]), axis=1)
    return dict(
        arm_speed_rms=rms(d1[:, :5]),
        arm_d2_rms=rms(d2[:, :5]),
        grip_d2_rms=rms(d2[:, 5]),
        p99_arm_d2=float(np.percentile(peak, 99)),
        max_arm_d2=float(peak.max()),
        above_one_deg=int(np.sum(peak > 1)),
        transitions=len(peak),
    )


def real_replay(folder):
    src = dict(np.load(CACHE / "motion.npz"))
    modes = read(folder / "grid.json")
    assert modes and all(k in {"stock", "fitted", "capped", "soft", "offset"} for k in modes)
    summary = {}
    for part in ("train", "val", "test"):
        trials = {}
        for mode in modes:
            pred, state, action, valid = paired(src, folder / (mode + ".npz"), part)
            diff = pred - state
            mae = np.abs(diff[valid])
            vel = np.abs(spacing(diff, valid, 1))
            trials[mode] = dict(
                **describe(pred, valid),
                angular_mae=float(mae[:, :5].mean()),
                angular_p50=float(np.median(mae[:, :5])),
                angular_p95=float(np.percentile(mae[:, :5], 95)),
                velocity_mae_deg_s=float(vel[:, :5].mean() * 30),
                mae_by_joint=mae.mean(0).tolist(),
                grip_mae_pct=float(mae[:, 5].mean()),
            )
        summary[part] = dict(
            episodes=len(state),
            frames=int(valid.sum()),
            measured=describe(state, valid),
            command=describe(action, valid),
            **trials,
        )
    return summary


def frozen(folder):
    results = {}
    for mode in ("stock", "fitted"):
        data = np.load(folder / (mode + ".npz"))
        for suffix in ["raw", "smooth"]:
            y = data["pred"][np.char.endswith(data["uid"], suffix)]
            assert y.shape == (3, 600, 6)
            results[mode + "_" + suffix] = describe(y, np.ones(y.shape[:2], bool))
    return results


def rollouts(directory):
    manifest = read(directory / "run.json")
    ref = read(REF / "run.json")
    assert len(manifest["runs"]) == 3
    assert ref["model_sha256"] == manifest["model_sha256"] and ref["config"] == manifest["config"]
    assert ref["scene"] == manifest["scene"]
    assert all(
        v == manifest["setup"][key] for key, v in ref["setup"].items() if key != "sim_zero_deg"
    )
    rows = []
    series, targets, raw, scan = [], [], [], []
    for r, prev in zip(manifest["runs"], ref["runs"]):
        assert r["reset"] == prev["reset"] and r["seed"] == prev["seed"] and r["fps"] == 30
        assert r["handoff"] is not None and r["policy_steps"] == 600
        path = directory / r["id"]
        records = [json.loads(b) for b in (path / "trajectory.jsonl").read_bytes().splitlines()]
        start = r["handoff"]
        phase = records[start:]
        assert all(b["phase"] == "policy" for b in phase)
        y = np.array([b["state"] for b in phase])
        series.append(y)
        raw.append(np.array([b["raw_action"] for b in phase]))
        cmd = np.rad2deg([b["target_rad"] for b in phase])
        cmd[:, 5] = (
            100
            * (cmd[:, 5] - manifest["setup"]["gripper_deg"][0])
            / np.ptp(manifest["setup"]["gripper_deg"])
        )
        targets.append(cmd)
        scan.extend(np.diff([row["state"][:5] for row in records[:start]], n=2, axis=0))
        if "motion" in manifest["setup"]:
            m = manifest["setup"]["motion"]
            u = np.rad2deg([b["target_rad"] for b in records[start - 2 :]])
            for j, name in enumerate(("speed_deg", "acceleration_deg"), start=1):
                assert np.all(
                    np.max(np.abs(np.diff(u, n=j, axis=0)), axis=0) <= np.array(m[name]) + 1e-6
                )
        step = np.abs(np.diff(y[:, :5], n=2, axis=0)).max(axis=1).argmax()
        airborne = np.where(np.array([b["bottom_mm"] for b in phase]) > 10)[0]
        spans = np.split(airborne, np.where(np.diff(airborne) > 1)[0] + 1)
        rows.append(
            dict(
                id=r["id"],
                handoff=start,
                seed=r["seed"],
                calls=r["model_calls"],
                detector_conf=phase[0]["boxes"][0][4],
                lifted=r["lifted_10mm"],
                success=r["success"],
                highest_bottom_mm=r["max_bottom_mm"],
                frames_over_10mm=len(airborne),
                longest_over_10mm=max(map(len, spans)),
                initial_distance_mm=phase[0]["distance_mm"],
                final_distance_mm=r["final"]["distance_mm"],
                closest_mm=min(b["distance_mm"] for b in phase),
                placed_frames=sum(b["placed"] for b in phase),
                peak_step=int(step + 1),
                peak_time_s=(start + int(step) + 1) / 30,
                **describe(y[None], np.ones((1, len(y)), bool)),
            )
        )

    def combine(items):
        arr = np.stack(items)
        return describe(arr, np.ones(arr.shape[:2], bool))

    return dict(
        folder=directory.name,
        trials=rows,
        search_d2_rms=rms(np.array(scan)),
        policy_raw=combine(raw),
        sent=combine(targets),
        observed=combine(series),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("bench", "frozen", "fitted", "capped"):
        p.add_argument(opt, type=Path)
    p.add_argument("--soft", type=Path)
    p.add_argument("--offset", type=Path)
    p.add_argument("--confirm", type=Path)
    p.add_argument("--fresh", type=Path)
    opt = p.parse_args()
    report = dict(
        bench=opt.bench.name,
        frozen=opt.frozen.name,
        replay=real_replay(opt.bench),
        identical_forecasts=frozen(opt.frozen),
        vla={},
    )
    if opt.confirm:
        grid = read(opt.confirm / "grid.json")
        for key in ("soft", "offset"):
            setup = read(DEST / (key + ".json"))
            assert dict(setup["drives"], zero=setup["sim_zero_deg"]) == grid[key]
        report.update(confirmation=opt.confirm.name, confirmation_replay=real_replay(opt.confirm))
    if opt.fresh:
        setup = read(DEST / "offset.json")
        assert setup == read(DEST.parents[1] / "configs/sim_rabbit_vla_smooth.json")
        assert (
            dict(setup["drives"], zero=setup["sim_zero_deg"])
            == read(opt.fresh / "grid.json")["offset"]
        )
        report.update(fresh=opt.fresh.name, fresh_replay=real_replay(opt.fresh))
    for key, path in [
        ("before", REF),
        ("fitted", opt.fitted),
        ("capped", opt.capped),
        ("soft", opt.soft),
        ("offset", opt.offset),
    ]:
        if path is None:
            continue
        if key != "before":
            assert read(path / "run.json")["setup"] == read(
                DEST / (("profile" if key == "fitted" else key) + ".json")
            )
        entry = rollouts(path)
        report["vla"][key] = entry
        print(key, entry["observed"])
    dump(DEST / "metrics.json", report)


if __name__ == "__main__":
    main()
