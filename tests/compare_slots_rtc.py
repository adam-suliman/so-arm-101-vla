"""Численное сравнение выходов и времени двух запусков replay_slots_rtc.py. Только файлы."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_rows(folder, name):
    return [json.loads(s) for s in (folder / (name + ".jsonl")).read_bytes().splitlines()]


def stats(values):
    return dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]).round(3).tolist()))


def check_pair(sync, rtc):
    """Независимый расчёт одного шага Euler с весом 1 и расписанием EXP."""
    old = read_rows(sync, "queries")
    new = read_rows(rtc, "queries")
    assert [q["tick"] for q in old] == list(range(0, 450, 10))
    max_error = 0.0
    last = None
    for before, after in zip(old, new, strict=True):
        for field in ("tick", "rgb_sha256", "initial_sha", "features"):
            assert before[field] == after[field], (field, before["tick"])
        expected = np.asarray(before["actions"], float)
        actual = np.asarray(after["actions"], float)
        assert actual.shape == expected.shape == (50, 6)
        assert before["rtc_delay"] == 0
        d = after["rtc_delay"]
        if last is None:
            assert d == 0
        else:
            assert 1 <= d <= 4
            x = np.linspace(1.0, 0.0, 8 - d + 2)[1:-1]
            w = np.r_[np.ones(d), x * np.expm1(x) / np.expm1(1.0)][:, None]
            expected[:8] += w * (last[10:18] - expected[:8])
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-6)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        last = actual
    return dict(queries=len(old), max_error_rad=max_error)


def collect(path, names):
    values = {
        k: []
        for k in (
            "all_ms",
            "boundary_ms",
            "switch_ms",
            "wait_ms",
            "latency_ms",
            "arm_step_deg",
            "arm_second_difference_deg",
        )
    }
    for name in names:
        qs = read_rows(path / name, "queries")
        rows = read_rows(path / name, "steps")
        dt = np.diff([r["t"] for r in rows]) * 1000
        ticks = np.array([r["tick"] for r in rows])
        idx = np.flatnonzero(np.diff(ticks) != 0)
        np.testing.assert_array_equal(ticks[np.r_[0, idx + 1]], np.arange(450))
        boundary = idx[ticks[idx + 1] % 10 == 0]
        switch = idx[np.isin(ticks[idx + 1], [q["tick"] + q["rtc_delay"] for q in qs[1:]])]
        assert len(switch) == len(boundary) == 44
        values["all_ms"].extend(dt)
        values["boundary_ms"].extend(dt[boundary])
        values["switch_ms"].extend(dt[switch])
        for key in ("wait_ms", "latency_ms"):
            values[key].extend(q["timing"][key] for q in qs[1:])
        # Шестая ось в процентах, для угловой метрики берём только первые пять.
        arm = np.array([r["action"][:5] for r in rows])
        for n, key in enumerate(("arm_step_deg", "arm_second_difference_deg"), 1):
            values[key].extend(np.max(np.abs(np.diff(arm, n=n, axis=0)), axis=1))
    return dict(
        run=path.name,
        intervals=len(values["all_ms"]),
        gaps_gt_60ms=int((np.asarray(values["all_ms"]) > 60).sum()),
        joins=len(values["wait_ms"]),
        ready_before_end=values["wait_ms"].count(0),
        total_wait_ms=round(sum(values["wait_ms"]), 3),
        **{k: stats(v) for k, v in values.items()},
    )


def main():
    if not __debug__:
        raise RuntimeError("Нужны проверки Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sync", type=Path)
    parser.add_argument("rtc", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = sorted(json.loads((args.sync / "results.json").read_bytes()))
    assert names and names == sorted(json.loads((args.rtc / "results.json").read_bytes()))
    result = dict(
        world="recorded_inputs_virtual_bus",
        checks={n: check_pair(args.sync / n, args.rtc / n) for n in names},
        sync=collect(args.sync, names),
        rtc=collect(args.rtc, names),
    )
    data = json.dumps(result, indent=2, allow_nan=False)
    print(data)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(data + "\n")


if __name__ == "__main__":
    main()
