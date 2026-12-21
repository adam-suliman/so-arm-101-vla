"""Проверка разделения, чистых целей и наблюдений после возмущения траекторий SmolVLA."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

from simv4_budget import check, ROOT, OUT

sys.path.insert(0, str(ROOT))

from simv4_horizon_disturb import load_base, commands, disruption, XT
from simv4_audit import independent
from src.simv4_manifest import digest
from src.simv4_cases import save
import numpy as np


def audit(name):
    if not re.fullmatch("horizon-[a-z0-9_-]+", name):
        raise ValueError("Имя серии")
    d = OUT / name
    header, groups = load_base(d)
    base = OUT / header["base"]
    _, old = load_base(base)
    scale = header["args"]["scale"]
    pilot = header["args"]["pilot"]
    report = {}
    for part, records in groups.items():
        original = old[part][:8] if pilot else old[part]
        count = Counter()
        errors = []
        clean = changed = 0
        assert len(records) == len(original)
        for i, (before, after) in enumerate(zip(original, records, strict=True)):
            assert before["case"] == after["case"] and before["file"] == after["file"]
            assert before["part"] == after["part"] == part
            p, q = base / before["file"], d / after["file"]
            assert digest(p) == before["sha256"] and digest(q) == after["sha256"]
            count[after["outcome"]] += 1
            if part == "val" or not before["success"]:
                assert before == after
                clean += 1
                continue
            assert after["original"] == before["sha256"]
            with np.load(p, allow_pickle=False) as one, np.load(q, allow_pickle=False) as two:
                for k in ("f", "raw", "keys", "mode"):
                    np.testing.assert_array_equal(one[k], two[k])
                np.testing.assert_array_equal(one["commands"], two["clean_commands"])
                np.testing.assert_array_equal(two["scan"][-1], two["initial"])
                delta = disruption(after["case"]["seed"], scale)
                np.testing.assert_allclose(delta, two["bias"], atol=1.0e-10, rtol=0)
                np.testing.assert_allclose(
                    commands(one["raw"], delta), two["commands"], atol=1.0e-6, rtol=0.0
                )
                track = two["track"]
                err = np.abs(np.rad2deg(track[XT, :6] - one["track"][XT, :6]))
                if scale > 0:
                    assert err.max() > 0.1
                changed += 1
                errors.append(err)
                result, _ = independent(track, after["case"]["goal"])
                assert result["success"] == after["success"] and result["full"] == after["full"]
            if (i + 1) % 128 == 0:
                print("VERIFIED", part, i + 1, len(records), flush=True)
        assert changed + clean == len(records)
        merged = np.vstack(errors) if errors else None
        report[part] = dict(
            total=clean + changed,
            modified=changed,
            copied=clean,
            counts=dict(count),
            accepted=sum(r["success"] for r in records),
            mae_deg=merged.mean(0).round(5).tolist() if errors else None,
            p95_deg=np.percentile(merged, 95, axis=0).round(5).tolist() if errors else None,
        )
        print("GROUP", part, report[part], flush=True)
    assert not report["val"]["modified"]
    save(
        d / "disturbance-audit.json",
        dict(
            parts=report,
            scale=scale,
            sys=digest(Path(__file__)),
            reference=digest(base / "result.json"),
            source=digest(d / "result.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    if not __debug__:
        raise ValueError("Необходимы assert")
    check(2350, 0, 128, commit=2290)
    audit(parser.parse_args().name)
