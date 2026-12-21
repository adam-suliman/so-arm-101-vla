"""Optional localized square correction. Operate in mat coordinates, upstream of any goal aim offset."""

from __future__ import annotations

from simv4_clearance_target import refine as edge_refine
import numpy as np

# 300 by 420 mm black mat and 80 by 80 mm square. In the shifted arm MatFrame subtracts its translation.
LOW = np.array([0.100, -0.170])
HIGH = np.array([0.320, 0.170])


def projected(point):
    raw = np.asarray(point, dtype=float)
    if raw.shape != (2,) or not np.isfinite(raw).all():
        raise ValueError("Ожидаются две конечные координаты в метрах")
    return np.clip(raw, LOW, HIGH)


def refine(model, frames, wrist, local):
    """After RGB6 and successful YOLO, before MatFrame.world or prepare_observation. No CLAHE or task labels."""
    corrected, info = edge_refine(model, frames, wrist, local)
    goal = projected(corrected["goal"])
    adjustment = float(np.linalg.norm(goal - corrected["goal"]) * 1000.0)
    if adjustment:
        corrected["goal"] = goal.tolist()
    return corrected, dict(
        edge=info, projection_mm=adjustment, changed=bool(adjustment or info["changed"])
    )


def assess():
    """Score only the previously cached train/dev predictions and the exact projection step."""
    from pathlib import Path
    from simv4_clearance_plan import ROOT, DOC, read, seal, digest, CENTER, HALF, GOAL

    np.testing.assert_allclose(CENTER - HALF + GOAL, LOW, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(CENTER + HALF - GOAL, HIGH, rtol=0.0, atol=1.0e-12)
    here = Path(__file__).resolve()
    sources = [
        here,
        here.with_name("simv4_clearance_target.py"),
        ROOT / "configs/sim_workcell.json",
    ]
    sets = {}
    for part in ("train", "dev"):
        path = DOC / ("square-edges-" + part + ".json")
        sources.append(path)
        raw = read(path)
        assert raw["schema"] == "mat-target-edges-1" and raw["part"] == part
        for name, sig in raw["files"].items():
            assert digest(ROOT / name) == sig
        rows = []
        for r in raw["observations"]:
            if "error" in r:
                rows.append(dict(id=r["id"], error=r["error"]))
                continue
            prior = np.array(r["origin_mm"]) * 0.001
            edge = np.array(r.get("center_mm", r["origin_mm"])) * 0.001
            actual = np.array(r["truth_mm"]) * 0.001
            np.testing.assert_allclose(actual, projected(actual), rtol=0.0, atol=1.0e-12)
            assert abs(np.linalg.norm(actual - prior) * 1000.0 - r["before_mm"]) < 1.0e-8
            assert abs(np.linalg.norm(actual - edge) * 1000.0 - r["after_mm"]) < 1.0e-8
            simple = projected(prior)
            final = projected(edge)
            row = dict(
                id=r["id"],
                original_mm=r["before_mm"],
                edge_mm=r["after_mm"],
                projection_only_mm=float(np.linalg.norm(actual - simple) * 1000.0),
                both_mm=float(np.linalg.norm(actual - final) * 1000.0),
                displacement_mm=float(np.linalg.norm(final - prior) * 1000.0),
            )
            assert row["projection_only_mm"] <= row["original_mm"] + 1.0e-8
            assert row["both_mm"] <= row["edge_mm"] + 1.0e-8
            rows.append(row)
        ok = [r for r in rows if "error" not in r]
        summary = dict(
            n=len(rows),
            detected=len(ok),
            hash_check=raw["summary"]["verified"],
            changes=sum(r["displacement_mm"] > 1.0e-8 for r in ok),
            large_changes=sum(r["displacement_mm"] > 1.0 for r in ok),
            degraded=sum(r["both_mm"] > r["original_mm"] + 1.0e-8 for r in ok),
        )
        for key in ("original_mm", "edge_mm", "projection_only_mm", "both_mm"):
            errors = np.array([r[key] for r in ok])
            summary[key] = dict(
                median=float(np.median(errors)),
                p95=float(np.percentile(errors, 95.0)),
                maximum=float(errors.max()),
                above1=int((errors > 1.0).sum()),
            )
        sets[part] = dict(summary=summary, rows=rows)
        print(part, summary)
    seal(
        DOC / "square-geometry.json",
        dict(
            schema="mat-target-geometry-1",
            sets=sets,
            files={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    assess()
