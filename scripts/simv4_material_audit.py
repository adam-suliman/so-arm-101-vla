"""Проверка парных физических серий по тензорам, пробам, полным траекториям и RGB."""

from __future__ import annotations

import argparse
import json
import math
import os
from types import SimpleNamespace

from simv4_material_run import OUT, read, safe_name, setup, options, compare_reference, cpu_guard
import simv4_material_scene as mat


def readback(folder, group, spec):
    """Проверка записанных данных против чисел протокола независимо от функций настройки сцены."""
    import numpy as np

    log = read(folder / "material.json")
    assert log["schema"] == "material-profile-1" and log["profile"] == group
    assert log["files"] == spec["files"] and log["probe_only"] == spec["probe"]
    assert log["tensors_before"] == log["tensors_after"]
    tensor = log["tensors_before"]
    scene = log["usd"]
    protocol = spec["protocol"]
    base = protocol["nominal"]
    a, b = protocol["profiles"][group]
    mass = base["mass_kg"] * a
    moment = np.array(base["inertia_kg_m2"]) * a
    ground = np.array([base["static"], base["dynamic"], base["restitution"]])
    friction = ground * [b, b, 1]
    np.testing.assert_allclose(
        [tensor["mass_kg"], scene["mass_kg"], 1.0 / tensor["inverse_kg"]], mass, rtol=2e-5
    )
    np.testing.assert_allclose(scene["inertia"], moment, rtol=1.0e-5)
    np.testing.assert_allclose(tensor["inertia_3x3"], np.diag(moment), rtol=1.0e-5, atol=5.0e-10)
    np.testing.assert_allclose(tensor["com_xyzw"][:3], 0.0, atol=1.0e-7)
    np.testing.assert_allclose(tensor["material"], friction, rtol=1.0e-5)
    np.testing.assert_allclose(scene["shell"]["properties"], friction, rtol=1.0e-5)
    np.testing.assert_allclose(scene["table"]["properties"], ground, rtol=1.0e-5)
    assert scene["table"]["material"] == mat.SHARED
    assert scene["shell"]["material"] == (mat.SHARED if b == 1 else mat.VARIANT)
    assert set(scene["layers"]) == mat.SOURCE
    assert tensor["sensor_count"] == 1 and tensor["filter_count"] == 2
    assert [h["path"] for h in scene["hands"]] == mat.PADS
    assert all(h["material"] is None for h in scene["hands"])
    mats = np.unique(np.asarray(tensor["arm_materials"]), axis=0)
    assert mats.ndim == 2 and mats.shape[1] == 3 and np.isfinite(mats).all()
    assert tensor["arm_shape_count"] == len(tensor["arm_materials"]) > 1
    probe = folder / "physics-probe.npz"
    assert mat.digest(probe) == log["witness_sha256"]
    with np.load(probe, allow_pickle=False) as data:
        free, slide, origin = (data[k] for k in ("free", "slide", "slide_origin"))
        assert free.shape == (1, 13) and slide.shape == (45, 13) and origin.shape == (7,)
        assert all(np.isfinite(x).all() for x in (free, slide, origin))
        # 0.48 N на протяжении 1/120 с. Оцениваем массу по движению в отсутствие контактов.
        m_probe = float(0.004 / float(free[0, 7]))
        assert abs(m_probe - mass) < 0.016 * mass, (group, "impulse", m_probe, mass)
        assert abs(float(free[0, 9]) + 9.81 / 120.0) < 0.002
        slide_mm = float(slide[-1, 0] - origin[0]) * 1000.0
        np.testing.assert_allclose(slide_mm, log["witness"]["slide_mm"], atol=1.0e-5)
        assert float(free[0, 7]) == log["witness"]["free_vx_m_s"]
        assert float(slide[0, 7]) == log["witness"]["slide_vx_1_m_s"]
    fixed_keys = (
        "arm_materials",
        "arm_shape_count",
        "arm_links",
        "contact_offset_m",
        "rest_offset_m",
        "com_xyzw",
    )
    fixed = {k: tensor[k] for k in fixed_keys}
    fixed.update(hands=scene["hands"], table=scene["table"])
    info = dict(
        mass_g=round(1000 * tensor["mass_kg"], 5),
        impulse_mass_g=1000 * m_probe,
        shell=tensor["material"],
        arm_materials_unique=mats.tolist(),
        vx_first_m_s=float(slide[0, 7]),
        slide_mm=slide_mm,
    )
    # Предполагаемый режим смешения по умолчанию. Это не результат трибометрии.
    if len(mats) == 1 and not scene["shell"].get("combine"):
        info["estimated_pad_pair_if_average"] = ((mats[0, :2] + friction[:2]) / 2.0).tolist()
    return fixed, info, slide


def replay_trial(folder, opts, case, row, renderer=None):
    import numpy as np
    from src.simv4_cases import reset_pose
    from src.simv4_score import score
    from simv4_online_audit import replay
    from simv4_audit import independent

    file = folder / (case["id"] + ".npz")
    assert row["id"] == case["id"] and row["track_sha256"] == mat.digest(file)
    assert row["conditions"] == {} and not row.get("intervention")
    assert not row.get("stress", {}).get("injected")
    assert np.isfinite(row["initial"]).all()
    expected = np.linalg.norm(np.asarray(row["initial"])[6:8] - reset_pose(case)[:2]) * 1000.0
    np.testing.assert_allclose(expected, row["reset_xy_drift_mm"])
    frames = 0
    if renderer is None:
        replay(folder, row, case, opts, None)
    else:
        from simv4_adaptive_audit import verify_trial

        frames = verify_trial(folder, opts, renderer, case, row)
    detail = dict(
        id=case["id"],
        seed=case["seed"],
        outcome=row["outcome"],
        rgb=frames,
        initial_center=row["initial"][6:8],
        lift=bool(row.get("lift")),
        success=bool(row["success"]),
        full=bool(row["full"]),
        returned=bool(row.get("returned")),
        reobserved=bool(row.get("reobserved")),
        regrasp=bool(row.get("regrasp")),
    )
    for key in ("completed", "completed_full"):
        detail[key] = bool(row.get(key))
        criterion = detail["full" if key == "completed_full" else "success"]
        assert detail[key] == (detail["returned"] and criterion)
    with np.load(file, allow_pickle=False) as data:
        if row["outcome"] == "reset_unstable":
            np.testing.assert_array_equal(data["reset"], row["initial"])
            assert not row["success"] and not row["full"]
            return detail
        track = data["track"]
        assert np.array_equal(data["commands"], data["issued"])
        if row["eval_from"] is None:
            assert row["outcome"] in ("unreachable", "no_search")
            assert not row["success"] and not row["full"]
        else:
            end = track[row["eval_from"] :]
            expected = score(end, case["goal"])
            independent_scores, streak = independent(end, case["goal"])
            for k, val in {**expected, **independent_scores}.items():
                if isinstance(val, (float, list)):
                    np.testing.assert_allclose(row[k], val, rtol=0.0, atol=0.001)
                else:
                    assert row[k] == val, (case["id"], k, val, row[k])
            assert row["lift"] == (streak >= 6)
            detail.update(
                distance_mm=expected["distance_mm"],
                margin_mm=expected["margin_mm"],
                max_held_ticks=streak,
                max_min_finger_force_N=float(end[:, 19:21].min(1).max()),
            )
    return detail


def compare(paired, reference):
    import numpy as np

    assert len(paired) == len(reference) and paired
    for x, y in zip(paired, reference, strict=True):
        assert x["id"] == y["id"] and x["seed"] == y["seed"]

    def effect(field):
        wins = [
            r["id"] for r, s in zip(paired, reference, strict=True) if r[field] and not s[field]
        ]
        losses = [
            r["id"] for r, s in zip(paired, reference, strict=True) if s[field] and not r[field]
        ]
        n = len(wins) + len(losses)
        p = min(
            1.0, 2.0 * sum(math.comb(n, k) for k in range(min(len(wins), len(losses)) + 1)) / 2**n
        )
        return dict(
            gained=wins,
            lost=losses,
            delta_pp=100 * (len(wins) - len(losses)) / len(paired),
            two_sided_exact_p=p,
        )

    delta = np.array([x["initial_center"] for x in paired]) - np.array(
        [x["initial_center"] for x in reference]
    )
    return dict(
        completed=effect("completed"),
        completed_full=effect("completed_full"),
        initial_body_xy_shift_max_mm=float(np.linalg.norm(delta, axis=1).max() * 1000),
    )


def verify_run(folder, group, spec, renderer):
    import numpy as np
    import simv4_adaptive as adaptive
    from simv4_audit import interval
    from src.simv4_cases import CELL, SETUP, HZ, fingerprint

    a = SimpleNamespace(**spec)
    run = read(folder / "run.json")
    options_ = options(a, group)
    assert run["args"] == vars(options_) and run["schema"] == "adaptive-1"
    assert run["cell"] == CELL and run["setup"] == SETUP and run["hz"] == HZ
    assert run["files"] == adaptive.deps(options_)
    cases = adaptive.scenes(options_)
    assert run["cases"] == cases and run["hash"] == spec["cases"] == fingerprint(cases)
    policy = read(folder / "policy.json")
    assert policy["sha256"] == run["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"]
    np.testing.assert_array_equal(adaptive.stations(), policy["views"])
    assert policy["engine"] == options_.engine and policy["checkpoint"] == "key4"
    transport = read(folder / "transport.json")
    result = read(folder / "result.json")
    assert transport["files"] == mat.digest(folder / "run.json")
    assert transport["logs"] == result["rows_sha256"] == mat.digest(folder / "episodes.jsonl")
    rows, details = [], []
    with (folder / "episodes.jsonl").open("rb") as stream:
        for case, line in zip(cases, stream, strict=True):
            row = json.loads(line)
            detail = replay_trial(folder, options_, case, row, renderer)
            details.append(detail)
            # Оставить только статистику. Диагностика модели и полные треки не копируются.
            rows.append(
                {k: v for k, v in row.items() if k not in ("events", "decisions", "initial")}
            )
    totals = adaptive.totals(rows)
    assert all(result[k] == v for k, v in totals.items())
    assert sum(r.get("queries", 0) for r in rows) == transport["n"]
    assert len(rows) == spec["count"]
    for field in ("completed", "completed_full", "returned", "full", "success", "lift"):
        assert sum(r[field] for r in details) == totals[field]
    totals.update(
        verified_rgb=sum(d["rgb"] for d in details),
        queries=transport["n"],
        completed_ci95_pct=interval(totals["completed"], len(rows)),
        completed_full_ci95_pct=interval(totals["completed_full"], len(rows)),
    )
    return totals, details


def legacy_check(prefix):
    location = OUT / safe_name(prefix)
    spec = read(location / "suite.json")
    receipt = read(location / "receipt.json")
    assert mat.digest(location / "suite.json") == receipt["suite"]
    assert spec["split"] == "dev_anywhere" and not spec["probe"]
    assert setup(SimpleNamespace(**spec)) == spec
    for key in ("reference", "baseline"):
        for f, d in receipt["runs"][key].items():
            assert d == mat.digest(OUT / (prefix + "-" + key) / f)
    match = compare_reference(OUT / (prefix + "-reference"), OUT / (prefix + "-baseline"))
    assert receipt["legacy"] == match
    return dict(run=prefix, **match)


def audit(prefix, rgb=False, pilot=None):
    import numpy as np
    import simv4_adaptive as adaptive
    from src.simv4_cases import save

    root = OUT / safe_name(prefix)
    spec = read(root / "suite.json")
    rec = read(root / "receipt.json")
    assert rec["schema"] == "material-receipt-1" and rec["suite"] == mat.digest(root / "suite.json")
    assert spec["prefix"] == prefix and spec == setup(SimpleNamespace(**spec))
    assert list(rec["runs"]) == spec["groups"]
    renderer = None
    if rgb and not spec["probe"]:
        import cv2
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        cv2.setNumThreads(1)
        renderer = Renderer(SO101Kinematics(), adaptive.SETUP, fast=True, cache_views=0)
    report = dict(
        schema="material-audit-1",
        suite=prefix,
        probe_only=spec["probe"],
        split=spec["split"],
        begin=spec["begin"],
        count=0 if spec["probe"] else spec["count"],
        cases=spec["cases"],
        receipt_sha256=mat.digest(root / "receipt.json"),
        physics={},
        scores={},
        paired={},
    )
    if pilot or "legacy" in rec:
        report["legacy"] = legacy_check(pilot or prefix)
    fixed = None
    slides, all_rows = {}, {}
    for g, entry in rec["runs"].items():
        folder = OUT / (prefix + "-" + safe_name(g))
        for filename, sha in entry.items():
            path = folder / filename
            assert path.parent == folder and mat.digest(path) == sha
        if g != "reference":
            common, summary, slides[g] = readback(folder, g, spec)
            if fixed is not None:
                assert common == fixed, "Изменились параметры стола или руки"
            fixed = common
            report["physics"][g] = summary
            print("PHYSICS_VERIFIED", g, summary, flush=True)
        if not spec["probe"]:
            score, all_rows[g] = verify_run(folder, g, spec, renderer)
            report["scores"][g] = score
            print(
                "TRAJECTORIES_VERIFIED",
                g,
                score["completed"],
                score["completed_full"],
                score["outcomes"],
                score["verified_rgb"],
                flush=True,
            )
    if "baseline" in all_rows:
        ref = all_rows["baseline"]
        report["paired"] = {
            k: compare(detail, ref)
            for k, detail in all_rows.items()
            if k not in ("reference", "baseline")
        }
    if {"baseline", "low", "high"} <= slides.keys():
        # Параметры решили численно или их изменение осталось только в описании USD?
        order = ("low", "baseline", "high")
        moved = [
            float(np.abs(slides[g][:, :3] - slides["baseline"][:, :3]).max())
            for g in ("low", "high")
        ]
        assert min(moved) > 1.0e-7, ("No measurable friction response", moved)
        vx = [report["physics"][g]["vx_first_m_s"] for g in order]
        report["slide_probe"] = dict(
            max_departure_mm=[1000.0 * d for d in moved],
            first_step_vx_low_nominal_high=vx,
            ordered_first_step=bool(vx[0] > vx[1] > vx[2]),
        )
    report["per_case"] = all_rows
    target = root / ("audit-rgb.json" if renderer else "audit.json")
    if target.exists():
        assert read(target) == report, "Уже есть другой отчёт. Исходные результаты сохранены."
    else:
        save(target, report)
    print("MATERIAL_AUDIT_COMPLETE", target, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix")
    p.add_argument("--rgb", action="store_true")
    p.add_argument(
        "--pilot", help="Имя парного пилота с группой reference для сверки с прежним режимом"
    )
    args = p.parse_args()
    if not __debug__:
        p.error("Включите assert")
    for k in (
        "PXR_WORK_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cpu_guard()
    audit(args.prefix, args.rgb, args.pilot)


if __name__ == "__main__":
    main()
