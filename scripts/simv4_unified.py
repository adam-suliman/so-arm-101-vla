"""SmolVLA slots-4 с ранним поиском 3/6/9 по запястной камере. Только симулятор."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from simv4_budget import OUT, check, kit
import simv4_unified_core as c
import simv4_unified_spec as s
from simv4_unified_spec import read, digest, fingerprint
from simv4_slots_run import Ensemble

HERE = Path(__file__).resolve()


def run(sim, a):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    rows, effects, phases, files = s.verify(a)
    folder = OUT / a.run
    folder.mkdir(exist_ok=False)
    if any("quaternion_wxyz" in case for case in rows):
        (folder / "drops").mkdir()
    c.h.save(
        folder / "run.json",
        dict(
            schema="unified-1",
            args=vars(a),
            hash=fingerprint(rows),
            cases=rows,
            effects=effects,
            loss_phases=phases,
            setup=c.h.SETUP,
            cell=c.h.CELL,
            hz=c.h.HZ,
            files=files,
            command=sys.argv[1:],
            plan=digest(s.PLAN),
            lock=None if a.group == "pilot" else digest(s.CHOICE),
        ),
    )
    camera = Renderer(SO101Kinematics(), c.h.SETUP, cache_views=0, fast=True)
    client = c.live.Client(a.checkpoint)
    brief = []
    try:
        assert client.sha == s.WEIGHTS
        with (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as stream:
            for i, (case, effect, phase) in enumerate(zip(rows, effects, phases, strict=True)):
                started = time.perf_counter()
                row = c.trial(sim, case, a, camera, client, folder, effect, phase)
                row["wall"] = time.perf_counter() - started
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                brief.append(c.live.brief(row))
                print(
                    "UNIFIED",
                    i + 1,
                    case["id"],
                    effect,
                    phase,
                    row["outcome"],
                    [r["stations"] for r in row["decisions"]],
                    row["n_actions"],
                    row["returned"],
                    round(row["wall"], 3),
                    flush=True,
                )
                if not i % 8:
                    c.h.save(folder / "progress.json", c.live.stats(brief))
    finally:
        client.close()
    result = dict(
        **c.live.stats(brief),
        spec=digest(folder / "run.json"),
        rows=digest(folder / "episodes.jsonl"),
    )
    c.h.save(folder / "result.json", result)
    print("UNIFIED_DONE", a.run, result, flush=True)


def parent(a):
    if (OUT / a.run).exists():
        raise FileExistsError(OUT / a.run)
    check(7080, 4590, 1600 + a.count * 4, commit=6680)
    rows, effects, phases, files = s.verify(a)
    from simv4_slots_model import Wrist

    active = Ensemble(Wrist(a.checkpoint), a)
    assert active.sha == s.WEIGHTS
    stream = c.Stream(active, a.checkpoint, a.localization)
    try:
        check(3400, 1100, 1030, commit=2160)
        os.environ.update(SIMV4_PIPE=stream.path, SIMV4_NONCE=stream.auth.hex())
        code = kit(HERE, sys.argv[1:])
        folder = OUT / a.run
        if code or stream.errors or not (folder / "result.json").is_file():
            raise RuntimeError((code, stream.errors, stream.calls))
        result = read(folder / "result.json")
        config = read(folder / "run.json")
        assert config["files"] == files == s.files(a.localization) and config["cases"] == rows
        assert (
            config["args"] == vars(a)
            and config["effects"] == effects
            and config["loss_phases"] == phases
        )
        assert result["query_count"] == stream.calls
        s.seal(
            folder / "execution.json",
            dict(
                calls=stream.calls,
                files=files,
                model=active.sha,
                result=digest(folder / "result.json"),
                params=vars(a),
                command=sys.argv[1:],
            ),
        )
    finally:
        stream.close()


def physical(name):
    """Переиспользуем полный повтор PhysX на 21 канале из simv4_rephysics, без модели и отрисовки."""
    from simv4_unified_audit import check_run
    import simv4_rephysics

    check(3400, 0, 310, commit=2790)
    folder, _, _, _, _, result = check_run(name)
    evidence = folder / simv4_rephysics.PROOF
    checked = read(folder / "checked.json")
    assert checked["rows"] == result["rows"] and checked["spec"] == result["spec"]
    if not evidence.exists():
        code = kit(simv4_rephysics.HERE, [folder.name])
        if code or not evidence.is_file():
            raise RuntimeError(("Не завершён физический повтор", folder.name, code))
    proof = read(evidence)
    assert proof["exact"] and proof["original"] == digest(folder / "checked.json")
    assert proof["total"] == result["n"] and proof["series"] == folder.name
    assert (
        proof["movement_ticks"] == result["movement_ticks"]
        and proof["drop_ticks"] == result["drop_ticks"]
    )
    print("UNIFIED_PHYSICAL", folder.name, proof["total"], proof["matched_data"], flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true", help="Зафиксировать план до первого пилота")
    group.add_argument(
        "--run", choices=s.GROUPS, help="Отдельный физический прогон с инференсом на GPU"
    )
    group.add_argument(
        "--audit", nargs="+", metavar="GROUP", help="Повтор RGB, решений и действий на CPU"
    )
    group.add_argument(
        "--physical", nargs="+", metavar="GROUP", help="Повтор команд в чистом мире PhysX"
    )
    group.add_argument(
        "--requery",
        nargs="+",
        metavar="GROUP",
        help="Дополнительно повторить YOLO и SmolVLA на GPU",
    )
    group.add_argument(
        "--freeze",
        action="store_true",
        help="Зафиксировать локализатор проверенного пилота и передачу slots-live",
    )
    group.add_argument(
        "--report",
        action="store_true",
        help="Итоговая таблица 640 испытаний после аудита и повтора PhysX",
    )
    p.add_argument("--vision", choices=s.LOCALIZERS, help="Выбирается только для пилота")
    p.add_argument("--loss-phase", choices=tuple(c.PULSES))
    group.add_argument(
        "--demo", choices=("demo_anywhere", "demo_drop"), help="Новая серия после фиксации выбора"
    )
    p.add_argument("--name", help="Новое имя tempo-unified-demo-...")
    p.add_argument("--begin", type=int)
    p.add_argument("--count", type=int)
    p.add_argument("--effect", choices=("clean", "camera", "combined"))
    p.add_argument("--scene", type=float, nargs=5, metavar=("X", "Y", "YAW", "TX", "TY"))
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Проверки Python обязательны")
    if a.vision is not None and a.run != "pilot":
        p.error("Выбор локализатора допустим только при --run pilot")
    if not a.demo and any(
        x is not None for x in (a.name, a.begin, a.count, a.effect, a.scene, a.loss_phase)
    ):
        p.error("Для зафиксированной серии запрещено менять параметры")
    if a.demo and any(x is None for x in (a.name, a.begin, a.count)):
        p.error("Для --demo укажите --name, --begin и --count")
    if a.kit and not (a.run or a.demo):
        p.error("Служебный аргумент симулятора")
    return a


def main():
    args = arguments()
    os.environ.update(
        SIMV4_RTX_WHITE="0", SIMV4_VISION="yolo-gpu-retry-aim", NVIDIA_TF32_OVERRIDE="0"
    )
    if args.plan or args.freeze:
        check(3000, 0, 250, commit=2290)
        return s.register() if args.plan else s.freeze()
    if args.report:
        check(3100, 0, 250, commit=2440)
        from simv4_unified_report import report

        return report()
    if args.audit or args.requery:
        from simv4_unified_audit import audit

        if args.requery and len(args.requery) != 1:
            raise ValueError("Для повтора инференса на GPU запускайте по одной серии")
        for name in args.audit or args.requery:
            if args.requery:
                check(7080, 4590, 1300, commit=6680)
            else:
                check(3130, 0, 290, commit=2460)
            audit(name, requery=bool(args.requery))
        return
    if args.physical:
        for name in args.physical:
            physical(name)
        return
    if args.demo:
        a = s.demo(
            args.name,
            args.demo,
            args.begin,
            args.count,
            args.effect or "clean",
            args.scene,
            args.loss_phase or "none",
        )
    else:
        a = s.options(args.run, args.vision)
    if not args.kit:
        return parent(a)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        falling = any(part[0] == "drop" for part in a.parts)
        sim = s.drop.DropSim() if falling else Sim()
        try:
            run(sim, a)
        except BaseException:
            import traceback

            print("UNIFIED_ERROR", traceback.format_exc(), flush=True)
            raise
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
