"""Повтор прямой SmolVLA. Раздельные процессы CPU-поиска и политики, проверяемые архивы команд."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import os
import sys
import time

from simv4_budget import ROOT, kit, check

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))
from simv4_sought_run import read, choice, load_search, repeat, operate, evaluate

DEV = "sought-yolo-dev24"
PRIMARY = "sought-retry-first128"
FINAL = "sought-retry-final128"
FINAL_BEGIN, FINAL_COUNT = 820000, 128
EXP = ROOT / "experiments/rabbit-sim-v4"
LOCK = EXP / "sought-retry-register.json"


def need(condition, label):
    if not condition:
        raise ValueError(str(label))


def sources():
    from simv4_sought_env import sources as original
    from src.simv4_manifest import digest

    files = original("yolo", play=True)
    for label in (
        "sought_retry",
        "sought_retry_core",
        "sought_retry_audit",
        "sought_retry_register",
        "sought_audit",
        "sought_manual",
        "audit",
    ):
        p = "scripts/simv4_" + label + ".py"
        files[p] = digest(ROOT / p)
    return files


def validate_registration():
    from src.simv4_cases import cases, fingerprint

    spec = read(LOCK)
    test = spec["test"]
    need(spec["sources"] == sources() and spec["model"] == choice(), "Изменился выбранный алгоритм")
    need(
        test["begin"] == FINAL_BEGIN
        and test["count"] == FINAL_COUNT
        and test["initial"] == PRIMARY
        and test["retry"] == FINAL
        and test["hash"] == fingerprint(cases("sector", FINAL_COUNT, FINAL_BEGIN)),
        "Изменился состав теста",
    )
    return spec


def first_options(run, begin, count):
    if run == PRIMARY:
        need(
            (begin, count) == (FINAL_BEGIN, FINAL_COUNT), "Зафиксировано 128 стартов 820000–820127"
        )
        validate_registration()
    else:
        need(run.startswith("sought-retry-demo-") and run.endswith("-base"), run)
        need(
            1 <= count <= 256 and 840000 <= begin <= 900000 - count,
            "Для демонстрации номера 840000–899999",
        )


def original_data(name):
    """Записи до повтора. Метрики предыдущего опыта проверяет только аудитор, решение получает два массива."""
    from types import SimpleNamespace
    from src.simv4_manifest import digest
    from simv4_sought_env import directory, sources as original
    from simv4_sought_vision import digest as visual_hash

    d = directory(name)
    spec = read(d / "run.json")
    if spec["schema"] == "sought-manual-v1":
        from simv4_sought_manual import load as manual

        need(name.startswith("sought-retry-demo-") and name.endswith("-base"), name)
        h, cases, journal = manual(d)
    else:
        need(
            spec["schema"] == "sought-native-v1" and spec["sources"] == original("yolo", play=True),
            name,
        )
        h, cases, journal = load_search(d)
        need(
            spec["hash"] == h["hash"] and spec["scan_sha256"] == digest(d / "scan/result.json"),
            name,
        )
        if name == DEV:
            need((h["begin"], h["count"]) == (730000, 24), name)
        else:
            first_options(name, h["begin"], h["count"])
    need(
        spec["chosen"] == choice()
        and h["vision"] == "yolo"
        and h["client"]["digest"] == visual_hash("yolo"),
        name,
    )
    report = read(d / "result.json")
    need(
        report["header_sha256"] == digest(d / "run.json")
        and report["journal_sha256"] == digest(d / "episodes.jsonl"),
        name,
    )
    rows = [json.loads(line) for line in (d / "episodes.jsonl").read_bytes().splitlines()]
    need([r["id"] for r in rows] == [c["id"] for c in cases], name)
    return SimpleNamespace(
        folder=d,
        cases=cases,
        journal=journal,
        records=rows,
        identity=dict(
            name=name,
            hash=h["hash"],
            model=spec["chosen"]["sha256"],
            result_sha256=digest(d / "result.json"),
            count=len(rows),
        ),
    )


def indexes(data, pilot, name):
    from simv4_sought_retry_core import PILOT

    if data.folder.name == PRIMARY:
        need(not pilot and name == FINAL, "Проверка только всей зафиксированной серии")
    if pilot:
        need(data.folder.name == DEV, "Пилот только для разработки")
        return list(PILOT)
    return list(range(len(data.cases)))


def prefix(data, j):
    """Измеренные суставы и исходные команды. API выбора не принимает дополнительные поля."""
    import numpy as np
    from src.simv4_manifest import digest
    from simv4_sought_retry_core import judge

    uid = data.cases[j]["id"]
    f = data.folder / (uid + ".npz")
    sha = digest(f)
    need(sha == data.records[j]["sha256"], uid)
    with np.load(f, allow_pickle=False) as z:
        signal = judge(z["track"][:, :6].copy(), z["commands"])
        issued = np.vstack([z["scan_commands"], z["commands"], z["return_commands"]]).astype("f")
    return dict(id=uid, index=j, gate=signal, prior_sha256=sha), issued


def history(data, j):
    import numpy as np

    path = data.folder / (data.cases[j]["id"] + ".npz")
    with np.load(path, allow_pickle=False) as z:
        return z["initial"], np.vstack([z["scan_track"], z["track"], z["return_track"]])


def restore(sim, scene, case, commands):
    from simv4_sought_env import Episode

    env = Episode(sim, scene, case)
    env.step(commands)
    return env, lambda k=None: env.sensor(None if k is None else len(commands) + k)


def exact_restore(sim, scene, data, j, commands):
    """Повтор по журналу с учётом истории решателя. Журнал применяется лишь для сравнения."""
    import numpy as np

    uid = data.cases[j]["id"]
    origin, expected = history(data, j)
    print("RETRY_PREFIX", uid, len(commands), flush=True)
    env, sensor = restore(sim, scene, data.cases[j], commands)

    def matches():
        actual = env.archive()[1]
        if np.array_equal(env.initial, origin) and np.array_equal(actual, expected):
            return True
        diff = np.abs(np.vstack([env.initial, actual]) - np.vstack([origin, expected]))
        print(
            "RETRY_MISMATCH",
            uid,
            "first",
            int(np.flatnonzero(diff.any(axis=1))[0]),
            "max_q_pose_velocity_force",
            [float(diff[:, a:b].max()) for a, b in ((0, 6), (6, 13), (13, 19), (19, 21))],
            flush=True,
        )
        return False

    if not matches():
        # В одиночном replay меняется предыстория контактов PhysX. Восстанавливаем
        # её исходными командными последовательностями, без записи позы после reset.
        print("RETRY_RECONSTRUCT_HISTORY", uid, j, flush=True)
        sim.close()
        sim.__init__()
        if read(data.folder / "run.json")["schema"] == "sought-manual-v1":
            with np.load(data.folder / "scan" / (uid + ".npz"), allow_pickle=False) as z:
                restore(sim, scene, data.cases[j], z["commands"])
        for k in range(j):
            prior = prefix(data, k)[1]
            restore(sim, scene, data.cases[k], prior)
        env, sensor = restore(sim, scene, data.cases[j], commands)
        need(matches(), "Не воспроизводится физическая история " + uid)
    print("RETRY_PREFIX_VERIFIED", uid, flush=True)
    return env, sensor


def certify(env, data, j, issued):
    """Сверка после решений по камере. Физический префикс тождественен первой попытке."""
    import numpy as np

    controls, record = env.archive()
    count = len(issued)
    origin, first = history(data, j)
    need(
        np.array_equal(controls[:count].astype("f"), issued)
        and np.array_equal(env.initial, origin)
        and np.array_equal(record[:count], first),
        "Расхождение физического префикса " + data.cases[j]["id"],
    )
    return (
        record[count - 1],
        controls[count:],
        record[count:],
        dict(
            prefix_initial=env.initial,
            prefix_track=record[:count],
            prefix_commands=controls[:count].astype("f"),
        ),
    )


def plan(a):
    from simv4_sought_env import directory
    from simv4_sought_retry_core import RULE, NOISE

    out = directory(a.run)
    need(a.run.startswith("sought-retry-"), a.run)
    base = original_data(a.source)
    picks = indexes(base, a.pilot, a.run)
    ids = [base.cases[i]["id"] for i in picks]
    return (
        base,
        out,
        dict(
            schema="sought-retry-plan-v1",
            run=a.run,
            base=base.identity,
            ids=ids,
            picks=picks,
            pilot=a.pilot,
            guarantee="judge(measured_q6, issued_q6)",
            gate=RULE,
            model=choice(),
            noise=NOISE,
            sources=sources(),
        ),
    )


def rescan(sim, a):
    from src.simv4_cases import save
    from src.simv4_manifest import digest
    from simv4_sought_env import renderer
    from simv4_sought_retry_core import search_again
    from simv4_sought_vision import Vision
    import numpy as np

    base, out, header = plan(a)
    folder = out / "scan"
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "run.json", header)
    started = time.perf_counter()
    scene = cpu = None
    rows = []
    try:
        with (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for j in header["picks"]:
                gate, commands = prefix(base, j)
                if gate["gate"]["retry"]:
                    if cpu is None:
                        scene = renderer()
                        cpu = Vision("yolo", folder)
                    env, sensor = exact_restore(sim, scene, base, j, commands)
                    result, frames = search_again(
                        env.step, sensor, cpu, base.journal[j]["selected"]
                    )
                    print(
                        "RETRY_CAMERA",
                        gate["id"],
                        result["reason"],
                        result.get("selected"),
                        flush=True,
                    )
                    initial, issued, observed, prior = certify(env, base, j, commands)
                    path = folder / (gate["id"] + ".npz")
                    np.savez(
                        path,
                        initial=initial,
                        commands=issued.astype("f"),
                        track=observed,
                        **prior,
                        **frames,
                    )
                    gate.update(**result, sha256=digest(path))
                    del frames
                print(json.dumps(gate, allow_nan=False), file=f)
                rows.append(gate)
                print(
                    "RETRY_SCAN",
                    gate["id"],
                    gate["gate"]["reason"],
                    gate.get("reason", "no_retry"),
                    gate.get("selected"),
                    flush=True,
                )
    finally:
        if cpu:
            cpu.close()
    need(header["sources"] == sources(), "Смена алгоритма при повторном поиске")
    result = dict(
        n=len(rows),
        retry=sum(r["gate"]["retry"] for r in rows),
        confirmed=sum(r.get("selected") is not None for r in rows),
        client=cpu.hello if cpu else None,
        header_sha256=digest(folder / "run.json"),
        journal_sha256=digest(folder / "episodes.jsonl"),
        wall=time.perf_counter() - started,
    )
    save(folder / "result.json", result)
    print("RETRY_SCAN_RESULT", result, flush=True)


def load_review(name):
    from types import SimpleNamespace
    from simv4_sought_env import directory
    from src.simv4_manifest import digest

    folder = directory(name) / "scan"
    info = read(folder / "result.json")
    header = read(folder / "run.json")
    args = SimpleNamespace(run=name, source=header["base"]["name"], pilot=header["pilot"])
    data, out, expected = plan(args)
    need(
        header == expected
        and info["header_sha256"] == digest(folder / "run.json")
        and info["journal_sha256"] == digest(folder / "episodes.jsonl"),
        name,
    )
    records = [json.loads(x) for x in (folder / "episodes.jsonl").read_bytes().splitlines()]
    need([r["id"] for r in records] == header["ids"] and info["n"] == len(records), name)
    return data, out, header, records


def compare(primary, second):
    """Только скорер после остановки. Дохваты без подтверждённой попытки не дают нового успеха."""
    before = primary["complete"]
    full = primary["complete_full"]
    if second is None:
        after, strict = before, full
    else:
        retained = (
            second["returned"]
            and second["after_rest"]
            and second["after_overlap_mm2"] > 0
            and second["no_retouch"]
        )
        after = bool(second["complete"] or (before and retained))
        strict = bool(second["complete_full"] or (full and retained and second["after_inside"]))
    cell = ("kept" if after else "lost") if before else ("rescued" if after else "failed")
    return dict(
        before=before,
        before_full=full,
        after=after,
        after_full=strict,
        cell=cell,
        primary_outcome=primary["outcome"],
        home=primary["returned"] if second is None else second["returned"],
    )


def summarize(rows):
    from collections import Counter

    result = dict(
        n=len(rows),
        **{
            k: sum(bool(r[k]) for r in rows)
            for k in ("before", "before_full", "after", "after_full", "home", "retry", "started")
        },
    )
    result.update(
        matrix={
            k: sum(r["cell"] == k for r in rows) for k in ("kept", "lost", "rescued", "failed")
        },
        decided_on_success=sum(r["before"] and r["retry"] for r in rows),
        missed_failure=sum(not r["before"] and not r["retry"] for r in rows),
        outcomes=dict(Counter(r["second_outcome"] for r in rows)),
    )
    return result


def execute(sim, a):
    import numpy as np
    from src.simv4_cases import save
    from src.simv4_manifest import digest
    from simv4_client import Client
    from simv4_sought_env import renderer
    from simv4_sought_retry_core import NOISE
    from simv4_sought_core import CYCLE, bank

    base, out, header, reviews = load_review(a.run)
    started = time.perf_counter()
    save(
        out / "run.json",
        dict(schema="sought-retry-v1", plan=header, review_sha256=digest(out / "scan/result.json")),
    )
    scene = client = None
    entries = []
    try:
        with (out / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for decision in reviews:
                j = decision["index"]
                case = base.cases[j]
                key, commands = prefix(base, j)
                need(all(decision[k] == v for k, v in key.items()), key["id"])
                uid = key["id"]
                item = dict(**key, retry=key["gate"]["retry"])
                second = None
                if item["retry"]:
                    if scene is None:
                        scene = renderer()
                    file = out / "scan" / (uid + ".npz")
                    need(digest(file) == decision["sha256"], uid)
                    env, sensor = exact_restore(sim, scene, base, j, commands)
                    with np.load(file, allow_pickle=False) as z:
                        replay, last = repeat(env.step, sensor, decision, z)
                    idx = decision["selected"]
                    active = idx is not None and replay["ok"]
                    if active:
                        if client is None:
                            client = Client(header["model"]["checkpoint"], out)
                            need(client.sha == header["model"]["sha256"], "Изменились веса SmolVLA")
                        last = bank()[idx]
                    seed = NOISE + int(uid.split("-")[-1])
                    payload, profile = operate(env.step, sensor, client, last, seed, active)
                    initial, controls, observed, prior = certify(env, base, j, commands)
                    n = decision["steps"]
                    end = n + (CYCLE if active else 0)
                    reason = "search_" + decision["reason"] if idx is None else "replay_mismatch"
                    second = evaluate(
                        initial, observed[n:end], observed[end:], case["goal"], reason
                    )
                    path = out / file.name
                    np.savez(
                        path,
                        initial=initial,
                        scan_commands=controls[:n].astype("f"),
                        scan_track=observed[:n],
                        commands=controls[n:end],
                        track=observed[n:end],
                        return_commands=controls[end:].astype("f"),
                        return_track=observed[end:],
                        **prior,
                        **payload,
                    )
                    item.update(
                        sha256=digest(path),
                        scan_sha256=decision["sha256"],
                        scan_steps=n,
                        return_steps=len(observed) - end,
                        total_steps=len(observed),
                        replay=replay,
                        selected=idx,
                        started=active,
                        confirmed=idx is not None,
                        prefix_steps=len(commands),
                        prefix_exact=True,
                        second_outcome=second["outcome"],
                        **second,
                        **profile,
                    )
                else:
                    item.update(started=False, second_outcome="no_retry", queries=0, total_steps=0)
                item.update(compare(base.records[j], second))
                print(json.dumps(item, allow_nan=False), file=f)
                entries.append(item)
                if item["retry"] or len(entries) % 16 == 0:
                    save(out / "progress.json", summarize(entries))
                    print(
                        "RETRY", uid, item["cell"], item["second_outcome"], len(entries), flush=True
                    )
    finally:
        if client:
            client.close()
    need(header["sources"] == sources(), "Смена зависимостей")
    report = dict(
        **summarize(entries),
        schema="sought-retry-result-v1",
        wall=time.perf_counter() - started,
        header_sha256=digest(out / "run.json"),
        journal_sha256=digest(out / "episodes.jsonl"),
    )
    save(out / "result.json", report)
    print("RETRY_RESULT", report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--phase", required=True, choices=("initial", "rescan", "retry"))
    p.add_argument("--source", default=DEV)
    p.add_argument("--begin", type=int, default=FINAL_BEGIN)
    p.add_argument("--count", type=int, default=FINAL_COUNT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--kit", action="store_true")
    a = p.parse_args()
    a.vision = "yolo"
    os.environ.update(
        SIMV4_RTX_WHITE="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    if a.pilot and a.phase != "rescan":
        p.error("Три заранее выбранных старта задаются при повторном поиске")
    if not a.kit:
        from simv4_chunk_extra import memory_check
        from simv4_sought_env import directory

        memory_check(2400)
        d = directory(a.run)
        if a.phase == "initial":
            need(not d.exists(), d)
            first_options(a.run, a.begin, a.count)
            expected = d / "scan/result.json"
            needs = (3700, 0, 1024 + a.count * 17, 3700)
        elif a.phase == "rescan":
            need(not d.exists(), d)
            base, path, h = plan(a)
            signals = [prefix(base, i)[0] for i in h["picks"]]
            count = sum(r["gate"]["retry"] for r in signals)
            print("GATE", len(signals), "review", count, flush=True)
            expected = d / "scan/result.json"
            needs = (3700, 0, 1024 + count * 17, 3700)
        else:
            need(not (d / "run.json").exists(), d)
            base, path, h, scans = load_review(a.run)
            require_policy = any(r.get("selected") is not None for r in scans)
            expected = d / "result.json"
            needs = (5200, 3650, 1024, 5380) if require_policy else (3400, 0, 1024, 3300)
        if a.check:
            print("RETRY_READY", a.phase, a.run, needs, flush=True)
            return
        check(*needs[:3], commit=needs[3])
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not expected.is_file():
            raise RuntimeError("Не получена запись " + str(expected))
        raise SystemExit(code)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            from simv4_sought_env import setup

            setup()
            if a.phase == "initial":
                first_options(a.run, a.begin, a.count)
                from simv4_sought_scan import run as scan_series

                scan_series(sim, a)
            elif a.phase == "rescan":
                rescan(sim, a)
            else:
                execute(sim, a)
        except BaseException:
            # Kit завершает процесс в shutdown, поэтому исключение требуется вывести до него.
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            raise
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
