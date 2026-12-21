"""Generate, repair, select and publish SO-101 ASPIRE skills. Entire command is offline w.r.t. robot."""

import os

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import secrets
from time import perf_counter

import curriculum as env
from session import profile_for, turn
from skills import Skill, BASELINE, LIBRARY, champion, digest
from stand import RUNS, HERE, a, read, save, uid

SCHEMA = dict(
    type="object",
    additionalProperties=False,
    required=["children"],
    properties=dict(
        children=dict(
            type="array",
            items=dict(
                type="object",
                additionalProperties=False,
                required=["name", "lesson", "code", "parents"],
                properties=dict(
                    name=dict(type="string"),
                    lesson=dict(type="string"),
                    code=dict(type="string"),
                    parents=dict(type="array", items=dict(type="string")),
                ),
            ),
        )
    ),
)
PROMPT = """Offline ASPIRE Code-as-Policy evolution, SO-101 wrist camera searching for a toy rabbit.
No tools. Return exactly {width} distinct complete Python policies as children. You invent their
names, conditional logic, heuristics and lesson in Russian (<=150 characters).
Do not invent state or mutate dictionaries. s and v are strictly read-only. Keep code under 35 lines.
Mutate the supplied elite code. When two elites exist also recombine both strategies in one child.
parents must list the supplied parent IDs. Repair prior invalid attempts from errors. Do not copy
a parent verbatim. Each call is ONE search decision, invoked afresh with updated observations.
Maximize found first, then minimize mean steps + .014 * mean joint travel in degrees. Blind test
unavailable. Failures and long traces are from training. Offsets refer to mat centered at (268,40)mm.
Only a partial hint estimates the rabbit before a full pose. An aim can move to the hint.
s = sense() returns numeric fields via s['key']: pose,ik,target,hint,more,visible (extended
area),rejected (last view failed),x,y (hint or pose world mm, otherwise 0),turn (1-based),
reframes (used),pan,tilt (current degrees), elbow (goal deg), elbow_error (measured minus goal),
elbow_load (absolute raw load, 0 if unknown). v['elbow'] is each scan's target in degrees.
When episode_evidence.start.interrupted_return is present, your first scan on this recorded pose
is also tested assuming a stationary elbow for the interrupted command window. Prefer reducing
absolute error immediately. Consider load and error together.
Always choose('already',-1) on target, then choose('pick',-1) if ik.
Next if s['pose'] and IK was rejected and more, choose a different scan.
Otherwise choose('reframe',-1) only if hint (already capped), or
choose('scan',best) if more. With hint only and no more choose reframe. With neither choose('wait',-1).
Never emit stop. Waiting denotes exhaustion of the offline queue, not an actuator command.
Exactly ONE choose with literal action string and numeric ID (-1 except scan). Never repeat
an absent ID. Only loop allowed: for v in views(): iterating remaining views when more.
Fields v['id'], v['pan'], v['tilt'], v['x'], v['y'] (predicted view center mm), v['travel']
(max joint change degrees). No other calls except abs, min, max. No methods, functions, imports,
strings except dictionary keys and actions, lists, tuples, augmented assignment, powers, while or
nested loops. Single assignments, numeric scalars, if elif else, boolean/comparison and + - * /
% supported, at most 480 AST nodes. Avoid string-based action variables. No markdown.
"""


def context(episode):
    if episode is None:
        return {}
    if episode.parent.resolve() != RUNS.resolve() or not episode.name.startswith("episode-"):
        raise ValueError("Нужен ID реального эпизода")
    out = dict(episode=episode.name)
    for name in ("failure", "outcome"):
        if (episode / (name + ".json")).exists():
            out[name] = read(episode / (name + ".json"))
    decisions = episode / "system2/decisions.jsonl"
    if decisions.exists():
        rows = list(map(json.loads, decisions.read_bytes().splitlines()))
        out["decisions"] = [
            (r["action"], r["view"], r["requested"]["reason"][:160]) for r in rows[-12:]
        ]
        if rows:
            out["latest_telemetry"] = rows[-1]["state"].get("telemetry")
            out["load_checks"] = [
                r["state"].get("last_load_raw")
                for r in rows
                if r["state"].get("phase") == "load_check"
            ][-4:]
    notes = sorted(episode.glob("review-*.md"))
    if notes:
        out["review"] = notes[-1].read_text(encoding="utf-8")[:1300]
    if "failure" in out:
        from scan_evidence import tracking, gaps, startup_evidence, search_evidence

        out["sightings"] = search_evidence(episode)[-6:]
        out["start"] = startup_evidence(episode)
        fault = tracking(episode)
        out["detector_timeouts"] = gaps(episode)[:2]
        if fault:
            out["tracking"] = {k: v for k, v in fault.items() if k != "preceding"}
    return out


def breed(folder, area, elite, failures, trace, width):
    parents = []
    for item in elite:
        result = item["train"]
        hard = sorted(
            result["rows"], key=lambda r: (r["status"] != "pick", r["steps"]), reverse=True
        )[:4]
        parents.append(
            dict(
                id=item["id"],
                code=item["program"]["code"],
                metrics=result["stats"],
                restart_probe=item.get("restart_probe"),
                costly=[
                    dict(
                        offset=r["offset_mm"],
                        outcome=r["status"],
                        steps=r["steps"],
                        path=r["decisions"][:7],
                    )
                    for r in hard
                ],
            )
        )
    data = dict(
        area=area,
        elites=parents,
        repair=failures[-4:],
        episode_evidence=trace,
        views=env.menu(area, tuple(a.rad(a.VIEW))),
    )
    prompt = PROMPT.format(width=width) + json.dumps(data, ensure_ascii=False)
    if trace.get("observer"):
        prompt = (
            "Use the observer evidence and transfer feedback to improve search. Never equate "
            "a search pick with a completed transfer. Do not change motor control.\n" + prompt
        )
        dest = turn(
            prompt,
            schema=folder / "schema.json",
            isolated=folder / "astra",
            observer=True,
            stage="evolve",
        )
    else:
        dest = turn(
            prompt,
            schema=folder / "schema.json",
            isolated=folder / "astra",
            effort="medium",
            stage="evolve",
        )
    children = read(dest / "answer.md")["children"]
    return children[:width], dest.name


def evaluate_item(child, identifier, cases, area, previous, parents=None, *, start=None):
    if (
        not isinstance(child, dict)
        or not all(isinstance(child.get(k), str) for k in ("name", "lesson", "code"))
        or (parents is not None and not isinstance(child.get("parents"), list))
    ):
        raise ValueError("invalid program record")
    if parents is not None and (
        not child.get("parents") or not set(child["parents"]) <= set(parents)
    ):
        raise ValueError("missing or unknown parent ID")
    if not 0 < len(child["name"]) <= 90 or len(child["lesson"]) > 420:
        raise ValueError("name/lesson length")
    skill = Skill(child["name"], child["code"], child["lesson"])
    if skill.source in previous:
        raise ValueError("duplicate program")
    env.check_contract(skill, area)
    train = env.evaluate(skill, cases["train"], area)
    valid = env.evaluate(skill, cases["validation"], area, kinematics=True)
    replay = env.restart_probe(skill, area, start or {})
    previous.add(skill.source)
    return dict(
        id=identifier,
        program=skill.record(),
        parents=child.get("parents", []),
        train=train,
        validation=valid,
        restart_probe=replay,
    )


def test_frozen(folder, workers):
    import __main__

    frozen = read(folder / "frozen.json")
    cases = read(folder / "split.json")["test"]
    programs = frozen["programs"]
    print("FROZEN", programs["selected"]["sha256"], "· blind IK", len(cases), flush=True)
    jobs = [(item, frozen["area"], programs) for item in cases]
    # Windows spawn cannot import a main module that was supplied as standard input.
    if getattr(__main__, "__file__", "") == "<stdin>":
        env.setup()
        results = list(map(env.heldout_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=env.setup) as pool:
            results = list(pool.map(env.heldout_job, jobs))
    report = {}
    for key in programs:
        rows = [item[key] for item in results]
        report[key] = dict(stats=env.summarize(rows), rows=rows)
        print("HOLDOUT", key, report[key]["stats"], flush=True)
    save(folder / "heldout.json", report)
    return {k: v["stats"] for k, v in report.items()}


def evolve(
    area,
    episode=None,
    *,
    seed=None,
    generations=2,
    width=3,
    workers=5,
    generate=breed,
    observer=False,
    evidence=None,
):
    if (
        area not in ("visible", "mat")
        or not 2 <= generations <= 6
        or not 2 <= width <= 6
        or not 1 <= workers <= 10
    ):
        raise ValueError("area, generations 2..6, width 2..6 or workers 1..10")
    if observer:
        from observer import LIBRARY as library

        if episode is None:
            raise ValueError("Укажите эпизод Observer через --episode")
        if evidence is None:
            evidence = episode / "observer"
        if (
            not (evidence / "assessment.json").is_file()
            or not (evidence / "summary.json").is_file()
        ):
            raise ValueError("Нет оценки Observer. Сначала python launch.py --review ID")
    else:
        library = LIBRARY
        if evidence is not None or (episode and (episode / "observer").is_dir()):
            raise ValueError("Для режима Observer используйте observe --episode ID --evolve")
    library.mkdir(parents=True, exist_ok=True)
    import msvcrt

    with (library / "evolve.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        return experiment(
            area, episode, seed, generations, width, workers, generate, library, evidence
        )


def experiment(area, episode, seed, generations, width, workers, generate, library, evidence):
    if seed is None:
        seed = secrets.randbits(48)
    start = perf_counter()
    env.setup()
    folder = library / "experiments" / uid()
    folder.mkdir(parents=True)
    print("EVOLVE", area, folder, flush=True)
    history = context(episode)
    if evidence is not None:
        history["observer"] = dict(
            summary=read(evidence / "summary.json"), assessment=read(evidence / "assessment.json")
        )
    split = env.splits(seed, area)
    save(folder / "split.json", split)
    save(folder / "schema.json", SCHEMA)
    meta = dict(
        seed=seed,
        area=area,
        **profile_for("evolve", evidence is not None),
        generations=generations,
        width=width,
        episode=history,
        robot=False,
        simulation="calibrated ellipse visibility, exact hint, validation and heldout additionally use SO-101 IK",
        selection="Prefer improving recorded restart when available, then validation score, then training score. No heldout feedback.",
        files={
            f: digest((HERE / f).read_text(encoding="utf-8"))
            for f in ("skills.py", "curriculum.py", "evolve.py", "run.py")
        },
    )
    if evidence is not None:
        meta.update(pipeline="observer")
    save(folder / "meta.json", meta)
    previous = set()
    base = Skill("reference", BASELINE)
    recorded = history.get("start")
    items = [evaluate_item(base.record(), "reference", split, area, previous, start=recorded)]
    current = champion(area, library=library)
    failures = []
    if current and current.source not in previous:
        try:
            items.append(
                evaluate_item(current.record(), "incumbent", split, area, previous, start=recorded)
            )
        except ValueError as exc:
            failures.append(dict(id="incumbent", error=str(exc), code=current.code))
            save(folder / "incumbent.invalid.json", failures[0])
    for item in items:
        save(folder / (item["id"] + ".json"), item)
    lineage = []
    for g in range(generations):
        if (RUNS / "STOP").exists():
            raise InterruptedError("STOP")
        elite = sorted(items, key=env.rank, reverse=True)[:2]
        ids = [p["id"] for p in elite]
        print("GENERATION", g + 1, "parents", ids, flush=True)
        children, call = generate(folder, area, elite, failures, history, width)
        passed = 0
        for j, child in enumerate(children):
            identifier = f"g{g + 1}-{j + 1}"
            try:
                entry = evaluate_item(child, identifier, split, area, previous, ids, start=recorded)
            except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError) as exc:
                error = dict(
                    id=identifier,
                    error=str(exc)[:400],
                    code=str(child.get("code", "") if isinstance(child, dict) else "")[:2200],
                )
                failures.append(error)
                save(folder / (identifier + ".invalid.json"), error)
                print("REJECT", identifier, error["error"], flush=True)
                continue
            entry["call"] = call
            save(folder / (identifier + ".json"), entry)
            print(identifier, entry["program"]["name"], entry["train"]["stats"], flush=True)
            items.append(entry)
            passed += 1
        lineage.append(dict(generation=g + 1, elite=ids, call=call, accepted=passed))
        save(folder / "lineage.json", lineage)
    if not any(r["accepted"] for r in lineage):
        raise RuntimeError(
            "Ни одна новая программа не прошла проверку. Предыдущая версия сохранена."
        )
    # No test data reach the selection, prompt, or the next generation.
    best = max(items, key=lambda r: env.rank(r, selection=True))
    frozen = dict(
        area=area,
        winner=best["id"],
        programs=dict(reference=base.record(), selected=best["program"]),
        train=best["train"]["stats"],
        validation=best["validation"]["stats"],
    )
    if current and current.sha != base.sha:
        frozen["programs"]["incumbent"] = current.record()
    save(folder / "frozen.json", frozen)
    return finish(
        folder,
        workers,
        library,
        frozen,
        items,
        lineage,
        len(failures),
        start,
        episode,
        evidence,
        had_current=bool(current),
    )


def release_check(heldout, programs):
    """Single predeclared check after selection. Do not fit a runner-up on this split."""
    import math

    if set(heldout) != set(programs) or not {"reference", "selected"} <= set(heldout):
        raise ValueError("Incomplete holdout")
    for stats in heldout.values():
        if (
            type(stats["total"]) is not int
            or stats["total"] != 20
            or type(stats["found"]) is not int
            or not 0 <= stats["found"] <= stats["total"]
            or not math.isfinite(stats["score"])
        ):
            raise ValueError("Invalid holdout")
    pick = heldout["selected"]
    for name in ("reference", "incumbent"):
        if name not in heldout:
            continue
        base = heldout[name]
        if pick["found"] < base["found"] or pick["score"] < base["score"]:
            return dict(passed=False, regression_against=name)
    return dict(passed=True)


def finish(
    folder,
    workers,
    library,
    frozen,
    items,
    lineage,
    invalid,
    start,
    episode,
    evidence,
    *,
    had_current=False,
):
    area = frozen["area"]
    best = max(items, key=lambda r: env.rank(r, selection=True))
    if (
        best["id"] != frozen["winner"]
        or best["program"] != frozen["programs"]["selected"]
        or read(folder / "frozen.json") != frozen
        or (RUNS / "STOP").exists()
    ):
        raise RuntimeError("Frozen policy changed or STOP")
    heldout = test_frozen(folder, workers)
    if read(folder / "frozen.json") != frozen or (RUNS / "STOP").exists():
        raise RuntimeError("Frozen policy changed or STOP")
    for entry in items[1:]:
        prog = entry["program"]
        save(library / "programs" / (prog["sha256"] + ".json"), prog)
    check = release_check(heldout, frozen["programs"])
    if not check["passed"]:
        print("Без замены активного навыка · регрессия на контрольных задачах", flush=True)
    elif best["id"] != "reference":
        save(
            library / (area + ".json"),
            dict(
                area=area,
                validated=True,
                experiment=folder.name,
                sha256=best["program"]["sha256"],
                winner=best["id"],
            ),
        )
    elif evidence is not None or had_current:
        # A reference winner is also explicitly versioned when it supersedes an incumbent.
        base = Skill("reference", BASELINE)
        save(library / "programs" / (base.sha + ".json"), base.record())
        save(
            library / (area + ".json"),
            dict(
                area=area,
                validated=True,
                experiment=folder.name,
                sha256=base.sha,
                winner=best["id"],
            ),
        )
    usage = [read(f).get("usage", {}) for f in (folder / "astra").glob("*/meta.json")]
    tokens = {
        k: sum(r.get(k, 0) for r in usage)
        for k in ("input_tokens", "cached_input_tokens", "output_tokens")
    }
    summary = dict(
        release_check=check,
        winner=best["id"],
        program=best["program"]["name"],
        validation=best["validation"]["stats"],
        elapsed_s=round(perf_counter() - start, 2),
        heldout=heldout,
        usage=tokens,
        generated=sum(r["accepted"] for r in lineage),
        invalid=invalid,
        restart_probe=best["restart_probe"],
    )
    save(folder / "summary.json", summary)
    if (
        episode
        and (evidence is None or evidence == episode / "observer")
        and (episode / "evolution-pending.json").exists()
    ):
        (episode / "evolution-pending.json").unlink()
    print("SELECTED", json.dumps(summary, ensure_ascii=False), flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--episode")
    parser.add_argument(
        "--observer", action="store_true", help="Работать только с оценкой и библиотекой Observer"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    episode = RUNS / args.episode if args.episode else None
    area = "visible" if args.visible else "mat"
    if args.episode and (
        episode.resolve().parent != RUNS.resolve() or not episode.name.startswith("episode-")
    ):
        parser.error("Нужна локальная запись episode-*")
    if args.observer:
        if (
            not episode
            or episode.resolve().parent != RUNS.resolve()
            or not episode.name.startswith("episode-")
        ):
            parser.error("Укажите --episode episode-*")
        manifest = read(episode / "manifest.json")
        if manifest.get("pipeline") != "observer":
            parser.error("Укажите эпизод Observer")
        area = manifest["pickup_area"]
    evolve(
        area,
        episode,
        seed=args.seed,
        generations=args.generations,
        width=args.width,
        workers=args.workers,
        observer=args.observer,
    )
