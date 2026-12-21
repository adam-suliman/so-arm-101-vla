"""Фиксация решения по независимой от обучения выборке direct-dev24, без чтения результатов теста."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from simv4_chunk_train import ROOT, OUT, read, sha, require
from simv4_chunk_extra import memory_check

EXP = ROOT / "experiments/rabbit-sim-v4"
RANK = ("success", "full", "lift")


def evidence(name):
    require(name.startswith("direct-dev-") and Path(name).name == name, name)
    path = EXP / (name + "-audit.json")
    obj = read(path)
    require(
        obj["name"] == name and obj["script_sha256"] == sha(ROOT / "scripts/simv4_direct_audit.py"),
        name,
    )
    result = obj["result"]
    spec = read(OUT / name / "run.json")
    args = spec["args"]
    require(
        args["handoff"] == "direct-dev24" and args["count"] == 24 and args["begin"] == 700000, name
    )
    require(
        spec["hash"] == result["seed_digest"]
        and result["run_sha256"] == sha(OUT / name / "run.json"),
        name,
    )
    require(result["trace_sha256"] == sha(OUT / name / "episodes.jsonl"), name)
    checkpoint = result["checkpoint"]
    require(checkpoint == args["checkpoint"] and Path(checkpoint).name == checkpoint, name)
    model = OUT / checkpoint
    require(result["sha256"] == spec["sha256"] == sha(model / "best.safetensors"), checkpoint)
    info = read(model / "info.json")
    require(info["schema"] == "simv4-raw-50", name)
    return dict(
        run=name,
        checkpoint=checkpoint,
        metrics={k: result[k] for k in RANK},
        sha256=result["sha256"],
        dev_digest=result["seed_digest"],
        audit_sha256=sha(path),
        adapter_info_sha256=sha(model / "info.json"),
        adapter_result_sha256=sha(model / "result.json"),
        weights=info["params"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument(
        "--seal", action="store_true", help="Создать неизменяемый выбор до итоговой проверки"
    )
    args = parser.parse_args()
    memory_check(2600)
    from simv4_direct_register import LISTING, PROTOCOL, CHOICE, verify

    plan = verify()
    require(read(PROTOCOL)["selection"]["rank_descending"] == list(RANK), "Иные критерии отбора")
    if args.seal and not CHOICE.exists():
        require(not (OUT / "direct-final128").exists(), "Сначала нужно было выбрать модель")
    require(len(set(args.runs)) == len(args.runs), "Повтор опыта")
    records = [evidence(x) for x in args.runs]
    require(
        {r["dev_digest"] for r in records} == {plan["splits"]["selection"]["case_sha256"]},
        "Неодинаковые старты",
    )
    selected = max(records, key=lambda r: tuple(r["metrics"][k] for k in RANK))
    names = [
        "scripts/simv4_native.py",
        "scripts/simv4_predict.py",
        "scripts/simv4_client.py",
        "scripts/simv4_physx.py",
        "scripts/simv4_run.py",
        "src/simv4_cases.py",
        "src/simv4_score.py",
        "src/simv4_render.py",
        "src/rabbit_sim.py",
        "src/simv4_action.py",
        "configs/rabbit_search.json",
        "configs/sim_rabbit_vla_smooth.json",
        "configs/sim_workcell.json",
        "scripts/simv4_direct_select.py",
    ]
    payload = dict(
        schema="direct-choice-v1",
        criterion=list(RANK),
        tie="first listed candidate",
        protocol_sha256=sha(PROTOCOL),
        case_list_sha256=sha(LISTING),
        dev_seeds=[53700000, 53700023],
        chosen=selected,
        candidates=records,
        runtime={p: sha(ROOT / p) for p in names},
        scope="Visible wrist sector only. Same fixed 8 cm square. One RGB, q6 and constant instruction.",
        cmd=sys.argv[1:],
    )
    print("CHOSEN", selected, flush=True)
    if args.seal:
        path = EXP / "direct-choice.json"
        if path.exists():
            require(read(path) == payload, "Выбор уже зафиксирован")
        else:
            with path.open("x", encoding="utf8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        print("SEALED", path, sha(path), flush=True)


if __name__ == "__main__":
    main()
