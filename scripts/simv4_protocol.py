"""Фиксация наборов до выбора по тестовым результатам. Существующие назначения неизменяемы."""

import argparse
import hashlib
import json
import sys
from simv4_budget import OUT, ROOT

sys.path.insert(0, str(ROOT))
from src.simv4_cases import cases, EXP, fingerprint

# Разработческие примеры и сравнение на видимой фигуре под этот протокол не попадают.
SETS = {
    "random": ("test", 0, 256),
    "anywhere": ("test_anywhere", 0, 384),
    "fixed": ("fixed_test", 0, 128),
    "edge": ("edge", 0, 48),
    "flush": ("test_flush", 0, 192),
    "near": ("near", 0, 48),
    "loop": ("test_anywhere", 20000, 256),
    "slip": ("test", 10000, 192),
}
GROUPS = {
    "ordinary": ["random", "anywhere"],
    "fixed": ["fixed"],
    "stress": ["edge", "flush", "near"],
    "with_return": ["loop"],
    "loss_recovery": ["slip"],
}


def protocol():
    seen = set()
    sets = {}
    for key, (split, begin, n) in SETS.items():
        data = cases(split, n, begin)
        ids = {c["seed"] for c in data}
        assert len(ids) == n and not ids & seen
        seen.update(ids)
        sets[key] = dict(
            split=split,
            begin=begin,
            n=n,
            sha256=fingerprint(data),
            mode="feedback" if key in ["loop", "slip"] else "learned",
            slip=key == "slip",
        )
    for name, prior in json.loads((EXP / "benchmark.json").read_bytes())["splits"].items():
        group = next((s for s in sets.values() if s["split"] == name and s["begin"] == 0), None)
        if group:
            assert prior["sha256"] == group["sha256"] and prior["count"] == group["n"]
    for name, prior in json.loads((EXP / "wide.json").read_bytes()).items():
        group = next((s for s in sets.values() if s["split"] == name and s["begin"] == 0), None)
        if group:
            assert prior["sha256"] == group["sha256"] and prior["n"] == group["n"]
    assert len(seen) == 1504
    return dict(
        sets=sets,
        groups=GROUPS,
        counts_including_reset=True,
        all=len(seen),
        scoring="Both contacts >0.005 N, closed fingers, lowest point above 20 mm for 0.2 s. "
        "After release, no contact, open jaw, stable positive overlap for final second. "
        "Full requires all projected vertices inside for the same second.",
        primary="ordinary",
        threshold_percent=90,
        selection="Only development splits and training validation can inform model selection. "
        "Use all cases. Never exclude a failed grasp, unsuccessful perception, or unstable reset. "
        "Simulated grasp and release are mandatory even if object starts on goal.",
    )


def seal(path, spec):
    if path.exists():
        assert json.loads(path.read_bytes()) == spec, path
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    print(path.relative_to(ROOT), hashlib.sha256(path.read_bytes()).hexdigest())


def select(args):
    from src.simv4_manifest import files, digest
    from types import SimpleNamespace

    fp = EXP / "protocol.json"
    source = {}
    for mode in ("learned", "feedback"):
        source.update(
            files(SimpleNamespace(mode=mode, checkpoint=args.checkpoint, vision=args.vision))
        )
    # Дополнительная серия с четырьмя опорами зафиксирована отдельно от основного теста.
    side_plan = EXP / "supports-protocol.json"
    side = json.loads(side_plan.read_bytes())
    source.update(
        files(
            SimpleNamespace(
                mode="feedback", split="sides_test", checkpoint=args.checkpoint, vision=args.vision
            )
        )
    )
    source[side_plan.relative_to(ROOT).as_posix()] = digest(side_plan)
    assert not side["included_in_primary"] and side["template_sha256"] == digest(
        EXP / "supports.json"
    )
    side_test = cases("sides_test", side["sets"]["sides_test"]["n"])
    assert side["sets"]["sides_test"]["sha256"] == fingerprint(side_test)
    parent = OUT / args.checkpoint
    info = json.loads((parent / "info.json").read_bytes())
    used = set()
    for part in ("train", "val"):
        exp = OUT / info["config"]["dataset"] / (part + "-scenes.json")
        samples = json.loads(exp.read_bytes())["cases"]
        assert len(samples) == len(set(c["seed"] for c in samples))
        assert not {c["seed"] for c in samples} & used
        used.update(c["seed"] for c in samples)
        source[exp.relative_to(ROOT).as_posix()] = digest(exp)
    for split, begin, n in SETS.values():
        assert not {c["seed"] for c in cases(split, n, begin)} & used
    reserved = used | {
        c["seed"] for split, begin, n in SETS.values() for c in cases(split, n, begin)
    }
    assert not {c["seed"] for c in side_test} & reserved
    measured = {}
    for name in args.dev:
        folder = OUT / name
        run = json.loads((folder / "run.json").read_bytes())
        assert run["args"]["split"].startswith(("dev", "fixed_dev"))
        assert run["args"]["checkpoint"] == args.checkpoint and run["args"]["vision"] == args.vision
        audit = folder / "audit.json"
        record = json.loads(audit.read_bytes())
        assert record["logs_sha256"] == digest(folder / "episodes.jsonl")
        measured[name] = dict(
            audit_sha256=digest(audit),
            n=record["n"],
            full=record["full"],
            success=record["success"],
        )
    assert measured
    weight = digest(parent / "best.safetensors")
    assert weight == json.loads((parent / "result.json").read_bytes())["weights_sha256"]
    spec = dict(
        version=1,
        protocol_sha256=digest(fp),
        vision=args.vision,
        checkpoint=args.checkpoint,
        policy_sha256=weight,
        files=source,
        evidence=measured,
        candidate=args.seal,
    )
    assert args.seal.replace("-", "").replace("_", "").isalnum()
    seal(EXP / ("selection-" + args.seal + ".json"), spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seal")
    ap.add_argument("--checkpoint")
    ap.add_argument("--vision")
    ap.add_argument("--dev", nargs="+")
    a = ap.parse_args()
    seal(EXP / "protocol.json", protocol())
    if a.seal:
        if not a.dev or not a.checkpoint or not a.vision:
            ap.error("Укажите --dev, --checkpoint и --vision")
        select(a)
