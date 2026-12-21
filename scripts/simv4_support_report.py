"""Аудит дополнительного отложенного теста четырёх устойчивых поз после падения."""

from pathlib import Path
import argparse
from simv4_report import EXP, OUT, inspect, read, combine, digest, seal
from src.simv4_cases import cases, fingerprint, ROOT
from simv4_protocol import SETS


def report(name, prefix, reaudit):
    selection = EXP / ("selection-" + name + ".json")
    selected = read(selection)
    fp = EXP / "supports-protocol.json"
    blueprint = read(fp)
    for path, sha in selected["files"].items():
        assert digest(ROOT / path) == sha, path
    assert selected["files"][fp.relative_to(ROOT).as_posix()] == digest(fp)
    assert not blueprint["included_in_primary"]
    assert selected["candidate"] == name
    assert digest(OUT / selected["checkpoint"] / "best.safetensors") == selected["policy_sha256"]
    spec = dict(
        blueprint["sets"]["sides_test"], begin=0, split="sides_test", mode="feedback", slip=False
    )
    rows, samples, block = inspect(OUT / (prefix + "sides"), spec, selected, reaudit)
    seeds = {z["seed"] for z in samples}
    assert len(seeds) == spec["n"] and fingerprint(samples) == spec["sha256"]
    for part, first, n in SETS.values():
        assert not seeds.intersection(z["seed"] for z in cases(part, n, first))
    for key in ("sides_demo", "sides_dev", "sides_train"):
        other = cases(key, blueprint["sets"][key]["n"])
        assert fingerprint(other) == blueprint["sets"][key]["sha256"]
        assert not seeds.intersection(z["seed"] for z in other)
    for split in ("train", "val"):
        data = read(OUT / selected["checkpoint"] / "info.json")["config"]["dataset"]
        assert not seeds.intersection(
            z["seed"] for z in read(OUT / data / (split + "-scenes.json"))["cases"]
        )
    by_support = []
    for i, source in enumerate(read(EXP / "supports.json")["templates"]):
        group = [r for r, c in zip(rows, samples, strict=True) if c["side"] == i]
        assert len(group) * 4 == len(rows)
        s = combine(group)
        by_support.append(dict(side=i, template=source, result=s))
        print(i, s["n"], s["success"], s["full"], s["feedback"]["returned"]["success"])
    return dict(
        protocol_sha256=digest(fp),
        selection_sha256=digest(selection),
        result=block,
        supports=by_support,
        report_sha256=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="primary")
    p.add_argument("--prefix", default="final-")
    p.add_argument("--reaudit", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Для проверки нужны включённые assert")
    seal(
        EXP / ("results-" + args.name + "-sides.json"), report(args.name, args.prefix, args.reaudit)
    )
