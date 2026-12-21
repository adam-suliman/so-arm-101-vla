"""Сводка диагностических попыток. Учитываются только полные прогоны с реальным в симуляторе поиском."""

import json
from pathlib import Path
from collections import defaultdict

duplicates = []

folder = Path(__file__).resolve().parents[1] / "outputs/rabbit-sim-v4/inner_probe"
target = ["rgbwide52", "rgbflush19", "rgbflush40", "rgbflush52"]
controls = ["rgbflush4", "rgbflush33", "rgbflush64", "rgbflush76"]
groups = defaultdict(dict)
rows = []
for line in (folder / "log.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["name"] != "full":
        continue
    key = tuple(r[k] for k in ("ang", "rad", "minimum", "raise_extra"))
    if r["case"] in groups[key]:
        duplicates.append([key, r["case"], groups[key][r["case"]]["outcome"], r["outcome"]])
    else:
        groups[key][r["case"]] = r
    rows.append(r)


def pack(r):
    return {
        k: r[k]
        for k in (
            "outcome",
            "height_mm",
            "pair_steps",
            "offset_mm",
            "overlap_mm2",
            "margin_mm",
            "tcp",
        )
    }


def summary(ids):
    result = []
    for key, group in groups.items():
        if not all(name in group for name in ids):
            continue
        items = [group[name] for name in ids]
        result.append(
            dict(
                parameters=key,
                success=sum(x["success"] for x in items),
                full=sum(x["full"] for x in items),
                cases={i: pack(group[i]) for i in ids},
            )
        )
    return result


stats = dict(
    disclaimer="dev diagnostics only, privileged initial pose. First four teacher keys then last four original learned keys",
    postscan_steps=201,
    full_attempts=len(rows),
    parameter_order=["angle_deg", "radial_mm", "minimum_m", "extra_height_mm"],
    duplicates=duplicates,
    problem=summary(target),
    control=summary(controls),
)
chosen = [
    r
    for r in rows
    if r["ang"] == -130 and r["rad"] == 3 and r["minimum"] == 0.087 and r["raise_extra"] == 2
]
stats["candidate"] = {
    case: [pack(r) for r in chosen if r["case"] == case] for case in target + controls
}
for name, rr in stats["candidate"].items():
    print(name, [(j["outcome"], j["height_mm"], j["margin_mm"]) for j in rr])
(folder / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", "utf8")
print("Total", len(rows))
for part in ("problem", "control"):
    for s in stats[part]:
        print(
            part,
            s["parameters"],
            s["success"],
            s["full"],
            [x["outcome"] for x in s["cases"].values()],
        )
