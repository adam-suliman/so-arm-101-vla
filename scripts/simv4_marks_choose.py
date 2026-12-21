"""Проверка порога появления на независимых 512 обзорах. Выбор до физического прогона."""

from pathlib import Path
import sys
import json
import argparse
import numpy as np
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save
from src.simv4_manifest import digest
from src.simv4_marks import combine, decode


def eval_net(net, folder, meta):
    import torch
    from simv4_marks_train import load

    parts = []
    for f, sha in meta["sets"]["val"]["files"]:
        assert digest(folder / f) == sha
        (x, *_), state, w = load(folder / f)
        inputs = torch.as_tensor(x, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = [net.net.read(block) for block in inputs.split(96)]
        uv, conf = [torch.cat(k, 0).cpu().numpy() for k in zip(*output)]
        arr = decode(
            uv.reshape(-1, 9, 4, 2), np.tile(state[None], (len(w), 1, 1)), net.nominal, net.weights
        )
        parts.extend(zip(arr, conf.reshape(-1, 9, 4), w))
    assert len(parts) == 512
    return parts


def measure(parts, threshold):
    errors = []
    penalty = 0.0
    misses = 0
    for xy, conf, w in parts:
        try:
            r = combine(xy, conf, minimum=(0.4, threshold))
        except ValueError:
            misses += 1
            continue
        target = 1000.0 * np.array(r["goal"])
        obj = 1000.0 * np.array(r["xy"])
        a = w[1] - w[2]
        direction = np.arctan2(-a[0], a[1])
        angle = abs(np.rad2deg((r["angle"] - direction + np.pi / 2.0) % np.pi - np.pi / 2.0))
        errors.append([np.linalg.norm(obj - w[0]), angle, np.linalg.norm(target - w[3])])
    e = np.asarray(errors)
    penalty = (np.minimum(80.0, np.sum(e * [1.0, 0.65, 0.85], axis=1)).sum() + misses * 80.0) / len(
        parts
    )
    return dict(
        miss=misses,
        threshold=threshold,
        objective=float(penalty),
        p50_p95_max=np.percentile(e, [50, 95, 100], axis=0).round(4).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    a = p.parse_args()
    mem = check(4300, 2850, 400, commit=4300)
    import torch
    from simv4_marks_net import MarksDetector

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        1800 * 2**20 / torch.cuda.get_device_properties(0).total_memory
    )
    choices = []
    index = OUT / "marks1" / "index.json"
    meta = json.loads(index.read_bytes())
    for model in ["marksnet1", "marksnet2"]:
        net = MarksDetector(OUT / model)
        items = eval_net(net, index.parent, meta)
        for t in [0.32, 0.27, 0.22, 0.17, 0.12]:
            result = measure(items, t)
            choices.append(dict(network=model, **result))
            print(
                model,
                t,
                result["miss"],
                round(result["objective"], 3),
                result["p50_p95_max"][-1],
                flush=True,
            )
        if free().get("commit", 9999) < 1400:
            raise RuntimeError("Остаток commit")
    best = min(choices, key=lambda r: (r["objective"], -r["threshold"]))
    folder = OUT / a.run
    folder.mkdir(exist_ok=False)
    store = dict(
        choices=choices,
        selected=best,
        start=mem,
        after=free(),
        validation=512,
        index=digest(index),
        criterion="mean min(80, center_mm + 0.65 axis_deg + 0.85 goal_mm), missing 80, prefer higher threshold",
        weights={k: digest(OUT / k / "best.safetensors") for k in ("marksnet1", "marksnet2")},
        script=digest(Path(__file__)),
    )
    save(folder / "choice.json", store)
    print("CHOSEN", best, flush=True)


if __name__ == "__main__":
    main()
