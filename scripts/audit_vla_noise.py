"""Повторные прогнозы SmolVLA на фиксированных кадрах. Исполнение действий отсутствует."""

from hashlib import sha256
import json
from pathlib import Path

from sim_rabbit_worker import policy_worker, np, torch

BASE = Path("outputs/sim/vla-cu96h0fx")
OUT = Path("experiments/rabbit-vla-audit-v1")


def detect_jumps(actions):
    return np.abs(np.diff(actions[:, :10, :5], axis=1)).max(axis=-1)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    infer, model = policy_worker()
    report = []
    predictions = {}
    for p in sorted(BASE.glob("episode-*")):
        raw = np.memmap(p / "wrist.rgb", dtype=np.uint8, mode="r").reshape(-1, 480, 640, 3)
        log = json.loads((p / "inference.json").read_bytes())
        for i in (0, 1, 2):
            item = log[i]
            rgb = raw[item["frame"]]
            assert sha256(rgb).hexdigest() == item["rgb_sha256"]
            seed = log[0]["seed"]

            def replay(image, noise):
                return np.asarray(infer(image, {"state": item["state"], "seed": noise})["actions"])

            base = replay(rgb, seed)
            same = replay(rgb, seed)
            other = replay(raw[0], seed)
            seeds = list(range(110, 122))
            actions = np.array([replay(rgb, s) for s in seeds])
            predictions[p.name + f"_{i}"] = np.concatenate([np.stack((base, same, other)), actions])
            stat = dict(
                episode=p.name,
                frame=item["frame"],
                seed=seed,
                repeated_max_abs=float(np.max(np.abs(base - same))),
                original_max_abs=float(np.max(np.abs(base - item["actions"]))) if i == 0 else None,
                first_action_axis_spread=np.ptp(actions[:, 0, :], axis=0).tolist(),
                median_arm_jump_deg=float(np.median(detect_jumps(actions))),
                mean_noise_delta_deg=float(
                    np.abs(actions[:6, :10, :5] - actions[6:, :10, :5]).mean()
                ),
                mean_image_delta_deg=float(np.abs(other[:10, :5] - base[:10, :5]).mean()),
                gripper_p10_p90=np.percentile(actions[:, 0, 5], [10, 90]).tolist(),
            )
            print(
                p.name,
                i,
                stat["original_max_abs"],
                round(stat["median_arm_jump_deg"], 2),
                np.round(stat["first_action_axis_spread"], 1),
                flush=True,
            )
            report.append(stat)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(BASE / "audit-noise.npz", **predictions)
    (OUT / "noise.json").write_text(
        json.dumps(dict(model=model, seeds=seeds, results=report), indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
