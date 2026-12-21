"""Отбор на 20 validation-эпизодах и один тест замороженных моделей по 19 другим эпизодам."""

import argparse
import gc
import torch
from pathlib import Path
from rabbit_v3_runtime import (
    OUT,
    EXP,
    DATA,
    DEST,
    STATE,
    TASK,
    WRIST,
    OLD,
    BASE,
    SPLIT,
    digest,
    load,
    autocast,
    read,
    write,
    save_bundle,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from evaluate_h200_policy import sample_anchors, score_predictions
from train_rabbit_v3 import TOTALS, restore_weights

AXES = read(DEST / "meta/info.json")["features"]["action"]["names"]
SCALE = torch.tensor(read(DEST / "meta/stats.json")["action"]["std"], dtype=torch.float32)
HORIZONS = (1, 10, 30)
BATCH = 40
FROZEN = EXP / "selection.json"


def frames_for(part):
    test = part == "test"
    if test:
        assert FROZEN.is_file() and read(FROZEN)["split"] == digest(DEST / SPLIT)
    per = 12 if test else 6
    seed = 314159 if test else 42
    episodes = DATA[part + "_episode_indices"]
    ds = LeRobotDataset(
        DATA["dataset_id"],
        root=DEST.resolve(),
        episodes=episodes,
        video_backend="pyav",
        delta_timestamps={"action": [i / 30 for i in range(30)]},
    )
    anchors = sample_anchors(ds, episodes, per, 30)
    records = [ds[i] for _, _, i in anchors]
    anchor_meta = []
    noises = []
    for (ep, offset, _), r in zip(anchors, records):
        assert (
            not r["action_is_pad"].any()
            and int(r["frame_index"]) == offset
            and int(r["episode_index"]) == ep
        )
        assert r["task"] == TASK
        row = DATA["episodes"][ep]
        key = row["episode"] if row["dataset"] == "flora-rabbit-real-v2" else 200 + ep
        noise_seed = seed + key * 1_000_003 + offset
        noises.append(torch.randn((50, 32), generator=torch.Generator().manual_seed(noise_seed)))
        anchor_meta.append({"uid": row["uid"], "episode": ep, "frame": offset, "seed": noise_seed})
    result = {key: torch.stack([r[key] for r in records]) for key in [WRIST, STATE, "action"]}
    result["noise"] = torch.stack(noises)
    result["anchors"] = anchor_meta
    result["episode"] = torch.tensor([x["episode"] for x in anchor_meta])
    write(
        EXP / f"{part}-anchors.json",
        dict(
            split=digest(DEST / SPLIT),
            frames=anchor_meta,
            scale=SCALE.tolist(),
            axes=AXES,
            horizons=HORIZONS,
            denoise=10,
            seed=seed,
            batch=BATCH,
        ),
    )
    print(part, len(records), "anchors", flush=True)
    return result


@torch.inference_mode()
def predict(bundle, frames):
    policy, pre, post = bundle
    policy.eval()
    chunks = []
    n = len(frames["episode"])
    for start in range(0, n, BATCH):
        sl = slice(start, start + BATCH)
        state = frames[STATE][sl]
        batch = {WRIST: frames[WRIST][sl], STATE: state, "task": [TASK] * len(state)}
        policy.reset()
        with autocast():
            pred = post(policy.predict_action_chunk(pre(batch), noise=frames["noise"][sl].cuda()))
        assert pred.shape == (len(state), 50, 6) and torch.isfinite(pred).all()
        chunks.append(pred.float().cpu())
    return torch.cat(chunks)


def summarize(pred, frames, indices=slice(None)):
    return {
        str(h): score_predictions(
            pred[indices], frames["action"][indices], frames[STATE][indices], SCALE, AXES, h
        )
        for h in HORIZONS
    }


def report(pred, frames):
    episodes = frames["episode"]
    out = {"overall": summarize(pred, frames), "episodes": {}}
    for ep in episodes.unique().tolist():
        e = DATA["episodes"][ep]
        out["episodes"][e["uid"]] = summarize(pred, frames, episodes == ep)
    if episodes.min() == 85:
        out["november"] = summarize(pred, frames, episodes < 95)
        out["december"] = summarize(pred, frames, episodes >= 95)
    return out


def metric(scores):
    return scores["overall"]["30"]["moving_normalized_mae"]


def eval_saved(label, path, frames, part):
    bundle = load(path)
    pred = predict(bundle, frames)
    row = report(pred, frames)
    row.update(model=label, path=path.as_posix(), sha256=digest(path / "model.safetensors"))
    write(EXP / f"{part}-{label}.json", row)
    print(part, label, metric(row), flush=True)
    return row, pred


def validate():
    if FROZEN.exists():
        raise FileExistsError("Selection already frozen")
    for name in TOTALS:
        assert read(EXP / f"{name}.json")["finished"]
    frames = frames_for("validation")
    old, _ = eval_saved("previous", OLD, frames, "validation")
    gc.collect()
    torch.cuda.empty_cache()
    results = {}
    for name, total in TOTALS.items():
        rec = read(EXP / f"{name}.json")
        assert rec["split_sha256"] == digest(DEST / SPLIT)
        bundle = load(BASE, steps=total)
        folder = OUT / name
        best, best_score, best_pred = None, float("inf"), None
        history = []
        for step in range(500, total + 1, 500):
            path = folder / f"step-{step:06d}.safetensors"
            restore_weights(bundle[0], path)
            pred = predict(bundle, frames)
            scores = report(pred, frames)
            score = metric(scores)
            history.append(
                dict(
                    step=step,
                    moving=score,
                    mae=scores["overall"]["30"]["normalized_mae"],
                    moving10=scores["overall"]["10"]["moving_normalized_mae"],
                    november=scores["november"]["30"]["moving_normalized_mae"],
                    december=scores["december"]["30"]["moving_normalized_mae"],
                )
            )
            write(EXP / f"{name}-validation.json", history)
            if score < best_score:
                best, best_score, best_pred = step, score, pred
            print("validation", name, step, round(score, 6), "best", best, flush=True)
        restore_weights(bundle[0], folder / f"step-{best:06d}.safetensors")
        dest = folder / f"best-{best:06d}" / "pretrained_model"
        if not dest.exists():
            save_bundle(bundle, dest, {**rec, "selected_step": best, "val_moving30": best_score})
        del bundle
        gc.collect()
        torch.cuda.empty_cache()
        saved, check = eval_saved(name, dest, frames, "validation")
        # Контроль переносимости всего набора весов и процессоров.
        assert torch.allclose(check, best_pred, atol=1e-4, rtol=1e-5), (
            (check - best_pred).abs().max()
        )
        results[name] = dict(
            step=best, path=dest.as_posix(), sha256=saved["sha256"], score=metric(saved)
        )
    winner = min(results, key=lambda n: results[n]["score"])
    write(
        FROZEN,
        dict(
            split=digest(DEST / SPLIT),
            validation_anchors=digest(EXP / "validation-anchors.json"),
            criterion="min validation moving_normalized_mae, horizon 30; earliest step on ties",
            previous=dict(step=7500, path=OLD.as_posix(), sha256=old["sha256"], score=metric(old)),
            candidates=results,
            winner=winner,
        ),
    )
    print("Frozen", winner, results[winner], flush=True)


def test():
    selected = read(FROZEN)
    frames = frames_for("test")
    for label, info in {"previous": selected["previous"], **selected["candidates"]}.items():
        path = Path(info["path"])
        assert info["sha256"] == digest(path / "model.safetensors")
        result, pred = eval_saved(label, path, frames, "test")
        torch.save(
            {
                "prediction": pred,
                "state": frames[STATE],
                "target": frames["action"],
                "episode": frames["episode"],
            },
            OUT / f"test-{label}.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "test", "both", "check-val"])
    stage = parser.parse_args().stage
    if stage == "check-val":
        frames_for("validation")
    if stage in ["validation", "both"]:
        validate()
    if stage in ["test", "both"]:
        test()
