"""Экспорт просмотренных реальных попыток в новый LeRobot v3 с сохранением журнала времени."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from so101_kinematics import JOINTS

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
KEY = "observation.images.wrist"


def load_trial(directory):
    def read(file):
        return json.loads((directory / file).read_bytes())

    meta = read("plan.json")
    review = read("review.json")
    if meta["source"] != "real" or not meta["armed"] or list(JOINTS) != meta["joints"]:
        raise ValueError("Нужна физическая запись SO-101")
    if (
        meta["stage"] != "pick"
        or meta.get("pilot")
        or not review.get("released_on_target")
        or not review.get("lifted")
    ):
        raise ValueError("Нужна подтверждённая укладка")
    rows = [json.loads(line) for line in (directory / "steps.jsonl").read_bytes().splitlines()]
    raw_n = len(rows)
    if not 50 <= raw_n <= meta["count"] or [s["frame"] for s in rows] != list(range(raw_n)):
        raise ValueError("Пропуски в журнале")
    images = np.memmap(
        directory / "wrist.bgr", mode="r", dtype=np.uint8, shape=(raw_n, 480, 640, 3)
    )
    if (directory / "wrist.bgr").stat().st_size != images.nbytes:
        raise ValueError("Размер RGB")
    # Во всей выборке последняя команда — полное раскрытие над целью с выдержкой.
    n = next((i for i, r in enumerate(rows) if r["phase"] == "retreat"), raw_n)
    if (
        n == raw_n
        or not (directory / "end-release.png").exists()
        or not all(r["phase"] in ("retreat", "survey") for r in rows[n:])
    ):
        raise ValueError("Не подтверждён переход к отводу пустого захвата")
    end_note = read("failure.json") if (directory / "failure.json").exists() else None
    if end_note is not None:
        if not (review.get("post_retreat_only") or review.get("post_release_only")):
            raise ValueError("Требуется ручная проверка записи после раскрытия")
    elif raw_n != meta["count"] or read("done.json")["result"] != "complete":
        raise ValueError("Нет конца движения")
    rows = rows[:n]
    images = images[:n]
    from itertools import groupby

    if (
        [phase for phase, _ in groupby(rows, key=lambda r: r["phase"])]
        != ["align", "pregrasp", "descend", "close", "lift", "transfer", "lower", "release"]
        or any(r["phase"] != "release" or r["state"][-1] < 36 for r in rows[-12:])
        or not np.allclose(
            [r["action"] for r in rows[-12:]], dict(meta["endpoints"])["release"], atol=1e-4
        )
    ):
        raise ValueError("Не все этапы до полного раскрытия")
    time = np.array([r["time"] for r in rows])
    age = time - np.array([r["cam_time"] for r in rows])
    joints = np.array([[r["state"], r["action"]] for r in rows], np.float32)
    if (
        joints.shape != (n, 2, 6)
        or not all(np.all(np.isfinite(a)) for a in (age, time, joints))
        or not np.all(np.diff([r["cam_index"] for r in rows]) > 0)
        or not np.all(np.diff(time) > 0)
        or age.min() < 0
        or age.max() > 0.09
    ):
        raise ValueError("Несогласованное наблюдение")
    if np.max(np.diff(time)) > 0.16:
        raise ValueError("Длинная пауза, требуется пересмотр эпизода")
    # Без интерполяции поз и без выдуманных RGB. Метки оригинального времени сохраняются.
    info = dict(
        id=directory.name,
        raw=str(directory),
        task=meta["task"],
        outcome=review,
        source="real",
        calibration_sha256=meta["calibration_sha256"],
        samples=n,
        elapsed_s=float(time[-1] - time[0]),
        native_hz=float((n - 1) / (time[-1] - time[0])),
        final=rows[-1]["state"],
        raw_samples=raw_n,
        end_phase="release",
        excluded_after_release=raw_n - n,
        after_episode=end_note,
        observation=meta["observation"],
        controller_config=meta["config"],
        max_gap_s=float(np.diff(time).max()),
        max_age_s=float(age.max()),
        log_sha256=hashlib.sha256((directory / "steps.jsonl").read_bytes()).hexdigest(),
    )
    return images, joints, info


def export(sources, out):
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists() or len({p.resolve() for p in sources}) != len(sources):
        raise ValueError("Нужен новый каталог без повторов эпизодов")
    trials = [load_trial(p) for p in sources]
    names = [x + ".pos" for x in JOINTS]
    features = {
        k: {"dtype": "float32", "shape": (6,), "names": names}
        for k in ["observation.state", "action"]
    }
    features[KEY] = {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    }
    ident = "local/" + out.name
    ds = LeRobotDataset.create(
        repo_id=ident,
        root=out,
        robot_type="so101_follower",
        fps=30,
        use_videos=True,
        features=features,
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )
    try:
        for images, joints, meta in trials:
            for frame, (state, action) in zip(images, joints, strict=True):
                ds.add_frame(
                    {
                        KEY: np.ascontiguousarray(frame[:, :, ::-1]),
                        "observation.state": state,
                        "action": action,
                        "task": meta["task"],
                    }
                )
            ds.save_episode(parallel_encoding=False)
    finally:
        ds.finalize()
    ds = LeRobotDataset(ident, root=out, video_backend="pyav")
    i = 0
    for imgs, arr, meta in trials:
        for k in (0, len(arr) // 2, len(arr) - 1):
            record = ds[i + k]
            for j, key in enumerate(["observation.state", "action"]):
                np.testing.assert_allclose(record[key].numpy(), arr[k, j], atol=1e-5)
            rgb = record[KEY].numpy().transpose(1, 2, 0) * 255
            if rgb.shape != (480, 640, 3) or np.abs(rgb - imgs[k, :, :, ::-1]).mean() > 16:
                raise ValueError("Проверка RGB")
        i += len(arr)
    if len(ds) != i:
        raise ValueError("Ошибка числа кадров")
    with (out / "meta/sensor_timing.jsonl").open("x", encoding="utf8") as log:
        for ep, (_, _, info) in enumerate(trials):
            with (Path(info["raw"]) / "steps.jsonl").open(encoding="utf8") as source:
                for _ in range(info["samples"]):
                    r = json.loads(next(source))
                    log.write(
                        json.dumps(
                            dict(
                                episode=ep,
                                **{
                                    k: r[k]
                                    for k in ("frame", "time", "cam_time", "cam_index", "phase")
                                },
                            )
                        )
                        + "\n"
                    )
    (out / "meta/real_ik.json").write_text(
        json.dumps(
            dict(
                schema=1,
                controller="ik",
                source="real",
                convention="first five degrees, gripper percent, observation at t before target t",
                frames=i,
                episodes=[tr[2] for tr in trials],
            ),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    print("VERIFIED", out, i, "frames", len(trials), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    export([p.resolve() for p in args.episodes], args.output.resolve())
