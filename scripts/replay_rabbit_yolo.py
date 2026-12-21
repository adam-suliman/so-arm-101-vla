"""Записать предсказания выбранной YOLO26s на полных отложенных эпизодах."""

import json
from pathlib import Path
from time import perf_counter

from scripts.evaluate_rabbit_yolo import (
    CFG,
    EXP,
    RUNS,
    SOURCE,
    cv2,
    frozen,
    infer,
    np,
    save,
    sources,
    torch,
)

REVIEW = Path(".cache/rabbit-review")


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    lock, model = frozen()
    rows, _ = sources()
    by_uid = {e["uid"]: e for e in json.loads((REVIEW / "episodes.json").read_bytes())}
    reports = []
    for uid in CFG["video_episodes"]:
        e = by_uid[uid]
        session = uid.split(":")[0]
        members = [r for r in rows if r["uid"].split(":")[0] == session]
        if (
            e["excluded"]
            or e["split"] != "test"
            or not members
            or {r["split"] for r in members} != {"test"}
            or e["source"] != "real"
            or not e["archive"]
        ):
            raise ValueError(f"Эпизод не отложен {uid}")
        check = {int(r["frame_index"]): r["file"] for r in members if r["uid"] == uid}
        video = REVIEW / "raw" / e["dataset"] / e["video"]
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.001:
            raise ValueError(video)
        frames, times = [], []
        for _ in range(e["video_start"]):
            if not cap.grab():
                raise ValueError(uid)
        for i in range(e["count"]):
            ok, bgr = cap.read()
            if not ok or bgr.shape != (480, 640, 3):
                raise ValueError((uid, i))
            if i in check and not np.array_equal(
                cv2.imread(str(SOURCE / "images" / check[i])), bgr
            ):
                raise ValueError(f"Кадры исходника и эпизода расходятся {uid} {i}")
            start = perf_counter()
            boxes = infer(model, bgr, lock["variant"], lock["threshold"])
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
            if not (boxes[:, 4] >= lock["threshold"]).all():
                raise ValueError("Применён неверный порог")
            frames.append(boxes[:, :5].tolist())
        cap.release()
        stem = f"rabbit-{session[-6:]}-e{e['episode']:02d}"
        result = dict(
            uid=uid,
            split=e["split"],
            name=stem,
            weights_sha256=lock["sha256"],
            variant=lock["variant"],
            threshold=lock["threshold"],
            frames=len(frames),
            fps=30,
            duration_s=round(len(frames) / 30, 3),
            with_detection=sum(bool(f) for f in frames),
            multiple=sum(len(f) > 1 for f in frames),
            p50_ms=round(float(np.median(times[5:])), 3),
            p95_ms=round(float(np.percentile(times[5:], 95)), 3),
            video=video.as_posix(),
            video_start=e["video_start"],
            checked_frames=sorted(check),
        )
        save(RUNS / (stem + ".json"), {**result, "predictions": frames})
        reports.append(result)
        print(result, flush=True)
    save(EXP / "replay.json", reports)


if __name__ == "__main__":
    main()
