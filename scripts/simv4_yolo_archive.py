"""Сопоставление архивных RTX handoff и их CPU-реконструкций на двух порогах.

Кадры уже отобраны старым детектором. Это проверка согласия, не независимая
оценка полноты поиска на RTX.
"""

from itertools import islice
from simv4_yolo_eval import Calibration, detector, ROOT, OUT, WRIST, stats, budget, write
from src.simv4_wrist import _camera, _project, _UP
import cv2
import hashlib
import json
import numpy as np

SRC = ROOT / "outputs/sim/vla-ir9vav0j"
PAIR = ROOT / "outputs/rabbit-sim-v4-render"
LEVELS = (0.70, 0.25)


def log(path):
    return json.loads(path.read_bytes())


def inference(model, q, image):
    frames = [(q, image)]
    y = detector.predict(image)
    detections = detector.decode(y, 0.25)
    row = dict(
        maximum=float(y[0, 4].max()),
        rgb_sha256=hashlib.sha256(image).hexdigest(),
        detections=detections,
    )
    for t in LEVELS:
        try:
            hit = detector.associate(
                model, frames, WRIST, [(0, detections)], target=False, confidence=t
            )
        except ValueError as exc:
            if str(exc) not in ("yolo_missing", "yolo_unmatched", "rabbit_missing"):
                raise
            row[str(t)] = {"error": str(exc)}
        else:
            row[str(t)] = {"result": hit}
    return row


def assess(data, q, model, state):
    center = np.array(state["center_m"])
    u, v = _project((center - _UP) * 1000.0, _camera(model, q, WRIST))
    for t in LEVELS:
        entry = data[str(t)]
        boxes = [b for b in data["detections"] if b["score"] > t]
        entry["detections"] = len(boxes)
        entry["contains_center"] = any(
            bool(x0 <= u <= x1 and y0 <= v <= y1) for x0, y0, x1, y1 in (b["xyxy"] for b in boxes)
        )
        if "result" in entry:
            hit = entry["result"]
            entry["xy_mm"] = float(1000.0 * np.linalg.norm(hit["xy"] - center[:2]))
            entry["previous_iou"] = float(detector.iou(hit["yolo_bbox"], state["boxes"][0][:4]))


def summarize(records, tag):
    rows = [r[tag] for r in records]
    out = dict(score=stats([r["maximum"] for r in rows]))
    for t in LEVELS:
        entries = [r[str(t)] for r in rows]
        ok = [e for e in entries if "result" in e]
        out[str(t)] = dict(
            detected=sum(e["detections"] > 0 for e in entries),
            associated=len(ok),
            center_in_box=sum(e["contains_center"] for e in entries),
            xy_mm=stats([e["xy_mm"] for e in ok]),
            previous_iou=stats([e["previous_iou"] for e in ok]),
        )
    return out


def main():
    print("START", budget(True), flush=True)
    model = Calibration()
    run = log(SRC / "run.json")
    previous = run["config"]
    desc = log(detector.EXP / "export.json")
    if previous["detector"]["trained_weights"] != desc["profile"]["weights"]:
        raise RuntimeError("Changed profile")
    if previous["gate"]["min_confidence"] != 0.7:
        raise RuntimeError("Changed search setting")
    pairs = log(PAIR / "validation.json")["episodes"]
    rows = []
    for i in range(1, 21):
        episode = SRC / f"episode-{i:02d}"
        handoff = log(episode / "result.json")["handoff"]
        with (episode / "trajectory.jsonl").open("rb") as trace:
            state = json.loads(next(islice(trace, handoff, handoff + 1)))
        if state["frame"] != handoff or state["confirmations"] < 3 or len(state["boxes"]) != 1:
            raise RuntimeError("Handoff mismatch")
        q = np.array(state["q_rad"])
        size = 480 * 640 * 3
        with (episode / "wrist.rgb").open("rb") as f:
            f.seek(handoff * size)
            image = np.frombuffer(f.read(size), dtype=np.uint8).reshape((480, 640, 3))
        if hashlib.sha256(image).hexdigest() != state["yolo_rgb_sha256"]:
            raise RuntimeError("Mismatched archival RGB")
        meta = next(p for p in pairs if p["episode"] == i)
        if meta["frame"] != handoff or not np.allclose(q, meta["q_rad"], atol=1.0e-7):
            raise RuntimeError("CPU replay pose mismatch")
        cpu = cv2.cvtColor(cv2.imread(str(PAIR / f"cpu{i}.png")), cv2.COLOR_BGR2RGB)
        old = state["boxes"][0][4]
        row = dict(
            id=episode.name,
            frame=handoff,
            original_score=old,
            rtx=inference(model, q, image),
            cpu=inference(model, q, cpu),
        )
        for key in ("rtx", "cpu"):
            assess(row[key], q, model, state)
        rows.append(row)
        if not i % 5:
            print("PAIRS", i, budget(), flush=True)
    diff = np.array([r["rtx"]["maximum"] - r["cpu"]["maximum"] for r in rows])
    comp = dict(
        onnx=desc["sha256"],
        rtx=summarize(rows, "rtx"),
        cpu=summarize(rows, "cpu"),
        previous=stats([r["original_score"] for r in rows]),
        abs_score_shift_from_archive=stats(
            [abs(r["rtx"]["maximum"] - r["original_score"]) for r in rows]
        ),
        rtx_minus_cpu=stats(diff),
        rtx_higher=int(np.sum(diff > 0)),
        budget=budget(),
    )
    write(
        OUT / "archive.json",
        dict(
            source=SRC.relative_to(ROOT).as_posix(),
            note="Selection by earlier YOLO at .70, single-frame agreement only",
            summary=comp,
            rows=rows,
        ),
    )
    print("SUMMARY", json.dumps(comp))


if __name__ == "__main__":
    main()
