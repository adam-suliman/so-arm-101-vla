"""Проверяемый фотоотчёт по фактическим входам завершённого pair100. Только CPU."""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import simv4_isaac_compact as c
from simv4_isaac_compact import insist, digest, file_sha, read, save
from src.simv4_features import observed_features

CPU = c.OUT / "rx100"
HOME = c.BASE / "pair100"
RTX = c.BASE / "pair100-rgb"
OUT = c.BASE / "pair100-evidence"
VERIFY = "9b845f3ff10418662b2a196a2ee4e05107616befee27d6bd5a8ac6b8eb814fb3"
COLORS = {
    "ink": "#10273B",
    "paper": "#F6F8F8",
    "sub": "#40596B",
    "stroke": "#CCDBDF",
    "det": "#FFD95E",
    "teal": "#006C60",
}


def rows(d):
    return [json.loads(s) for s in (d / "episodes.jsonl").read_bytes().splitlines()]


def choose(cpu, rtx):
    # Первый общий вид, выбранный и для YOLO, и для policy. Исход физики на выбор не влияет.
    for i, (x, y) in enumerate(zip(cpu, rtx, strict=True)):
        a, b = x["prediction"]["estimate"], y["prediction"]["estimate"]
        if (
            a["yolo_frame"] == b["yolo_frame"] == a["frame"] == b["frame"]
            and a["goal_frame"] == b["goal_frame"]
            and a["goal_frame"] != a["frame"]
        ):
            return i
    raise ValueError("Нет общей пары наблюдений")


def font(size, bold=False):
    path = Path(os.environ["WINDIR"]) / "Fonts" / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size)


def plot(uid, i, j, rgb, info):
    width, height = 1360, 782
    paper = Image.new("RGB", (width, height), COLORS["paper"])
    draw = ImageDraw.Draw(paper)

    def label(x, y, s, size, bold=False, color="ink", anchor="la"):
        draw.text((x, y), s, font=font(size, bold), fill=COLORS[color], anchor=anchor)

    def line(x, y, x2, y2):
        draw.line((x, y, x2, y2), fill=COLORS["stroke"], width=1)

    label(32, 19, "Детекция зайца при одной позе камеры", 34, True)
    label(1328, 29, f"{uid}    /    Вид {i + 1} из 9", 19, True, "sub", "ra")
    line(32, 81, 1328, 81)
    for x, name, title in [(32, "cpu", "Программный рендер"), (688, "rtx", "NVIDIA RTX")]:
        data = info[name]
        label(x, 98, title, 23, True)
        conf = f"{data['confidence'] * 100:.1f}".replace(".", ",")
        label(x + 640, 101, f"YOLO   {conf} %", 20, True, "teal", "ra")
        img = Image.fromarray(rgb[name])
        paper.paste(img, (x, 145))
        left, top, right, bottom = map(round, data["bbox_xyxy"])
        draw.rectangle(
            (x + left - 1, 145 + top - 1, x + right + 1, 145 + bottom + 1),
            outline="#2F2812",
            width=4,
        )
        draw.rectangle(
            (x + left, 145 + top, x + right, 145 + bottom), outline=COLORS["det"], width=2
        )
        label(x, 640, "RGB     640 × 480", 17, True, "sub")
        label(x + 640, 640, "SHA-256     " + data["rgb_sha256"][:16] + "…", 17, False, "sub", "ra")
    line(32, 686, 1328, 686)
    label(32, 700, "Состояния шести суставов совпали во всех девяти точках сканирования.", 21, True)
    label(
        32,
        738,
        f"SmolVLA получила виды {i + 1} и {j + 1} для зайца и цели. Рамки YOLO показаны только в отчёте.",
        18,
        False,
        "sub",
    )
    path = OUT / "wrist-comparison.png"
    paper.save(path)
    return path


def audited_frame(folder, uid, observation, pred, index, goal_index, name):
    import cv2

    cv2.setNumThreads(1)
    with np.load(folder / (uid + "-frames.npz"), allow_pickle=False) as data:
        insist(set(data.files) == {"rgb", "q_rad"}, "Лишние поля входа")
        q, frames = data["q_rad"], data["rgb"]
    insist(
        q.shape == (9, 6)
        and q.dtype == np.float32
        and frames.shape == (9, 480, 640, 3)
        and frames.dtype == np.uint8
        and digest(q) == observation["q_sha256"]
        and digest(frames) == observation["rgb_sha256"] == pred["prediction"]["rgb_sha256"]
        and len({digest(im) for im in frames}) == 9,
        "Другая серия данных",
    )
    with np.load(folder / (uid + ".npz"), allow_pickle=False) as fp:
        scan = fp["scan_track"]
        np.testing.assert_array_equal(q, scan[fp["observations"] - 1, :6])
    e = pred["prediction"]["estimate"]
    keys = [index, goal_index]
    insist(keys == [e["frame"], e["goal_frame"]] and e["yolo_frame"] == index, "Другой ракурс")
    policy_rgb = np.stack(
        [cv2.resize(frames[k], (320, 240), interpolation=cv2.INTER_AREA) for k in keys]
    )
    feats = observed_features(e)
    actions = np.asarray(pred["prediction"]["actions"])
    insist(
        feats.shape == (2, 3) and actions.shape == (8, 6) and np.isfinite(actions).all(),
        "Входы key4",
    )
    paths = {}
    for k, subject in zip(keys, ("rabbit", "goal"), strict=True):
        path = OUT / f"{name}-{subject}.png"
        Image.fromarray(frames[k]).save(path)
        with Image.open(path) as exported:
            np.testing.assert_array_equal(np.asarray(exported), frames[k])
        paths[path.name] = file_sha(path)
    return (
        dict(
            confidence=e["yolo_conf"],
            bbox_xyxy=e["yolo_bbox"],
            rgb_sha256=digest(frames[index]),
            goal_sha256=digest(frames[goal_index]),
            scan_rgb_sha256=digest(frames),
            scan_q_sha256=digest(q),
            selected_rgb_320x240_sha256=digest(policy_rgb),
            q_selected_rad=q[keys].tolist(),
            features=feats.tolist(),
            goal=e["goal"],
            xy=e["xy"],
            outputs_sha256=digest(actions),
            png=paths,
        ),
        frames[index].copy(),
        scan,
    )


def main():
    insist(file_sha(HOME / "verify.json") == VERIFY, "Нет завершённой проверки")
    proof = read(HOME / "verify.json")
    for path, sha in proof["series_sha256"].items():
        insist(file_sha(HOME / path) == sha, "Изменилось содержимое " + path)
    sub = read(HOME / "submission.json")
    render = read(HOME / "render.json")
    insist(
        file_sha(CPU / "episodes.jsonl")
        == sub["job"]["files"][(CPU / "episodes.jsonl").relative_to(c.ROOT).as_posix()]
        and file_sha(HOME / "predict/episodes.jsonl")
        == read(HOME / "predict/result.json")["episodes_sha256"]
        and file_sha(HOME / "replay/episodes.jsonl")
        == read(HOME / "replay/result.json")["episodes_sha256"],
        "Изменены журналы",
    )
    cpu, rtx, physical = rows(CPU), rows(HOME / "predict"), rows(HOME / "replay")
    insist(len(cpu) == len(rtx) == len(physical) == 100, "Неполная серия")
    i = choose(cpu, rtx)
    uid = cpu[i]["id"]
    index = cpu[i]["prediction"]["estimate"]["frame"]
    goal = cpu[i]["prediction"]["estimate"]["goal_frame"]
    insist(
        rtx[i]["id"] == physical[i]["id"] == uid
        and physical[i]["prediction"] == rtx[i]["prediction"],
        "Не совпадает фактический прогноз",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    a, left, scan = audited_frame(CPU, uid, sub["observations"][i], cpu[i], index, goal, "cpu")
    b, right, scan2 = audited_frame(RTX, uid, render["scans"][i], rtx[i], index, goal, "rtx")
    np.testing.assert_array_equal(scan, scan2)
    track = HOME / "replay" / (uid + ".npz")
    insist(file_sha(track) == physical[i]["track_sha256"], "Изменён физический трек")
    with np.load(track, allow_pickle=False) as fp:
        np.testing.assert_array_equal(fp["scan_track"], scan)
    report = dict(
        id=uid,
        frame_zero_based=index,
        goal_frame_zero_based=goal,
        scan_shape=list(scan.shape),
        scan_sha256=digest(scan),
        verify_sha256=VERIFY,
        weights=proof["weights"],
        cpu=a,
        rtx=b,
    )
    out = plot(uid, index, goal, dict(cpu=left, rtx=right), report)
    report["figure_sha256"] = file_sha(out)
    save(OUT / "evidence.json", report)
    print("EVIDENCE", uid, index, goal, a["confidence"], b["confidence"], out)


if __name__ == "__main__":
    main()
