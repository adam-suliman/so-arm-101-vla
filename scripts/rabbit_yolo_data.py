"""Проверенные оригиналы и метки vla → YOLO, две версии предобработки."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import cv2

SOURCE = Path("datasets/rabbit-search-v1")
ROOT = Path("datasets/rabbit-yolo-v1")
EXP = Path("experiments/rabbit-yolo-v1")
RUNS = Path("outputs/rabbit-yolo-v1")
BOXES = "85b3f9dc234a6c323d0e8c77c1614413c25d12299e23345b88b8eb5e58b1f2c4"
MANIFEST = "631149adefcf08fcb6ea1d9726f3b04ddd3a8c54648d98618078e0f3c8d9a239"
SERVER_ZIP = "6bcd441728771ad5709c7143d3e26cbd99171d8248a28732c1481bf4aaf73661"
YAML = "train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: flora_rabbit\n"
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(bgr, variant):
    if variant == "rgb":
        return bgr
    if variant != "clahe":
        raise ValueError(variant)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    path = SOURCE / "manifest.csv"
    boxes = json.loads((SOURCE / "boxes.json").read_bytes())
    if (
        sha(path.read_bytes()) != MANIFEST
        or sha(json.dumps(boxes, sort_keys=True).encode()) != BOXES
    ):
        raise ValueError("Проверьте версию манифеста и одобренных рамок")
    rows = list(csv.DictReader(path.open(newline="", encoding="utf8")))
    if set(boxes) != {r["file"] for r in rows if r["pool"] == "rabbit"} or len(boxes) != 300:
        raise ValueError("Требуются все 300 рамок")
    sessions = {}
    for r in rows:
        session = r["uid"].split(":")[0]
        if r["split"] != sessions.setdefault(session, r["split"]):
            raise ValueError("Пересечение сессий")
    return rows, boxes


def yolo_line(box):
    if box is None:
        return ""
    x, y, a, b, occlusion = box
    if not (0 <= x < a <= 640 and 0 <= y < b <= 480 and occlusion in (0, 1)):
        raise ValueError(box)
    v = ((x + a) / 1280, (y + b) / 960, (a - x) / 640, (b - y) / 480)
    return "0 " + " ".join(f"{n:.10f}" for n in v) + "\n"


def prepare():
    cv2.setNumThreads(2)
    rows, boxes = sources()
    ROOT.mkdir(exist_ok=True)
    archive = ROOT / "flora-rabbit-yolo-v1.zip"

    def info(name):
        item = ZipInfo(name)
        item.create_system = 3
        return item

    for variant in ("rgb", "clahe"):
        base = ROOT / variant
        for kind in ("images", "labels"):
            for split in ("train", "val", "test"):
                (base / kind / split).mkdir(parents=True, exist_ok=True)
        (base / "data.yaml").write_bytes(YAML.encode())

    # Существующий экспорт CVAT остаётся неизменным при повторной подготовке.
    with ZipFile(archive, "r" if archive.exists() else "x") as z:

        def entry(name, data, **options):
            if z.mode == "r":
                if z.read(name) != data:
                    raise ValueError(f"Файл в архиве отличается от источника {name}")
            else:
                z.writestr(info(name), data, **options)

        entry("data.yaml", YAML.encode())
        entry("manifest.csv", (SOURCE / "manifest.csv").read_bytes(), compress_type=ZIP_DEFLATED)
        for row in rows:
            n, part = row["file"], row["split"]
            original = (SOURCE / "images" / n).read_bytes()
            if sha(original) != row["sha256"]:
                raise ValueError(n)
            image = f"images/{part}/{n}"
            label = f"labels/{part}/{Path(n).stem}.txt"
            txt = yolo_line(boxes.get(n)).encode()
            entry(image, original)
            entry(label, txt)
            (ROOT / "rgb" / image).write_bytes(original)
            frame = cv2.imread(str(SOURCE / "images" / n))
            if not cv2.imwrite(str(ROOT / "clahe" / image), preprocess(frame, "clahe")):
                raise IOError(n)
            for variant in ("rgb", "clahe"):
                (ROOT / variant / label).write_bytes(txt)
    for variant in ("rgb", "clahe"):
        for part in ("train", "val", "test"):
            expected = {r["file"] for r in rows if r["split"] == part}
            if {x.name for x in (ROOT / variant / "images" / part).iterdir()} != expected:
                raise ValueError((part, variant))
    with ZipFile(archive) as z:
        if len(z.namelist()) != 702 or z.testzip() is not None:
            raise ValueError("Ошибка ZIP")
    digest = sha(archive.read_bytes())
    print(
        f"350 images, 300 boxes, 50 negatives, 15 sessions. Local ZIP {digest}, server match {digest == SERVER_ZIP}"
    )


if __name__ == "__main__":
    prepare()
