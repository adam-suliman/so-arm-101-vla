"""Один локальный кадр запястной камеры → координаты рамок в исходных пикселях."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "models/rabbit-yolo26s-nms-v1/inference.json"
os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"),
    MPLCONFIGDIR=str(ROOT / ".cache/ultralytics/mpl"),
    OMP_NUM_THREADS="4",
)
import cv2
import numpy as np
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    args = p.parse_args()
    profile = json.loads(PROFILE.read_bytes())
    weights = ROOT / profile["weights"]
    if profile["variant"] != "rgb" or sha256(weights.read_bytes()).hexdigest() != profile["sha256"]:
        raise ValueError("Проверьте версию профиля и контрольную сумму весов")
    frame = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError("Ожидается кадр размером 640 × 480")
    model = YOLO(weights)
    r = model.predict(frame, **profile["predict"])[0]
    print(
        json.dumps(
            [
                dict(label=r.names[int(cls)], confidence=conf, xyxy=coords)
                for *coords, conf, cls in r.boxes.data.cpu().tolist()
            ],
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
