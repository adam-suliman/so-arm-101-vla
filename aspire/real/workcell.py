"""Read the local bench configuration. Does not enumerate or open devices."""

from hashlib import sha256
import json
from pathlib import Path

ARM = Path(__file__).resolve().parents[2]


def config(root=ARM):
    path = root / "configs/hardware.local.json"
    if not path.is_file():
        raise FileNotFoundError(f"Нужен {path}. Образец в aspire/hardware.example.json")
    hw = json.loads(path.read_text(encoding="utf8"))
    follower = hw.get("follower") if isinstance(hw, dict) else None
    if not isinstance(follower, dict):
        raise ValueError("В hardware.local.json нужна секция follower")
    name = follower.get("id")
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or name in (".", "..")
        or any(c in name for c in ("/", "\\", ":", "\0"))
    ):
        raise ValueError("Проверьте follower.id в hardware.local.json")
    if not isinstance(follower.get("port"), str) or not follower["port"].strip():
        raise ValueError("Укажите порт SO-101 в follower.port")
    cameras = hw.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("В cameras нужна запястная камера. Образец в aspire/hardware.example.json")
    wrist = next(iter(cameras.values()))
    if (
        not isinstance(wrist, dict)
        or type(wrist.get("index_or_path")) is not int
        or wrist["index_or_path"] < 0
    ):
        raise ValueError("Первой в cameras укажите камеру запястья с индексом DirectShow")
    return follower, wrist


def calibration_file(root=ARM):
    follower, _ = config(root)
    parent = (root / "outputs/calibration/follower").resolve()
    path = (parent / (follower["id"] + ".json")).resolve()
    if path.parent != parent or not path.is_file():
        raise ValueError(f"Нет калибровки follower в {parent}")
    content = path.read_bytes()
    expected = json.loads((root / "configs/sim_real_alignment.json").read_bytes())
    digest = sha256(content).hexdigest()
    if digest != expected["real_calibrations"]["follower"]["calibration_sha256"]:
        raise ValueError("Калибровка руки отличается от проверенной")
    return json.loads(content), digest
