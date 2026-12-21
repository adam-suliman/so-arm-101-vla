"""The dry checks never open the camera, CLI or motor bus."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from native_cap.contract import write, read
from observer import Observer
from real import workcell
from tools.report import render


def config(root):
    path = root / "configs/hardware.local.json"
    data = read(Path(__file__).resolve().parents[1] / "hardware.example.json")
    data["follower"]["port"] = "test"
    write(path, data)
    return path, data


def test_checked_calibration_uses_configured_id(tmp_path):
    _, data = config(tmp_path)
    calibration = tmp_path / "outputs/calibration/follower" / (data["follower"]["id"] + ".json")
    write(calibration, {"joint": "fixture"})
    digest = sha256(calibration.read_bytes()).hexdigest()
    write(
        tmp_path / "configs/sim_real_alignment.json",
        {"real_calibrations": {"follower": {"calibration_sha256": digest}}},
    )
    assert workcell.calibration_file(tmp_path) == ({"joint": "fixture"}, digest)
    write(calibration, {})
    with pytest.raises(ValueError, match="Калибровка"):
        workcell.calibration_file(tmp_path)


@pytest.mark.parametrize(
    "bad", ["", "..", "/tmp", "../file", "C:\\file", "UNTRUSTED:alt", True, None]
)
def test_local_id_cannot_escape_calibration_folder(tmp_path, bad):
    path, data = config(tmp_path)
    data["follower"]["id"] = bad
    write(path, data)
    with pytest.raises(ValueError):
        workcell.config(tmp_path)


def test_camera_needs_directshow_index(tmp_path):
    path, data = config(tmp_path)
    for cameras in (None, {}, {"wrist": {"index_or_path": True}}, {"wrist": {"index_or_path": -1}}):
        write(path, dict(data, cameras=cameras))
        with pytest.raises(ValueError):
            workcell.config(tmp_path)


@pytest.mark.parametrize(
    "center,stable,expected",
    [
        ("unknown", None, "unknown"),
        ("outside", True, "unknown"),
        ("inside", False, "unknown"),
        ("inside", True, "full"),
    ],
)
def test_full_needs_independent_confirmation(tmp_path, center, stable, expected):
    ob = SimpleNamespace(folder=tmp_path, placement=dict(center=center, stable=stable))
    Observer.verdict(ob, "full", "model assessment")
    row = json.loads((tmp_path / "placement.json").read_bytes())
    assert row["visual_overlap"] == "full"
    assert row["overlap"] == expected


def test_published_figures_match_evidence():
    values = render(check=True)
    assert values["isaac"] == dict(first=42, full=48, total=48)
    assert values["native"] == dict(first=28, full=32, total=32)
    assert values["stress"] == dict(first=0, full=3, total=12)
    assert values["real"] == dict(released=1, stopped=9, operator_stop=3)
    assert round(values["effective_hz"], 2) == 59.03
