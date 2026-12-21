"""Общие пути, чтение состояния SO-101 и расчёт без включения приводов."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUNS = BASE / "runs/real"
ARM = BASE.parent
sys.path[:0] = [str(ARM / "scripts"), str(BASE)]

import numpy as np
import cv2
from native_cap.contract import write as save, read as read
from real.workcell import calibration_file
import real_ik_area as a
import real_ik_pilot as pilot

__all__ = [
    "pilot",
    "cv2",
    "np",
    "json",
    "save",
    "read",
    "at_view",
    "a",
    "HERE",
    "BASE",
    "RUNS",
    "ARM",
    "calibration",
    "sample",
    "uid",
]
from real_ik_return import at_view


def uid():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def calibration():
    data, _ = calibration_file()
    return {k: SimpleNamespace(**v) for k, v in data.items()}


def sample(robot, model):
    temp, volts = robot.inspect()
    goal = robot.get("Goal_Position")
    x = robot.get()
    loads = abs(robot.get("Present_Load", False))
    time.sleep(0.35)
    delta = max(abs(robot.get() - x))
    q = a.geom(x)
    z = float(a.edges(model, q)[:, 2].min() * 1000)
    stations = {"VIEW": a.VIEW, "SIDE": a.SIDE, **{str(i): v for i, v in enumerate(a.VIEWS)}}
    station = next(
        (k for k, v in stations.items() if max(abs(goal - a.act(a.rad(v)))) < 0.18), None
    )
    out = dict(
        timestamp=uid(),
        calibration=robot.digest,
        order=list(a.JOINTS),
        temperature=temp,
        volts=volts,
        goal=goal.tolist(),
        measured=x.tolist(),
        loads_raw=loads.tolist(),
        max_change=float(delta),
        min_edge_mm=z,
        station=station,
        at_view=bool(at_view(goal, x)),
    )
    if hasattr(robot, "thermal_profile"):
        out["thermal_profile"] = robot.thermal_profile
    try:
        ph, plan = a.plan_view(model, goal, x, robot.robot.calibration)
        out["return_plan"] = [p[0] for p in ph]
        out["return_ticks"] = len(plan)
    except (ValueError, RuntimeError) as e:
        out["return_error"] = str(e)
    return out
