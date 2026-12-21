"""Только разметка для обучения. Динамическая поправка на вес звеньев из USD."""

from functools import lru_cache
import numpy as np
from src.simv4_action import LIMITS
from src.simv4_cases import SETUP, ROOT
from src.simv4_features import PIVOT
import sys

sys.path.insert(0, str(ROOT / "experiments/rabbit-sim-v4"))
from teacher_reference import _inverse


@lru_cache(maxsize=1)
def bodies():
    from pxr import Usd, UsdPhysics
    from so101_kinematics import SO101Kinematics

    robot = SO101Kinematics()
    scene = Usd.Stage.Open(str(ROOT / "sim/so101_pick_place.usda"))
    mat = []
    for _, name, *_ in robot.links:
        m = UsdPhysics.MassAPI(scene.GetPrimAtPath("/World/Robot/" + name))
        mat.append([*m.GetCenterOfMassAttr().Get(), 1.0])
        mat[-1] = np.array(mat[-1]) * m.GetMassAttr().Get()
    return robot, np.array(mat)


def compensate(keys, scale):
    robot, body = bodies()
    k = np.array(SETUP["drives"]["stiffness"])
    out = np.array(keys)
    for j, q in enumerate(keys):
        frames = robot.forward(q)
        mass = np.zeros(4)
        for i in range(5, -1, -1):
            parent, name, before, _, axis = robot.links[i]
            mass += frames[name] @ body[i]
            base = frames[parent] @ before
            offset = mass[:3] - base[:3, 3] * mass[3]
            torque = np.cross(base[:3, :3] @ axis, offset)[2] * 9.81
            if i in (1, 2, 3, 4):
                out[j, i] += scale * torque / k[i]
    return np.clip(out, *LIMITS.T)


def soft(x, width):
    return width * np.logaddexp(0, x / width)


def anchors(
    features,
    shift=(-0.007, -0.006),
    z=(0.020, 0.0225),
    grip=0.43,
    raised=0.077,
    scale=0.95,
    opened=1.15,
    closed=0.0,
    cutoff=0.272,
    slope=372.0,
    highcut=0.239,
    offset=0.0,
    local=False,
    minimum=0.083,
    near_shift=0.0,
    rise=0.63,
    near_pitch=7.0,
    down=90.0,
    inward=103.0,
    pitch_at=0.096,
    height_at=0.118,
    inward_at=0.079,
    inward_width=0.007,
    radial=(0.0, 0.0, 0.0),
    cross=0.0,
    pitch_width=0.006,
):
    """Пакетная генерация демонстраций на основе геометрии. Доступна лишь тренеру."""
    f = np.asarray(features).reshape(-1, 2, 3)
    r, b, a = f.transpose(2, 0, 1)
    direction = b + a
    ax = np.stack([np.cos(direction), np.sin(direction)], -1)
    ray = np.stack([np.cos(b), np.sin(b)], -1)
    low = r[..., None] * ray + ax * np.asarray(shift)[..., None]
    mid, near, far = radial
    drop = (
        mid
        + near / (1 + np.exp((r[:, 1] - 0.111) / 0.010))
        + far / (1 + np.exp((0.292 - r[:, 1]) / 0.012))
    )
    side = np.column_stack([-ray[:, 1, 1], ray[:, 1, 0]])
    low[:, 1, :] += ray[:, 1, :] * drop[:, None] + side * (cross * np.sin(a[:, 1]))[:, None]
    if local:
        low[:, 0, :] += (
            ax[:, 0, :] * (near_shift / (1 + np.exp((r[:, 0] - 0.114) / 0.008)))[:, None]
        )
    if offset:
        low[:, 0, :] += np.array([1.0, 1.0]) * offset
    # Для ближних сцен добавляем небольшой вынос на высоте подхода.
    radius = np.linalg.norm(low, axis=-1)
    hi = low * (1 + soft(0.126 - radius, 0.008) / radius)[..., None]
    if local:
        hi = low * (1 + soft(minimum - radius, 0.003) / radius)[..., None]
    poses = []
    ok = np.ones(len(r), bool)
    for level, loc in enumerate((hi, low)):
        dist = np.linalg.norm(loc, axis=-1)
        if level == 0:
            pitch = 89.0 - 340.0 * soft(dist - highcut, 0.012)
            height = raised - 0.012 / (1 + np.exp((dist - 0.146) / 0.009))
            if local:
                pitch += near_pitch / (1 + np.exp((dist - pitch_at) / pitch_width))
                height = raised - rise * soft(height_at - dist, 0.006)
        else:
            pitch = 90.0 - slope * soft(dist - cutoff, 0.010) + 403.0 * soft(0.11 - dist, 0.009)
            height = np.array(z) + 0.110 * soft(dist - 0.294, 0.010)
            if local:
                pitch = (
                    down
                    - slope * soft(dist - cutoff, 0.010)
                    + (inward - down) / (1 + np.exp((dist - inward_at) / inward_width))
                )
        x, y = np.moveaxis(loc + PIVOT, -1, 0)
        q, valid = _inverse(x, y, 0.72 + height, direction, np.deg2rad(pitch), grip)
        ok &= valid.all(1)
        poses.append(q)
    hi, low = poses
    keys = np.stack(
        [hi[:, 0], low[:, 0], low[:, 0], hi[:, 0], hi[:, 1], low[:, 1], low[:, 1], hi[:, 1]], 1
    )
    keys[:, :, 5] = [opened, opened, closed, closed, closed, closed, opened, opened]
    if scale:
        keys = gravity_batch(keys, scale)
    return np.clip(keys, *LIMITS.T), ok


@lru_cache(maxsize=1)
def load_gravity_coeffs():
    # Потенциальная энергия жёстких звеньев линейна по sin/cos сумм углов.
    # Фиксируем ответ исходного расчёта по центрам масс для быстрого пакетного синтеза.
    rng = np.random.default_rng(4929)
    q = rng.uniform(-1.0, 1.0, (128, 6))
    target = compensate(q, 1.0) - q
    coeff = np.linalg.lstsq(gfeatures(q), target[:, :5], rcond=1e-6)[0]
    return coeff


def gfeatures(q):
    pan, arm, el, flex, roll, jaw = np.moveaxis(q, -1, 0)
    fore = arm + el
    pitch = fore + flex
    items = [np.cos(arm), np.sin(arm), np.cos(fore), np.sin(fore)]
    for trig in (np.cos(pitch), np.sin(pitch)):
        for y in (1, np.cos(jaw), np.sin(jaw)):
            items.extend([trig * y, trig * y * np.cos(roll), trig * y * np.sin(roll)])
    return np.stack(items, -1)


def gravity_batch(keys, scale):
    out = keys.copy()
    out[..., :5] += scale * (gfeatures(keys) @ load_gravity_coeffs())
    return out
