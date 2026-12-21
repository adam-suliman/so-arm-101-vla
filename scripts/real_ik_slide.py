"""Одно короткое подтягивание на краю с неизменным плечом. Входы только из наблюдения."""

import numpy as np
from scipy.optimize import least_squares

from real_ik_pilot import (
    MAT_AXES,
    MAT_CENTER,
    MAT_HALF,
    FAR_EDGE,
    IK,
    PROFILE,
    SLIDE,
    action_for_sim,
    edges,
    build,
    insist,
    pose_check,
)


def contact_pose(model, seed, xy, z, shoulder):
    def joints(v):
        return np.array([v[0], shoulder, v[1], v[2], 0.0, -0.060])

    ids = [0, 2, 3]
    solution = least_squares(
        lambda u: edges(model, joints(u))[0] - np.r_[xy, z],
        seed[ids],
        bounds=model.limits[ids].T,
        gtol=1.0e-10,
        max_nfev=100,
    )
    insist(solution.success and np.linalg.norm(solution.fun) < 0.0004, "Нет решения для касания")
    return joints(solution.x)


def slide(model, goal, obs, cal, aim):
    xy = np.array(obs["xy"])
    destination = MAT_CENTER - 0.100 * MAT_AXES[0]
    uv = MAT_AXES @ (xy - MAT_CENTER)
    insist(
        np.all(abs(uv) < MAT_HALF) and uv[0] > 0.04, "Сдвиг применяется только на дальней полосе"
    )
    direction = (xy - destination) / np.linalg.norm(xy - destination)
    insist(
        obs["confidence"] >= 0.75 and obs["blue_pixels"] >= 400 and obs["pixels"] > 5000,
        "Проверка костюма",
    )
    # В slide-d6f2d06t контакт над ближней половиной перекатил фигурку от руки.
    # Для бокового контакта опускаемся за дальним краем силуэта, только если есть место.
    a = obs["angle"]
    axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    half = np.asarray(obs["size_mm"]) * 0.0005
    insist(half.shape == (2,) and np.all((half > 0.010) & (half < 0.051)), "Размер фигурки")
    extent = abs(axes @ MAT_AXES[0]) @ half
    insist(uv[0] + extent < FAR_EDGE, "Нет запаса за силуэтом у дальней кромки")
    reach = float(abs(axes @ direction) @ half)
    start = xy + direction * (reach + 0.008)
    travel = float(np.clip(np.linalg.norm(xy) - 0.302, 0.055, 0.070))
    distance = travel + 0.008
    end = start - direction * distance
    path = start + np.linspace(0, 1, 20)[:, None] * (end - start)
    target = np.array(IK["measured_goal_mm"]) * 0.001
    insist(
        not np.any(np.all(abs(path - target) < 0.071, axis=1)), "Траектория сдвига затрагивает цель"
    )
    insist(np.all(np.abs((path - MAT_CENTER) @ MAT_AXES.T) < MAT_HALF - 0.020), "Край коврика")
    view = aim(model, xy - direction * travel)
    rejected = []
    for deg in (48, 45, 51, 54, 40):
        try:
            q = action_for_sim(goal, PROFILE)
            phases = []
            for name, t, h, a, b in [
                ("slide_high", 140, 12, 0, 0.081),
                ("slide_lower", 70, 8, 0, 0.052),
                ("slide_touch", 52, 5, 0, 0.035),
                ("slide_in", 48, 0, 0.20, 0.035),
                ("slide_in", 48, 0, 0.45, 0.035),
                ("slide_in", 48, 0, 0.72, 0.035),
                ("slide_in", 48, 6, 1, 0.035),
                ("slide_clear", 95, 14, 1, 0.073),
            ]:
                q = contact_pose(model, q, start + (end - start) * a, b, np.deg2rad(deg))
                phases.append((name, q, t, h))
            phases.append(("slide_view", view, 135, 22))
            plan = build(model, goal, phases, cal)
            for n, u, p in plan:
                if n in SLIDE:
                    insist(p[:, 2].min() > 0.029, "Малый запас над столом")
                    pose_check(
                        model,
                        action_for_sim(u, PROFILE) + np.deg2rad([0, 0.7, 2.5, 0.6, 0, 0]),
                        0.013,
                        True,
                    )
                else:
                    insist(p[:, 2].min() > 0.049, "Низкий обзор")
                if n == "slide_in":
                    insist(abs(p[2, 2] - 0.035) < 0.003, "Изменение высоты сдвига")
            return (
                phases,
                plan,
                dict(
                    approach="slide",
                    contact="outer_edge",
                    shoulder_deg=deg,
                    start=start.tolist(),
                    end=end.tolist(),
                    slide_mm=distance * 1000,
                    contact_z_mm=35,
                    predicted_xy=(xy - direction * travel).tolist(),
                ),
            )
        except (RuntimeError, ValueError) as exc:
            rejected.append(str(exc).splitlines()[0])
    raise ValueError("Нет проверенного пути для сдвига. " + " / ".join(rejected))
