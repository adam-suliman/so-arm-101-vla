"""Контракт положений для пробного переноса real → LeIsaac, без доступа к роботам."""

import numpy as np


def _vector(a):
    a = np.asarray(a, dtype=np.float64)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Ожидаются шесть конечных положений")
    return a


def state_for_policy(q_rad, setup):
    degrees = np.rad2deg(_vector(q_rad))
    degrees[:5] -= np.asarray(setup["sim_zero_deg"])
    lo, hi = setup["gripper_deg"]
    degrees[5] = np.clip(100 * (degrees[5] - lo) / (hi - lo), 0.0, 100.0)
    return degrees


def action_for_sim(action, setup):
    degrees = _vector(action).copy()
    degrees[:5] += np.asarray(setup["sim_zero_deg"])
    lo, hi = setup["gripper_deg"]
    degrees[5] = lo + (hi - lo) * degrees[5] / 100
    return np.deg2rad(degrees)


def limited_target(action, previous, limits, setup):
    raw = action_for_sim(action, setup)
    previous = _vector(previous)
    limits = np.asarray(limits)
    delta = np.deg2rad(setup["max_delta_deg"])
    valid = np.clip(raw, limits[:, 0], limits[:, 1])
    command = previous + np.clip(valid - previous, -delta, delta)
    return command, bool(np.any(valid != raw)), bool(np.any(np.abs(valid - previous) > delta))


class MotionPlan:
    """Сглаживание предсказанного блока в симуляторе. Только цели политики, без позы объекта."""

    def __init__(self, setup, limits, start):
        self.setup = setup
        self.limits = np.asarray(limits, dtype=float)
        self.q = _vector(start).copy()
        self.velocity = np.zeros(6)
        self.smooth = setup.get("motion")
        if self.smooth is None:
            return
        n = self.smooth["lookahead"]
        if not isinstance(n, int) or not 2 <= n <= 41:
            raise ValueError("Нужен горизонт от 2 до 41 шага")
        self.max_v = np.deg2rad(
            np.minimum(_vector(self.smooth["speed_deg"]), setup["max_delta_deg"])
        )
        self.max_a = np.deg2rad(_vector(self.smooth["acceleration_deg"]))
        penalty = _vector(self.smooth["penalty"])
        if np.any(np.r_[self.max_v, self.max_a, penalty] <= 0):
            raise ValueError("Ограничения и веса должны быть положительными")
        # Минимум ||q-u||² + lambda ||D²q||² при известных двух предыдущих целях.
        # От прогноза берём только первый шаг. Следующий шаг пересчитываем с уже
        # применённым ограничением скорости, включая границы между блоками.
        d = np.diff(np.eye(n + 2), n=2, axis=0)
        a, b = d[:, 2:], d[:, :2]
        self.weights = np.stack(
            [
                np.linalg.solve(np.eye(n) + w * (a.T @ a), np.c_[-w * (a.T @ b), np.eye(n)])[0]
                for w in penalty
            ]
        )

    def _brake(self, distance):
        # Остаток до упора должен позволять погасить скорость даже на следующем шаге.
        n = np.maximum(
            1.0, np.floor(0.5 + np.sqrt(0.25 + 2 * np.maximum(distance, 0.0) / self.max_a))
        )
        return distance / n + self.max_a * (n - 1.0) / 2

    def block(self, actions, count):
        if not 1 <= count <= len(actions):
            raise ValueError("Неверное число исполняемых действий")
        result = []
        if self.smooth is None:
            for action in actions[:count]:
                self.q, clipped, limited = limited_target(action, self.q, self.limits, self.setup)
                result.append((self.q.copy(), clipped, limited))
            return result
        n = self.smooth["lookahead"]
        if len(actions) < count + n - 1:
            raise ValueError("Для сглаживания не хватает прогноза")
        raw = np.stack([action_for_sim(u, self.setup) for u in actions[: count + n - 1]])
        lo, hi = self.limits.T
        goals = np.clip(raw, lo, hi)
        for i in range(count):
            window = np.vstack([self.q - self.velocity, self.q, goals[i : i + n]])
            v = np.einsum("ij,ji->i", self.weights, window) - self.q
            lower = np.maximum.reduce(
                [-self.max_v, self.velocity - self.max_a, -self._brake(self.q - lo)]
            )
            upper = np.minimum.reduce(
                [self.max_v, self.velocity + self.max_a, self._brake(hi - self.q)]
            )
            if np.any(lower > upper + 1e-8):
                raise ValueError("Невозможно затормозить в пределах сустава")
            self.velocity = np.clip(v, lower, upper)
            self.q = np.clip(self.q + self.velocity, lo, hi)
            result.append(
                (self.q.copy(), bool(np.any(raw[i] != goals[i])), bool(np.any(self.velocity != v)))
            )
        return result


def stations(setup):
    pans = setup["scan_pan_deg"]
    bands = [
        setup["scan_remaining_deg"],
        setup["scan_return_deg"],
        *setup.get("scan_extra_deg", []),
    ]
    return [
        np.deg2rad([pan, *band])
        for i, band in enumerate(bands)
        for pan in (pans if i % 2 == 0 else reversed(pans))
    ]
