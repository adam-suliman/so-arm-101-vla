"""Параметры и измерения виртуального привода PhysX. Только симуляция."""

from __future__ import annotations

import json
from pathlib import Path

from simv4_physx import Sim
from simv4_budget import ROOT
import simv4_material_scene as mat

BASE = ROOT / "experiments/rabbit-sim-v4-drive"
PLAN = BASE / "protocol.json"
DT = 1.0 / 120.0
RATE = 4
AXES = (1, 2)
PROPERTIES = dict(
    stiffness="stiffnesses", damping="dampings", velocity="max_velocities", effort="max_forces"
)


def plan():
    return json.loads(PLAN.read_bytes())


def intended(profile):
    """Умножать значения из исходного профиля в double, затем один раз округлять в float32."""
    import numpy as np
    from src.simv4_cases import SETUP, HZ

    protocol = plan()
    assert SETUP["drives"] == protocol["nominal"]
    assert len(protocol["axes"]) == 2 and tuple(protocol["indices"]) == AXES
    assert HZ == protocol["control_hz"] == 30 and RATE * HZ == protocol["solver_hz"] == 120
    k, d, ticks = protocol["profiles"][profile]
    expected = {}
    for key in PROPERTIES:
        v = np.array(SETUP["drives"][key], dtype=np.float64)
        if key in ("stiffness", "damping"):
            v[list(AXES)] *= k if key == "stiffness" else d
        expected[key] = v.astype(np.float32)
    if ticks not in (0, 1, 2):
        raise ValueError(ticks)
    return expected, ticks


def snapshot(sim):
    """Запись реальных значений из Tensor API активного решателя."""
    import numpy as np

    arm = sim.arm
    joints = list(arm.shared_metatype.dof_names)
    assert joints == plan()["joint_order"]
    assert [joints[i] for i in AXES] == plan()["axes"]
    types = arm.get_drive_types()[0].tolist()
    assert all(types[i] in (1, 2) for i in AXES), types
    read = {}
    for key, prop in PROPERTIES.items():
        value = getattr(arm, "get_dof_" + prop)()
        assert value.shape == (1, 6) and np.isfinite(value).all()
        read[key] = value[0].tolist()
    body = mat.snapshot(sim)
    mat.check_snapshot(body, "baseline")
    return dict(joints=joints, types=types, properties=read, contacts=body)


def validate(series, profile):
    import numpy as np

    expected, _ = intended(profile)
    for name, values in series["properties"].items():
        np.testing.assert_allclose(values, expected[name], atol=1.0e-6, rtol=1.0e-6)
    assert series["properties"].keys() == expected.keys()


def configure(plant, profile):
    """Изменяются только две позиции в одном из двух тензоров и только в текущем процессе."""
    import numpy as np

    before = snapshot(plant)
    validate(before, "baseline")
    expected, ticks = intended(profile)
    for name in ("stiffness", "damping"):
        nominal = np.array(before["properties"][name], np.float32)
        if not np.array_equal(expected[name], nominal):
            data = np.ascontiguousarray(nominal[None, :])
            data[0, list(AXES)] = expected[name][list(AXES)]
            getattr(plant.arm, "set_dof_" + PROPERTIES[name])(data, plant.idx)
    effective = snapshot(plant)
    validate(effective, profile)
    for key in ("joints", "types", "contacts"):
        assert effective[key] == before[key]
    plant.lag = ticks
    return before, effective


def probe_commands():
    import numpy as np
    from src.simv4_wrist import stations
    from src.simv4_action import LIMITS

    spec = plan()["probe"]
    assert spec["sequence"] == ["shoulder", "home", "elbow", "home"]
    before = stations()[0]
    targets = np.tile(before, (4, 1))
    targets[0, 1] += np.deg2rad(spec["step_deg"][0])
    targets[2, 2] += np.deg2rad(spec["step_deg"][1])
    assert np.all(targets >= LIMITS[:, 0]) and np.all(targets <= LIMITS[:, 1])
    return np.repeat(targets, spec["control_ticks_per_plateau"], axis=0).astype(np.float32)


class DriveSim(Sim):
    """Исполнение прежнего цикла с журналом на 120 Гц и опциональной задержкой двух каналов."""

    def prepare(self, folder, ids, profile):
        self.folder = Path(folder)
        self.ids = list(ids)
        self.capture = None
        self.logs = {}
        self.probing = False
        initial, actual = configure(self, profile)
        self.profile = profile
        self.before = initial
        self.active = actual

    def reset(self, pose, home, goal):
        import numpy as np

        self.flush()
        self.previous = np.asarray(home, dtype=np.float32).copy()
        self.capture = []
        return super().reset(pose, home, goal)

    def step(self, commands):
        """Сохраняется конвенция Sim.step. Последний из четырёх тактов — наблюдение 30 Гц."""
        import numpy as np

        if self.capture is None:
            raise RuntimeError("Ожидался новый reset")
        control = np.ascontiguousarray(commands, dtype=np.float32).reshape(-1, 1, 6)
        assert np.isfinite(control).all() and len(control)
        n = len(control)
        data = np.empty((n, 21), np.float32)
        applied = np.empty((n, RATE, 6), np.float32)
        angles = np.empty_like(applied)
        rates = np.empty_like(applied)
        arm, solver = self.arm, self.sim
        send = arm.set_dof_position_targets
        for t, command in enumerate(control):
            if self.lag:
                held = command.copy()
                held[0, 1:3] = self.previous[1:3]
                send(held, self.idx)
            else:
                send(command, self.idx)
            for sub in range(RATE):
                if self.lag and sub == self.lag:
                    send(command, self.idx)
                solver.simulate(DT, self.time)
                solver.fetch_results()
                self.time += DT
                # Три независимых чтения непосредственно после каждого шага решателя.
                angles[t, sub] = arm.get_dof_positions()[0]
                applied[t, sub] = arm.get_dof_position_targets()[0]
                rates[t, sub] = arm.get_dof_velocities()[0]
            self.previous = command[0].copy()
            data[t, :6] = angles[t, -1]
            obj = self.obj.get_transforms()[0]
            data[t, 6:13] = obj[[0, 1, 2, 6, 3, 4, 5]]
            data[t, 13:19] = self.obj.get_velocities()[0]
            force = self.contact.get_contact_force_matrix(DT)
            data[t, 19:] = np.linalg.norm(force[0], axis=1)
        self.capture.append(dict(request=control[:, 0].copy(), target=applied, q=angles, dq=rates))
        return data

    def flush(self):
        import numpy as np

        if self.capture is None:
            return
        assert self.capture
        arrays = {k: np.concatenate([b[k] for b in self.capture], axis=0) for k in self.capture[0]}
        assert all(np.isfinite(x).all() for x in arrays.values())
        if self.probing:
            arrays["probe_track"] = self.probe_track
            file = self.folder / "drive-probe.npz"
        else:
            uid = self.ids[len(self.logs)]
            assert Path(uid).name == uid
            file = self.folder / "drives" / (uid + ".npz")
            file.parent.mkdir(exist_ok=True)
        with file.open("xb") as f:
            np.savez(f, **arrays)
        entry = dict(sha256=mat.digest(file), steps=len(arrays["request"]))
        if self.probing:
            self.probe_log = entry
        else:
            self.logs[uid] = entry
        self.capture = None

    def finish(self):
        """После закрытия клиента воспроизвести два одиночных движения вне захвата и метрик."""
        import numpy as np
        from src.simv4_cases import reset_pose
        from src.simv4_wrist import stations

        self.flush()
        assert list(self.logs) == self.ids
        final = snapshot(self)
        assert final == self.active
        self.probing = True
        self.reset(reset_pose(dict(start=[0.23, -0.07], yaw=0.0)), stations()[0], [0.29, 0.10])
        self.probe_track = self.step(probe_commands())
        assert np.isfinite(self.probe_track).all()
        self.flush()
        assert snapshot(self) == final
        return dict(
            schema="drive-profile-1",
            profile=self.profile,
            lag_substeps=self.lag,
            nominal=self.before,
            effective=self.active,
            after=final,
            probe=self.probe_log,
            traces=self.logs,
        )
