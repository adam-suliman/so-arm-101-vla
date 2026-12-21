"""Один шаг кода ASPIRE. Произвольный ответ CLI никогда не попадает в управление."""

import hashlib
import json
from time import perf_counter
from dataclasses import fields
from stand import HERE, a
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor

SOURCE = HERE / "policy_v1.cap"
APPROVED = "ffd2a279a61dc3065dd1d00a3c0a8f0385e6e3dff6dfd8f4251de833bae90935"
ACTIONS = dict(
    start={"observe", "return_view"},
    search={"scan", "pick", "reframe", "already"},
    empty={"retry"},
    released={"verify"},
    home={"return_view", "done"},
    transit={"continue", "inspect"},
)


class Brain:
    def __init__(self, folder):
        self.folder = folder
        self.program = SOURCE.read_text(encoding="utf-8")
        a.insist(
            hashlib.sha256(self.program.encode("utf-8")).hexdigest() == APPROVED,
            "Требуется проверка новой версии навыка",
        )
        (folder / "program.py").write_bytes(self.program.encode("utf-8"))
        registry = ToolRegistry(
            shared_public_names=("sense", "choose"), public_extension_allowlist=()
        )
        for tool in [self.sense, self.choose]:
            registry.register(tool, layer="shared_high_level", capability="so101", public=True)
        self.executor = ProgramExecutor(registry)

    def sense(self):
        return self.state.copy()

    def choose(self, action):
        self.actions.append(action)
        return action

    def decide(self, phase, *, safe, free, **values):
        self.state = dict(
            phase=phase,
            safe=bool(safe),
            free=bool(free),
            view=False,
            target=False,
            pose=False,
            ik=False,
            hint=False,
            more=False,
            slip=False,
            lower=False,
            retries=0,
        )
        a.insist(values.keys() <= self.state.keys(), "Неизвестная переменная состояния")
        self.state.update(values)
        self.actions = []
        result = self.executor.execute_program(self.program)
        a.insist(result.ok and len(self.actions) == 1, f"Ошибка ASPIRE {result.error}")
        action = self.actions[0]
        s = self.state
        allowed = action == "stop" or (
            s["safe"] and (s["free"] or phase == "transit") and action in ACTIONS.get(phase, set())
        )
        if action == "pick":
            allowed = allowed and s["pose"] and s["ik"] and not s["target"]
        if action == "retry":
            allowed = allowed and s["retries"] == 0
        if action == "done":
            allowed = allowed and s["target"] and s["view"]
        if phase == "transit" and s["slip"] and not s["lower"]:
            allowed = action == "stop"
        a.insist(allowed, "Запрещённый переход")
        with (self.folder / "decisions.jsonl").open("a", encoding="utf-8") as out:
            out.write(
                json.dumps(
                    dict(
                        t=perf_counter(),
                        input=s,
                        selected=action,
                        calls=[
                            {f.name: getattr(c, f.name) for f in fields(c)} for c in result.calls
                        ],
                    ),
                    default=dict,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        print("ASPIRE", phase, action, flush=True)
        return action


class Grip:
    """Пять последовательных отсчётов при неизменной команде. Сброс на разрывах."""

    def __init__(self):
        self.time = None
        self.prev = None
        self.active = False
        self.count = 0

    def update(self, t, measured, previous):
        if self.time is None or not 0 < t - self.time <= 0.16 or abs(previous - self.prev) > 0.01:
            self.active = False
            self.count = 0
        self.time = t
        self.prev = previous
        gap = measured - previous
        self.active = self.active or gap > 2
        self.count = self.count + 1 if self.active and gap < 1 else 0
        return self.count == 5
