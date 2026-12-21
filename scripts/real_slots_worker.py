"""Локальный процесс SmolVLA slots-4. Получает RGB, q и память сессии через stdin."""

import hashlib
import json
import sys
from real_slots_shadow import check, WEIGHT


def send(data):
    print("VLA_REPLY " + json.dumps(data, allow_nan=False), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Нужны проверки Python")
    check(5500, 4400, 240, commit=5700)
    import numpy as np
    from src.simv4_intent import prepare_observation
    from src.simv4_features import observed_features
    from src.simv4_horizon import STEPS, STRIDE

    rtc = "--rtc" in sys.argv
    if rtc:
        from real_slots_rtc_policy import RtcWrist as Wrist
    else:
        from simv4_slots_model import Wrist
    net = Wrist("slots-4")
    if net.sha != WEIGHT:
        raise RuntimeError("Другие веса")
    send(dict(ready="slots-4", sha256=net.sha, rtc=rtc))
    memory = None
    last = None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        buf = sys.stdin.buffer.read(640 * 480 * 3)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(480, 640, 3).copy()
        q = np.asarray(request["q"], float)
        tick = request["tick"]
        if q.shape != (6,) or not np.isfinite(q).all() or tick not in range(0, STEPS, STRIDE):
            raise ValueError("q или время")
        if "loc" in request:
            if tick != 0:
                raise ValueError("Смена памяти во время переноса")
            memory = observed_features(prepare_observation(request["loc"], True, True))
        elif memory is None or tick not in (last, last + STRIDE):
            raise ValueError("Порядок прогнозов")
        delay = request.get("delay", 0)
        prefix = request.get("prefix")
        if (not rtc or tick == 0) and (prefix is not None or delay):
            raise ValueError("Префикс RTC при старте или в синхронном режиме")
        extra = dict(prefix=prefix, delay=delay) if rtc else {}
        data = net.act(q, img, memory, tick, **extra)
        data["rtc_delay"] = delay
        last = tick
        send(
            dict(
                tick=tick,
                rgb_sha256=hashlib.sha256(buf).hexdigest(),
                features=memory.tolist(),
                **data,
            )
        )


if __name__ == "__main__":
    main()
