"""Операторский отчёт по STS. В порт могут пройти только PING, READ и SYNC_READ."""

import argparse
from collections import Counter
from pathlib import Path
import tempfile
from time import perf_counter, sleep

import numpy as np
from real_ik_pilot import Follower, JOINTS, OUT, dump


def readonly_packet(packet):
    b = bytes(packet)
    if len(b) < 6 or b[:2] != b"\xff\xff" or len(b) != b[3] + 4 or sum(b[2:]) % 256 != 255:
        raise ValueError("Некорректная контрольная сумма или длина STS")
    if b[4] == 1 and b[2] in (*range(1, 7), 254) and len(b) == 6:
        return "PING"
    if b[4] == 2 and b[2] in range(1, 7) and len(b) == 8 and b[6] in (1, 2, 4):
        return "READ"
    if (
        b[4] == 130
        and b[2] == 254
        and 9 <= len(b) <= 14
        and b[6] in (1, 2, 4)
        and all(x in range(1, 7) for x in b[7:-1])
    ):
        return "SYNC_READ"
    raise ValueError("Команда заблокирована. Разрешены только чтение и PING")


def report(arm, root, samples):
    port = arm.bus.port_handler
    send = port.writePort
    counts = Counter()

    def read_only(packet):
        counts[readonly_packet(packet)] += 1
        return send(packet)

    port.writePort = read_only
    arm.bus.connect()
    try:
        arm.connect_monitor()
        timings = []
        for i in range(samples):
            if i:
                sleep(0.035)
            start = perf_counter()
            temperature, volts = arm.inspect(expect_torque=None)
            timings.append((perf_counter() - start) * 1000)
        pose = arm.get()
        goal = arm.get("Goal_Position")
        enabled = arm.get("Torque_Enable", False).tolist()
        out = dict(
            read_only=True,
            packets=dict(counts),
            joints=list(JOINTS),
            temperature=temperature,
            volts=volts,
            enabled=enabled,
            actual=pose.tolist(),
            goal=goal.tolist(),
            samples=samples,
            inspect_ms_p50_p95_max=np.percentile(timings, [50, 95, 100]).tolist(),
            profile=arm.thermal_profile,
            profile_rechecks=arm.health.retries,
        )
        dump(root / "readback.json", out)
        print(
            "Удержание",
            enabled,
            "\nТемпература °C",
            temperature,
            "\nНапряжение В",
            np.round(volts, 1),
        )
        print(
            "Поза",
            pose.round(2),
            "\nЗапросы",
            dict(counts),
            "\nВремя опроса p50/p95/max мс",
            np.round(out["inspect_ms_p50_p95_max"], 2),
        )
    finally:
        arm.bus.disconnect(disable_torque=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.samples <= 300:
        parser.error("От 1 до 300 проверок")
    OUT.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="limits-", dir=OUT))
    print("Только чтение ·", root, flush=True)
    try:
        report(Follower(monitor=root / "health.jsonl"), root, args.samples)
    except (RuntimeError, OSError, ValueError) as error:
        dump(root / "failure.json", dict(error=str(error)))
        raise SystemExit(f"Опрос остановлен · {error}") from None


if __name__ == "__main__":
    main()
