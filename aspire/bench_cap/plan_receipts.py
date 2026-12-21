"""Cross-check the closed plan before a new live observation. Never replay it."""

from hashlib import sha256
from bench_cap.contract import digest, proposed
from native_cap.contract import read, read_bytes


def verify_closed(folder, decisions):
    if not (folder / "closed").is_file() or not decisions:
        raise ValueError("Сеанс измерений не завершён")
    expected = {f"{i:03}.req" for i in range(1, 2 * len(decisions) + 1)}
    if {p.name for p in folder.glob("*.req")} != expected:
        raise ValueError("Неполная последовательность запросов")
    unique = set()
    for n, decision in enumerate(decisions):
        idx = 2 * n + 1
        req = read(folder / f"{idx:03}.req")
        packet = read(folder / f"{idx:03}.reply")
        step = read(folder / f"{idx + 1:03}.req")
        record = read(folder / f"{idx:03}.proposal.json")
        args = decision["requested"]
        key = packet["observation"]
        count = packet["_images"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in unique
            or type(count) is not int
            or not 1 <= count <= 8
            or req["tool"] != "cap_observe"
            or req["args"] != {}
            or step["tool"] != "cap_step"
            or type(args.get("view")) is not int
            or digest(args) != digest(step["args"])
            or args["observation"] != key
            or digest(decision["state"])
            != digest({k: v for k, v in packet.items() if k not in ("sent", "_images")})
        ):
            raise ValueError("Измерение и решение System 2 не совпадают")
        unique.add(key)
        images = [
            sha256(read_bytes(folder / f"{idx:03}-{j}.jpg")).hexdigest() for j in range(count)
        ]
        fields = dict(index=idx, observation=key, state=digest(packet), images=images)
        expect = proposed(fields, packet, record["program"])
        if digest(expect) != digest(record) or any(
            expect[k] != args[k] for k in ("action", "view")
        ):
            raise ValueError("Выбор программы CAP или кадр не совпадает")
        selected = packet["skill"] if args["action"] == "skill" else args
        if type(decision.get("view")) is not int or any(
            selected[k] != decision[k] for k in ("action", "view")
        ):
            raise ValueError("Программа и выбранное действие расходятся")
    closure = read(folder / f"{2 * len(decisions):03}.reply")
    if closure.get("end") is not True or closure.get("interrupted") is not False:
        raise ValueError("Не подтверждено завершение сеанса измерений")
