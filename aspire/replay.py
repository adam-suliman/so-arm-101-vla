"""Replay the public, redacted observations. No devices, model credentials or simulator."""

from __future__ import annotations

import asyncio
import base64
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from bench_cap.contract import choices, match, proposed, snapshot
from bench_cap.plan_receipts import verify_closed
from native_cap.contract import read, write
from real.system2 import validate_step

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def episode():
    record = read(DATA / "episode.json")
    steps = record["steps"]
    require(len(steps) == 6, "Ожидались шесть решений")
    require(
        steps[-1]["state"]["phase"] == "verify"
        and steps[-1]["requested"]["overlap"] == record["outcome"]["placement"]["overlap"],
        "Нет подтверждения итоговой оценки",
    )
    return record


def publish(folder, index, row):
    frames = []
    for k, expected in enumerate(row["frames"]):
        name = f"{index:03}-{k}.jpg"
        frame = (DATA / "frames" / name).read_bytes()
        require(sha256(frame).hexdigest() == expected, "Изменён кадр " + name)
        (folder / name).write_bytes(frame)
        frames.append(frame)
    write(folder / f"{index:03}.reply", dict(row["state"], _images=len(frames), sent=0.0))
    return frames


def verify(folder, index, row):
    state, request = row["state"], row["requested"]
    receipt = match(folder, index, state, request)
    require(receipt["program"] == row["program"], "Выбран другой навык")
    action, view = validate_step(state, {k: v for k, v in request.items() if k != "overlap"})
    require(row["executed"] == dict(action=action, view=view), "Изменена расшифровка действия")
    print(
        f"{index // 2 + 1:02}  {state['phase']:7}  {receipt['program']:12} → {action}"
        + (f" {view}" if view >= 0 else "")
        + f"   {row['wait_s']:.3f} с"
    )
    return dict(state=state, requested=request, action=action, view=view)


def close_decision(final):
    return dict(end=True, interrupted=False) if final else dict(accepted=True, next="cap_observe")


def local(folder, steps):
    records = []
    for n, row in enumerate(steps):
        i = 2 * n + 1
        write(folder / f"{i:03}.req", dict(tool="cap_observe", args={}))
        publish(folder, i, row)
        state, record = snapshot(folder, i)
        write(folder / f"{i:03}.proposal.json", proposed(record, state, row["program"]))
        write(folder / f"{i + 1:03}.req", dict(tool="cap_step", args=row["requested"]))
        records.append(verify(folder, i, row))
        write(folder / f"{i + 1:03}.reply", close_decision(n + 1 == len(steps)))
    (folder / "closed").touch()
    return records


async def wait_request(path, task):
    for _ in range(600):
        if path.is_file():
            return
        if task.done():
            await task
            raise RuntimeError("Канал MCP завершился без запроса")
        await asyncio.sleep(0.01)
    raise TimeoutError(path.name)


async def exercise(folder, url, steps):
    """Drive both real MCP transports with recorded model decisions as the client."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client
    import httpx

    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", "-S", str(ROOT / "real/cap_bridge.py"), str(folder), "--observer"],
    )
    records = []
    async with (
        httpx.AsyncClient(trust_env=False, timeout=20) as http,
        streamable_http_client(url + "/mcp/", http_client=http) as (recv, send, _),
        ClientSession(recv, send) as station,
        stdio_client(params) as (read_pipe, write_pipe),
        ClientSession(read_pipe, write_pipe) as arm,
    ):
        await station.initialize()
        await arm.initialize()
        require(not (await station.call_tool("get_capability_graph", {})).isError, "Нет графа CAP")
        names = {t.name for t in (await arm.list_tools()).tools}
        require(names == {"cap_observe", "cap_step"}, "Неожиданный интерфейс SO-101")
        for n, row in enumerate(steps):
            i = 2 * n + 1
            task = asyncio.create_task(arm.call_tool("cap_observe", {}))
            await wait_request(folder / f"{i:03}.req", task)
            frames = publish(folder, i, row)
            observed = await task
            require(
                not observed.isError
                and [base64.b64decode(c.data) for c in observed.content if c.type == "image"]
                == frames,
                "Не совпадают кадры MCP",
            )
            panel = await station.call_tool("observe", {})
            require(
                not panel.isError and any(c.type == "image" for c in panel.content),
                "CAP не получил панель наблюдений",
            )
            require(row["program"] in choices(row["state"]), "Нет программы в меню")
            proposal = await station.call_tool("cap_program_" + row["program"], {})
            require(not proposal.isError, "CAP отклонил программу")
            task = asyncio.create_task(arm.call_tool("cap_step", row["requested"]))
            await wait_request(folder / f"{i + 1:03}.req", task)
            records.append(verify(folder, i, row))
            write(folder / f"{i + 1:03}.reply", close_decision(n + 1 == len(steps)))
            require(not (await task).isError, "SO-101 отклонил команду")
    return records


def replay(native=False):
    data = episode()
    steps = data["steps"]
    with TemporaryDirectory(prefix="so101 replay ") as tmp:
        folder = Path(tmp)
        if native:
            from bench_cap.host import station

            try:
                with station(folder) as url:
                    records = asyncio.run(
                        asyncio.wait_for(exercise(folder, url, steps), timeout=80)
                    )
            except BaseException:
                log = folder / "bench-stderr.txt"
                if log.is_file():
                    print(log.read_text(encoding="utf8", errors="replace")[-1600:], file=sys.stderr)
                raise
            require(
                read(folder / "bench-end.json")
                == dict(proposals=len(steps), direct_hardware_interface=False),
                "Сервер не подтвердил все решения",
            )
        else:
            records = local(folder, steps)
        verify_closed(folder, records)
    p = data["outcome"]["placement"]
    print(
        f"Проверены {len(records)} решений, кадров {sum(len(r['frames']) for r in steps)}. "
        f"Результат в журнале {p['center']} / {p['overlap']}."
    )
    return records
