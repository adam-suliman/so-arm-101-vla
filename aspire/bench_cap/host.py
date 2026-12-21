"""Run the finite CAP advice menu separately from the foreground SO-101 controller."""

from __future__ import annotations

import json
import sys
import os
from contextlib import contextmanager
from queue import Queue, Empty
import re
import subprocess
import threading
from urllib.request import build_opener, ProxyHandler

from bench_cap.contract import HERE, catalog, signatures
from native_cap.contract import write


def attach(args, url):
    # The existing SO-101 observation and confirmation channel must remain present.
    if args[-1] != "-" or not any(v.startswith("mcp_servers.so101.command=") for v in args):
        raise ValueError("Missing foreground MCP channel")
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+/[a-zA-Z0-9_-]{30,64}", url):
        raise ValueError("Expected a local CAP server")
    out = list(args[:-1])
    opts = dict(url=url + "/mcp/", enabled=True, required=True, tool_timeout_sec=25)
    for tool in (
        "get_capability_graph",
        "observe",
        "get_job",
        *("cap_program_" + n for n in catalog()),
    ):
        opts["tools." + tool + ".approval_mode"] = "approve"
    for key, value in opts.items():
        out += ["-c", "mcp_servers.cap." + key + "=" + json.dumps(value)]
    return out + ["-"]


@contextmanager
def station(folder):
    if (folder / "closed").exists() or (folder / "bench-config.json").exists():
        raise RuntimeError("A new planner needs a fresh session")
    write(
        folder / "bench-config.json",
        dict(station="bench-advisor", sources=signatures(), parent=os.getpid(), catalog=catalog()),
    )
    with (folder / "bench-stderr.txt").open("xb") as err:
        server = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", str(HERE / "server.py"), str(folder)],
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        addresses = Queue()

        def collect():
            for line in server.stdout:
                if line.startswith(b"http://127.0.0.1:"):
                    addresses.put(line.decode("ascii").strip())
                else:
                    err.write(line)
            addresses.put(None)

        task = threading.Thread(target=collect, daemon=True)
        task.start()
        try:
            try:
                url = addresses.get(timeout=35)
            except Empty as exc:
                raise TimeoutError("ASPIRE advice server startup timeout") from exc
            if not url or not re.fullmatch(r"http://127\.0\.0\.1:\d+/[a-zA-Z0-9_-]{30,64}", url):
                raise RuntimeError("ASPIRE not ready. Check " + str(folder / "bench-stderr.txt"))
            opener = build_opener(ProxyHandler({}))
            with opener.open(url + "/health", timeout=4) as r:
                if not json.load(r).get("ok"):
                    raise RuntimeError("Unhealthy NVlabs advice station")
            yield url
        finally:
            (folder / "closed").touch()
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server.terminate()
                server.wait(timeout=5)
            finally:
                task.join(1)
                server.stdout.close()
            if server.returncode:
                raise RuntimeError("NVlabs station closed abnormally. Check bench-stderr.txt")
