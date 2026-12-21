"""Isolated ASPIRE station. Access to read-only observation copies, no device drivers."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import threading
import time
from hashlib import sha256

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_cap.contract import catalog, proposed, signatures, snapshot, source
from native_cap.contract import read, write
from native_cap.gateway import LocalSession, camera_data
from cap_harness.agent.program_catalog import (
    CapProgramCatalog,
    CapProgramDefinition,
    LoadedCapProgram,
)
from cap_harness.agent.session import LiveAgentSession
from cap_harness.registry import ToolRegistry
import uvicorn


class AdvisoryPrograms(CapProgramCatalog):
    def __init__(self):
        self._programs = {}
        for name, summary in catalog().items():
            definition = CapProgramDefinition(name, summary, moves_robot=False)
            code = source(name)
            self._programs[name] = LoadedCapProgram(
                definition, code, sha256(code.encode()).hexdigest()
            )


class Advisor:
    default_camera = "panel"
    configured_providers = {"segmentation": [], "ik": [], "pose_planning": []}

    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.RLock()
        self.count = 0

    def latest(self):
        # Only an open odd-numbered observation can receive a proposal. Never
        # carry a choice across a cap_step, a moving frame or a closed segment.
        idx = max((int(p.stem) for p in self.folder.glob("*.req") if p.stem.isdecimal()), default=0)
        return snapshot(self.folder, idx)

    def get_robot_state(self):
        # The telemetry copy has joint degrees and gripper %, not a YAM RobotState.
        return None

    def monitor_snapshot(self):
        with self.lock:
            state, ref = self.latest()
            panel = camera_data(self.folder, ref["index"], state)
            info = {
                "state": {k: v for k, v in state.items() if k not in ("sent", "_images")},
                "layout": "row-major",
                "source": "foreground observation copy",
            }
            return dict(
                ok=True,
                cameras={"panel": panel},
                camera_metadata={"panel": info},
                state={},
                timestamp_s=time.time(),
                observation_seq=ref["index"],
            )

    def propose_so101(self, name: str):
        """Store one non-actuating selection for the current foreground observation."""
        with self.lock:
            state, evidence = self.latest()
            result = proposed(evidence, state, name)
            target = self.folder / f"{evidence['index']:03}.proposal.json"
            if target.exists():
                if read(target) != result:
                    raise ValueError("A different proposal is already bound to this observation")
            else:
                write(target, result)
                self.count += 1
            return {k: result[k] for k in ("observation", "action", "view")}


def session_for(advisor):
    registry = ToolRegistry(shared_public_names=("propose_so101",), public_extension_allowlist=())
    registry.register(
        advisor.propose_so101, layer="shared_high_level", capability="so101_advice", public=True
    )
    return LiveAgentSession(advisor, registry, program_catalog=AdvisoryPrograms())


from contextlib import contextmanager


@contextmanager
def parent_watch(pid):
    if os.name == "nt":
        import win32api
        import win32event

        handle = win32api.OpenProcess(0x00100000, False, pid)
        try:
            yield lambda: win32event.WaitForSingleObject(handle, 50) == win32event.WAIT_TIMEOUT
        finally:
            handle.Close()
    else:

        def alive():
            time.sleep(0.05)
            return os.getppid() == pid

        yield alive


def serve(folder):
    config = read(folder / "bench-config.json")
    if config.get("station") != "bench-advisor" or config.get("sources") != signatures():
        raise ValueError("Unexpected station or changed CAP sources")
    advisor = Advisor(folder)
    runtime = session_for(advisor)
    try:
        app = LocalSession(runtime)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    access_log=False,
                    log_level="error",
                    ws="none",
                    proxy_headers=False,
                    timeout_graceful_shutdown=3,
                )
            )

            def watch():
                # The station is a direct child. The handle also detects PID reuse on Windows.
                try:
                    with parent_watch(config["parent"]) as alive:
                        published = False
                        while (
                            not (folder / "closed").exists() and not server.should_exit and alive()
                        ):
                            if server.started and not published:
                                print(
                                    f"http://127.0.0.1:{sock.getsockname()[1]}" + app.route,
                                    flush=True,
                                )
                                published = True
                finally:
                    server.should_exit = True

            threading.Thread(target=watch, daemon=True).start()
            server.run(sockets=[sock])
    finally:
        runtime.close()
        write(
            folder / "bench-end.json",
            dict(proposals=advisor.count, direct_hardware_interface=False),
        )


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve(strict=True))
