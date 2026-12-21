"""Launch the installed Windows Rerun viewer on loopback."""

from contextlib import contextmanager
from pathlib import Path
import subprocess

import rerun_cli


@contextmanager
def local_rerun_viewer(port: int):
    executable = Path(rerun_cli.__file__).with_name("rerun.exe")
    with subprocess.Popen(
        [
            str(executable),
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--memory-limit",
            "512MiB",
            "--server-memory-limit",
            "64MiB",
        ]
    ) as viewer:
        try:
            yield viewer
        finally:
            if viewer.poll() is None:
                viewer.terminate()
