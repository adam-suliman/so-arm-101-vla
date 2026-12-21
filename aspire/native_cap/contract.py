"""Local interchange files shared by the controller and the NVlabs subprocess."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import errno
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELAYS = (0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.2)


def hashes():
    """Compare the files the two Python processes are actually using."""
    import cap_harness

    package = Path(cap_harness.__file__).resolve().parent
    files = {
        f"cap_harness/{key}": package / key
        for key in (
            "agent/server.py",
            "agent/session.py",
            "agent/mcp.py",
            "agent/program_catalog.py",
            "runtime.py",
            "registry.py",
        )
    }
    files.update({f"native_cap/{key}": HERE / key for key in ("gateway.py", "contract.py")})
    return {k: sha256(path.read_bytes()).hexdigest() for k, path in files.items()}


def _sharing_retry(operation):
    """Brief antivirus/sharing violations on NTFS must never replay a tool call."""
    for delay in DELAYS:
        try:
            return operation()
        except PermissionError as exc:
            code = getattr(exc, "winerror", None)
            if code not in (None, 5, 32, 33) or (
                code is None and exc.errno not in (None, errno.EACCES)
            ):
                raise
            time.sleep(delay)
    return operation()


def read_bytes(p):
    return _sharing_retry(p.read_bytes)


def read(p):
    return json.loads(read_bytes(p))


def write(p, data):
    encoded = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=p.parent, prefix="." + p.name + ".", suffix=".pending", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(encoded)
            f.close()
            _sharing_retry(lambda: tmp.replace(p))
        finally:
            f.close()
            tmp.unlink(missing_ok=True)
