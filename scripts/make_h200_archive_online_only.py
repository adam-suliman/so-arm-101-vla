"""Release local bytes for verified Yandex checkpoints and their source dataset."""

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import time

from publish_h200_preservation import CATALOG, SOURCE_DATASET, LOCAL, files


def windows_cloud():
    dll = ctypes.WinDLL("CldApi")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    dll.CfGetPlaceholderInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    dll.CfGetPlaceholderInfo.restype = ctypes.c_long
    return dll, kernel


def hresult_ok(code, message):
    if code != 0:
        raise OSError(f"{message} (HRESULT 0x{code & 0xFFFFFFFF:08x})")


def open_placeholder(kernel, path: Path):
    handle = kernel.CreateFileW(str(path), 0x80, 7, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value or not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def read_standard(dll, handle):
    result = ctypes.create_string_buffer(4096)
    size = wintypes.DWORD()
    hresult_ok(
        dll.CfGetPlaceholderInfo(handle, 1, result, len(result), ctypes.byref(size)),
        "Could not read cloud placeholder state",
    )
    if size.value < 40:
        raise OSError("Incomplete cloud placeholder information")
    return {
        "bytes_on_disk": int.from_bytes(result.raw[0:8], "little", signed=True),
        "pin_state": int.from_bytes(result.raw[32:36], "little"),
        "in_sync": int.from_bytes(result.raw[36:40], "little") == 1,
    }


def inspect(dll, kernel, path: Path):
    handle = open_placeholder(kernel, path)
    try:
        return read_standard(dll, handle)
    finally:
        kernel.CloseHandle(handle)


def wait_online_only(requested: list[Path], receipt: Path, wait_seconds: int) -> bool:
    dll, kernel = windows_cloud()
    deadline = time.monotonic() + wait_seconds
    last = None
    while True:
        outcome = []
        for path in requested:
            try:
                state = inspect(dll, kernel, path)
                if state["in_sync"] and state["pin_state"] != 2:
                    # Let the registered sync provider perform the eviction.
                    subprocess.run(
                        ["attrib.exe", "+U", "-P", str(path)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    state = inspect(dll, kernel, path)
            except (OSError, subprocess.CalledProcessError) as error:
                state = {"error": str(error)}
            outcome.append({"path": str(path), **state})
        ready = [
            item
            for item in outcome
            if item.get("in_sync") and item.get("pin_state") == 2 and item.get("bytes_on_disk") == 0
        ]
        count = len(ready)
        if count != last:
            completed_models = sum(Path(item["path"]).name == "model.safetensors" for item in ready)
            detail = (
                f", {completed_models}/4 model weights"
                if any(p.name == "model.safetensors" for p in requested)
                else ""
            )
            print(f"Verified online-only: {count}/{len(requested)} files{detail}", flush=True)
            last = count
        if count == len(requested) or time.monotonic() >= deadline:
            receipt.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
            return count == len(requested)
        time.sleep(min(20, max(1, deadline - time.monotonic())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    requested = [*files(CATALOG / "models"), *files(SOURCE_DATASET)]
    if not requested or CATALOG.parent.resolve(strict=True) != CATALOG.parent:
        raise ValueError("The verified models and dataset are not in the expected Yandex path")
    complete = wait_online_only(requested, LOCAL / "online-only-report.json", args.wait_seconds)
    raise SystemExit(0 if complete else 2)


if __name__ == "__main__":
    main()
