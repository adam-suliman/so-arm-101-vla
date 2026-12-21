"""Publish a coherent preview without stalling the telemetry reader on Windows."""

from hashlib import sha256
import json
import time


def replace_preview(tmp, target):
    # On Windows a transient reader may not grant FILE_SHARE_DELETE.
    for delay in (0, 0.004, 0.008, 0.016, 0.032):
        if delay:
            time.sleep(delay)
        try:
            tmp.replace(target)
            return True
        except PermissionError:
            continue
    return False


def publish(root, row, jpeg):
    tmp = root / "sample.jpg"
    tmp.write_bytes(jpeg)
    if not replace_preview(tmp, root / "latest.jpg"):
        return False
    meta = dict(row, jpeg_sha256=sha256(jpeg).hexdigest())
    tmp = root / "latest.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return replace_preview(tmp, root / "latest.json")
