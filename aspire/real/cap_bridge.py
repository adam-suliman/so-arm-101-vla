"""Isolated stdio MCP transport. No robot imports, ports, or arbitrary path arguments from tools."""

import base64
import errno
import json
from pathlib import Path
import sys
import time


def transient_access(exc):
    # CPython can return just EACCES for an NT sharing/lock violation.
    code = getattr(exc, "winerror", None)
    return code in (5, 32, 33) if code is not None else exc.errno in (None, errno.EACCES)


def read_published(path):
    """Retry only this immutable reply or frame, never the enclosing MCP call."""
    for delay in (0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.2):
        try:
            return path.read_bytes()
        except PermissionError as exc:
            if not transient_access(exc):
                raise
            time.sleep(delay)
    return path.read_bytes()


def tool(name, description, fields):
    return dict(
        name=name,
        description=description,
        inputSchema=dict(
            type="object", properties=fields, required=list(fields), additionalProperties=False
        ),
    )


TOOLS = [
    tool(
        "cap_observe",
        "Wait for the next stable wrist image, options and one-use observation ID.",
        {},
    ),
    tool(
        "cap_step",
        "Request exactly one listed action for the observation. Check result for mid-motion image or end.",
        dict(
            observation=dict(type="string", description="ID from the latest observation"),
            action=dict(
                type="string",
                enum=[
                    "observe",
                    "return_view",
                    "reobserve",
                    "scan",
                    "reframe",
                    "revisit",
                    "widen",
                    "pick",
                    "already",
                    "retry",
                    "skill",
                ],
            ),
            view=dict(type="integer", description="Listed scan ID, otherwise -1"),
            reason=dict(type="string", description="One short visual justification"),
        ),
    ),
]
ISAAC_PROGRAM = tool(
    "cap_program",
    "Submit one new named Isaac-only skill for this observation, in literal Python calls.",
    dict(
        observation=dict(type="string"),
        name=dict(type="string"),
        code=dict(type="string"),
        reason=dict(type="string"),
    ),
)


def exchange(root, index, name, args):
    req = root / f"{index:03}.req"
    tmp = req.with_suffix(".part")
    # A restarted MCP process starts counting at one. It must not overwrite
    # the original requests or consume decisions already acknowledged.
    payload = json.dumps(dict(tool=name, args=args, t=time.perf_counter()), allow_nan=False)
    with tmp.open("x", encoding="utf-8") as out:
        out.write(payload)
    try:
        if req.exists() or (root / "closed").exists():
            raise RuntimeError("Request already published or session closed")
        tmp.replace(req)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    reply = req.with_suffix(".reply")
    start = time.monotonic()
    while not reply.exists():
        if (root / "closed").exists() or time.monotonic() - start > 85:
            raise RuntimeError("Session closed or observation expired")
        time.sleep(0.012)
    result = json.loads(read_published(reply))
    count = result.pop("_images", 0)
    if type(count) is not int or not 0 <= count <= 8:
        raise ValueError("Invalid image count")
    content = [dict(type="text", text=json.dumps(result, ensure_ascii=False, allow_nan=False))]
    for i in range(count):
        data = read_published(root / f"{index:03}-{i}.jpg")
        content.append(
            dict(type="image", mimeType="image/jpeg", data=base64.b64encode(data).decode("ascii"))
        )
    return dict(content=content)


def main(root):
    index = 0
    for line in sys.stdin.buffer:
        message = json.loads(line)
        if "id" not in message:
            continue
        method = message.get("method")
        params = message.get("params") or {}
        response = dict(jsonrpc="2.0", id=message["id"])
        if method == "initialize":
            response["result"] = dict(
                protocolVersion=params.get("protocolVersion", "2025-06-18"),
                capabilities=dict(tools={}),
                serverInfo=dict(name="so101", version="1.0"),
            )
        elif method == "ping":
            response["result"] = {}
        elif method == "tools/list":
            response["result"] = dict(tools=TOOLS)
        elif method in ("resources/list", "resources/templates/list"):
            response["result"] = {
                "resources" if method == "resources/list" else "resourceTemplates": []
            }
        elif (
            method == "tools/call"
            and params.get("name") in {t["name"] for t in TOOLS}
            and index < 99
        ):
            index += 1
            try:
                response["result"] = exchange(
                    root, index, params["name"], params.get("arguments", {})
                )
            except (OSError, ValueError, RuntimeError) as exc:
                response["result"] = dict(isError=True, content=[dict(type="text", text=str(exc))])
        else:
            response["error"] = dict(code=-32601, message="Unknown method or exhausted call budget")
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[2:] == ["--isaac"]:
        TOOLS[1] = ISAAC_PROGRAM
    elif sys.argv[2:] == ["--observer"]:
        spec = TOOLS[1]["inputSchema"]
        spec["properties"]["overlap"] = dict(
            type="string",
            enum=["full", "partial", "off", "unknown"],
            description="Only on verify after release. Stable toy footprint on the square. Otherwise unknown.",
        )
        spec["required"].append("overlap")
    main(Path(sys.argv[1]))
