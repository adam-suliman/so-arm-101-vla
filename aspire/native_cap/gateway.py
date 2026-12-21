"""An ephemeral loopback-only ASPIRE MCP server with an observation panel."""

from io import BytesIO
import math
import secrets
import numpy as np
from PIL import Image
from cap_harness.agent.server import create_app
from native_cap.contract import read_bytes


def panel(images):
    if not 1 <= len(images) <= 8:
        raise ValueError("The station requires one to eight camera frames")
    w = max(i.shape[1] for i in images)
    h = max(i.shape[0] for i in images)
    columns = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / columns)
    result = np.zeros((h * rows, w * columns, 3), dtype=np.uint8)
    for i, x in enumerate(images):
        r, c = divmod(i, columns)
        result[r * h : r * h + x.shape[0], c * w : c * w + x.shape[1]] = x
    return result


def camera_data(folder, i, reply):
    images = []
    for j in range(reply["_images"]):
        with Image.open(BytesIO(read_bytes(folder / f"{i:03}-{j}.jpg"))) as img:
            images.append(np.asarray(img.convert("RGB")).copy())
    return panel(images)


class LocalSession:
    """Route a single unguessable transient MCP path, with no steering interface."""

    def __init__(self, session):
        self.app = create_app(session)
        self.route = "/" + secrets.token_urlsafe(32)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if (
            scope["type"] != "http"
            or (scope.get("client") or [""])[0] != "127.0.0.1"
            or scope.get("path") not in (self.route + "/mcp/", self.route + "/health")
        ):
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            await send({"type": "http.response.start", "status": 404, "headers": []})
            return await send({"type": "http.response.body", "body": b""})
        path = scope["path"][len(self.route) :]
        return await self.app(dict(scope, path=path, raw_path=path.encode("ascii")), receive, send)
