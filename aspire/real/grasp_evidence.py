"""Wrist-image clothing offset from the closing line. Evidence only. Units are mm."""

from hashlib import sha256
from stand import a, np
from discovery import visible_evidence


def measure(model, image, state, box, closed_q):
    """Compare the visible blue fabric to the line through both finger tips."""
    if (
        image is None
        or image.shape != (480, 640, 3)
        or len(box) < 5
        or not np.isfinite(box[:5]).all()
        or box[4] < 0.7
    ):
        return None
    x0, y0, x1, y1 = np.rint(box[:4]).astype(int)
    if not (8 <= x0 < x1 <= 632 and 8 <= y0 < y1 <= 472):
        return None
    patch = image[y0:y1, x0:x1]
    blue, green, red = patch.astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((blue - red > 14) & (blue - green > 4) & (blue > 115))
    if len(y) < 200:
        return None
    jaw = a.edges(model, closed_q)[[0, 3], :2] * 1000
    axis = jaw[1] - jaw[0]
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1:
        return None
    normal = np.array([-axis[1], axis[0]]) / length
    pixels = np.column_stack((x + x0, y + y0))
    q = a.geom(np.asarray(state))
    offsets = []
    for height in (10, 19, 30):
        points = a.ground(model, q, a.CAM, pixels, a.TABLE + 0.001 * height) * 1000
        relative = np.median(points, axis=0) - jaw.mean(0)
        offsets.append(round(abs(float(relative @ normal)), 1))
    if not np.isfinite(offsets).all():
        return None
    return dict(
        blue_pixels=len(y),
        estimated_distance_mm=offsets[1],
        at_heights_mm=[10, 19, 30],
        distance_mm=offsets,
        interpretation="Visible fabric to gripper closing line. Approximate, not a motion correction.",
    )


def from_detection(model, folder, phases):
    """Use only the same unannotated image and measured state as the detector."""
    try:
        image, row = visible_evidence(folder)
        if (
            image is None
            or not row
            or not row.get("pose")
            or len(row["boxes"]) != 1
            or sha256(image[:, :, ::-1].tobytes()).hexdigest() != row.get("rgb_sha256")
        ):
            return None
        closed = next(q for name, q, *_ in phases if name == "close")
        return measure(model, image, row["state"], row["boxes"][0], closed)
    except (OSError, KeyError, IndexError, StopIteration, ValueError, TypeError, RuntimeError):
        return None
