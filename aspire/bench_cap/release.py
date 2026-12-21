"""Relative release evidence from unoccluded edges of the goal in wrist images.

No commands or paths. The fit is used only after release. A detector box is not
a footprint. Neither its centre nor this fit constitutes transfer success.
"""

from itertools import combinations
import math
import cv2
import numpy as np


def edge_segments(image, box, project):
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Expected original 640x480 BGR")
    if len(box) < 5 or not np.isfinite(box).all() or not 0.7 <= box[4] <= 1:
        raise ValueError("Unconfirmed figure")
    x0, y0, x1, y1 = box[:4]
    if not (6 < x0 < x1 < 634 and 6 < y0 < y1 < 474):
        raise ValueError("Incomplete figure box")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return []
    out = []
    for line in lines:
        p, q = line.reshape(2, 2).astype(float)
        t = q - p
        length = float(np.linalg.norm(t))
        if length < 32:
            continue
        normal = np.array([-t[1], t[0]]) / length
        uv = p + np.linspace(0.05, 0.95, 17)[:, None] * t
        good = (
            (uv[:, 0] > 8)
            & (uv[:, 0] < 631)
            & (uv[:, 1] > 8)
            & (uv[:, 1] < 471)
            & (
                (uv[:, 0] < x0 - 7)
                | (uv[:, 0] > x1 + 7)
                | (uv[:, 1] < y0 - 7)
                | (uv[:, 1] > y1 + 7)
            )
        )
        if good.sum() < 7:
            continue
        points = uv[good]

        def brightness(d, points=points, normal=normal):
            x, y = np.rint(points + d * normal).astype(int).T
            return image[y, x].astype(float)

        a, b = brightness(6), brightness(-6)
        if a.mean() < b.mean():
            normal = -normal
            a, b = b, a
        idx = (a.min(axis=1) > 165) & (a.max(axis=1) - a.min(axis=1) < 55) & (b.max(axis=1) < 119)
        if idx.mean() < 0.7 or idx.sum() < 7:
            continue
        span = points[idx][[0, -1]]
        mid = span.mean(axis=0)
        try:
            xy = project(np.vstack((span, mid, mid + normal * 6)), 0.0)
        except ValueError:
            continue
        if xy.shape != (4, 2) or not np.isfinite(xy).all():
            continue
        vec = xy[1] - xy[0]
        size = float(np.linalg.norm(vec))
        if not 9 <= size <= 94:
            continue
        n = np.array([-vec[1], vec[0]]) / size
        if (xy[3] - xy[2]) @ n < 0:
            n = -n
        out.append((xy[2], n, size))
    return sorted(out, key=lambda t: -t[-1])[:24]


def fit(segments, side_mm):
    """Intersect orthogonal edge estimates and require a third supporting side."""
    if len(segments) < 3:
        return None
    if not 20 <= side_mm <= 200:
        raise ValueError("Invalid marker size")
    half = side_mm / 2
    mids = np.array([x[0] for x in segments], float)
    normals = np.array([x[1] for x in segments], float)
    weights = np.array([x[2] for x in segments], float)
    if not all(np.isfinite(v).all() for v in (mids, normals, weights)) or np.any(weights <= 0):
        raise ValueError("Invalid line")
    if not np.allclose(np.linalg.norm(normals, axis=1), 1.0):
        raise ValueError("Invalid normal")
    theta = np.arctan2(normals[:, 1], normals[:, 0])
    candidates = []
    for i, j in combinations(range(len(weights)), 2):
        if abs(normals[i] @ normals[j]) > 0.25:
            continue
        ids = [i, j]
        center = np.linalg.solve(normals[ids], (normals[ids] * mids[ids]).sum(axis=1) + half)
        yaw = float(np.angle(np.mean(np.exp(4j * theta[ids]))) / 4)
        for _ in range(3):
            axes = yaw + np.arange(4) * np.pi / 2
            basis = np.c_[np.cos(axes), np.sin(axes)]
            cos = normals @ basis.T
            ix = np.argmax(cos, axis=1)
            ref = basis[ix]
            a = ((center - mids) * ref).sum(axis=1) - half
            b = np.abs(((center - mids) * basis[(ix + 1) % 4]).sum(axis=1))
            ok = (
                (cos.max(axis=1) > 0.973)
                & (np.abs(a) < side_mm * 0.085)
                & (b + weights / 2 < half + 6)
            )
            if len(set(ix[ok])) < 3:
                break
            # Require meaningful visible extent on 3 distinct sides, even when
            # the fourth side lies underneath the figure.
            lengths = np.bincount(ix[ok], weights[ok], minlength=4)
            if (lengths >= 12).sum() < 3 or lengths.sum() < 1.35 * side_mm:
                break
            yaw = float(np.angle(np.average(np.exp(4j * theta[ok]), weights=weights[ok])) / 4)
            w = np.sqrt(weights[ok])
            center = np.linalg.lstsq(
                ref[ok] * w[:, None], ((ref[ok] * mids[ok]).sum(axis=1) + half) * w, rcond=None
            )[0]
        else:
            residual = float(np.sqrt(np.average(a[ok] ** 2, weights=weights[ok])))
            if residual <= 3 and np.isfinite(center).all():
                candidates.append(
                    (
                        lengths.clip(0, side_mm).sum(),
                        center,
                        yaw,
                        int((lengths >= 12).sum()),
                        residual,
                    )
                )
    if not candidates:
        return None
    size, center, yaw, count, rms = max(candidates, key=lambda row: row[0])
    if any(s > 0.82 * size and np.linalg.norm(c - center) > 7 for s, c, *_ in candidates):
        return None
    return dict(
        center_mm=center.round(3).tolist(),
        yaw_deg=round(math.degrees(yaw), 3),
        sides=count,
        fit_rms_mm=round(rms, 3),
        support_mm=round(float(size), 3),
    )


def analyze(images, boxes, project, side_mm=80.0, guard=lambda: None):
    """project(pixels, z_mm) returns measured table XY in mm at height z_mm."""
    result = dict(
        source="wrist_same_image",
        interpretation="box_center_only",
        available=False,
        figure_z_mm=19.0,
        footprint_verified=False,
        frames=[],
    )
    if len(images) != 4 or len(boxes) != 4:
        return result
    for image, box in zip(images, boxes, strict=True):
        guard()
        if image is None or box is None:
            return result
        try:
            edges = edge_segments(image, box, project)
            goal = fit(edges, side_mm)
            if goal is None:
                return result
            uv = np.array(box[:4]).reshape(2, 2).mean(0)
            pts = np.array([project(uv[None, :], z)[0] for z in (0.0, 19.0, 38.0)])
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return result
        delta = pts - goal["center_mm"]
        if not np.isfinite(delta).all():
            return result
        result["frames"].append(
            dict(
                **goal,
                box_xy_mm=pts[1].round(3).tolist(),
                box_minus_marker_mm=delta[1].round(3).tolist(),
                height_probe_mm=delta.round(3).tolist(),
            )
        )
    rows = result["frames"]
    delta = np.array([r["box_minus_marker_mm"] for r in rows])
    centers = np.array([r["center_mm"] for r in rows])
    theta = np.deg2rad([r["yaw_deg"] for r in rows])
    angle = float(np.angle(np.mean(np.exp(4j * theta))) / 4)
    variation = float(np.rad2deg(np.abs(np.angle(np.exp(4j * (theta - angle)))).max() / 4))
    spread = float(
        max(np.linalg.norm(v - np.median(v, axis=0), axis=1).max() for v in (delta, centers))
    )
    result.update(max_spread_mm=round(spread, 3), yaw_spread_deg=round(variation, 3))
    if spread <= 4 and variation <= 5:
        result.update(
            available=True,
            marker_mm=np.median(centers, axis=0).round(2).tolist(),
            box_minus_marker_mm=np.median(delta, axis=0).round(2).tolist(),
            yaw_deg=round(math.degrees(angle), 2),
            min_sides=min(r["sides"] for r in rows),
        )
    return result


def summarize(report):
    """No coordinates for motion. Pass only the relative visual diagnostic to the agent."""
    fields = (
        "source",
        "interpretation",
        "available",
        "footprint_verified",
        "figure_z_mm",
        "box_minus_marker_mm",
        "max_spread_mm",
        "yaw_spread_deg",
        "min_sides",
    )
    return {k: report[k] for k in fields if k in report}
