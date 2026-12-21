"""Stationary perception and short-term visual memory for SO-101 System 2.
No motion API. A hint can select a viewpoint, never authorize a grasp.
"""

from time import perf_counter, sleep
from stand import a, np, cv2, read, save, RUNS


def square(model, x, image):
    """Fit a white quadrilateral in the table plane, independent of expected XY."""
    if image is None:
        return None
    mask = cv2.inRange(image, (235, 235, 235), (255, 255, 255))
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if area < 3200:
            continue
        hull = cv2.convexHull(contour)
        if area < cv2.contourArea(hull) * 0.84:
            continue
        poly = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)[:, 0, :]
        if len(poly) != 4 or np.any(poly < 3) or np.any(poly >= [637, 477]):
            continue
        try:
            pts = a.ground(model, a.geom(x), a.CAM, poly, a.TABLE) * 1000
        except ValueError:
            continue
        center, size, _ = cv2.minAreaRect(pts.astype("float32"))
        side = 1000 * float(a.CELL["goal_size_xy_m"][0])
        if min(size) < 0.78 * side or max(size) > 1.24 * side or max(size) > 1.25 * min(size):
            continue
        if cv2.contourArea(pts.astype("float32")) < 0.69 * np.prod(size):
            continue
        # Identification is independent of the fixed placement path. Never redirect
        # that path to an arbitrary image coordinate or a displaced square.
        margin = side * 0.5 - max(abs(np.array(center) - a.IK["drop_mm"]))
        candidates.append(
            dict(
                center_mm=np.round(center, 2).tolist(),
                size_mm=np.round(size, 2).tolist(),
                polygon=poly.tolist(),
                covers_drop=bool(margin > 6),
            )
        )
    return candidates[0] if len(candidates) == 1 else None


def pair(first, last):
    return bool(
        first
        and last
        and np.linalg.norm(np.subtract(first["center_mm"], last["center_mm"])) < 10
        and first["covers_drop"] == last["covers_drop"]
    )


def suit(image, box):
    """Reject the table/cable false positive. Partial observations stay search hints."""
    if image is None or len(box) < 6 or box[4] < 0.55 or box[5] != 0:
        return False
    x, y, u, v = np.rint(box[:4]).astype(int)
    crop = image[max(0, y) : v, max(0, x) : u]
    if not crop.size:
        return False
    blue, green, red = cv2.split(crop.astype(np.int16))
    return bool(
        ((blue - red > 22) & (blue - green > 5) & (blue > 170)).mean() > 0.035
        and (crop.min(2) > 205).mean() > 0.10
    )


def credible(image, row):
    boxes = row.get("boxes", [])
    return len(boxes) == 1 and suit(image, boxes[0])


def visible_evidence(folder):
    path = folder / "detections.json"
    if not path.exists():
        return None, None
    data = read(path)
    if not data["history"] or data["reason"] == "station_timeout":
        return None, None
    image = cv2.imread(str(folder / "detected.png")) if (folder / "detected.png").exists() else None
    return image, data["history"][-1]


def wider_pose(model, row):
    """Project the visible extent, never a completed silhouette or a grasp center."""
    x, y, u, v = row["boxes"][0][:4]
    if not (x < 8 or u > 632 or y < 8 or v > 472):
        return None
    pixels = np.float32([[160, 120], [320, 120], [320, 360], [160, 360]])
    try:
        here = a.geom(row["state"])
        extent = a.ground(model, here, a.CAM, [[x, y], [x, v], [u, v], [u, y]], a.TABLE + 0.019)
    except ValueError:
        return None
    center = extent.mean(0)
    bearing = -np.rad2deg(np.arctan2(center[1], center[0]))
    best = None
    margin = 8.0
    # Try a small set of calibrated pitches at several azimuths. All planned
    # moves, including this proposal, still pass the regular live survey checks.
    for pan in np.unique(np.clip(bearing + np.array([-12.0, 0.0, 12.0]), -46, 46)):
        for tilt, elbow, wrist in [
            (-12, -4, 91),
            (-36, 24, 90),
            (-42, 2, 94),
            (-39, 1, 94),
            (-27, -3, 90),
            (2, -29, 83),
        ]:
            q = a.rad([pan, tilt, elbow, wrist, 0, 28])
            try:
                a.pose_check(model, q, 0.067)
                a.pose_check(model, q + a.rad([0, 4, 2.5, 0, 0, 0]), 0.053, True)
                plane = a.ground(model, q, a.CAM, pixels, a.TABLE + 0.019)
                matrix = cv2.getPerspectiveTransform(plane.astype(np.float32), pixels)
                points = cv2.perspectiveTransform(extent[None], matrix)[0]
            except (RuntimeError, ValueError):
                continue
            left, top = points.min(0)
            right, bottom = points.max(0)
            score = min(left, 365 - right, top, 480 - bottom)
            if score > margin:
                best, margin = q, score
    return best


class Sightings:
    def __init__(self):
        self.square = None
        self.rabbit = None
        self.deferred = None
        self.widened = False
        self.wide = None

    @property
    def ready(self):
        return bool(self.square and self.square["covers_drop"])

    def record(self, model, folder, goal, obs, hint, before=None):
        """before is a distinct frame captured at this same stationary viewpoint."""
        image, row = visible_evidence(folder)
        if row is None or image is None:
            return hint
        found = square(model, row["state"], image)
        if (
            before
            and before[0] != row["index"]
            and pair(square(model, row["state"], before[1]), found)
        ):
            self.square = dict(found, folder=folder.name)
        if obs:
            self.wide = None
            self.rabbit = dict(
                folder=folder.name,
                confirmed=True,
                xy_mm=np.round(np.array(obs["xy"]) * 1000, 1).tolist(),
            )
            self.deferred = None if self.ready else np.array(goal)
        elif hint is not None:
            if not credible(image, row):
                return None
            if not self.widened:
                self.wide = wider_pose(model, row)
            self.rabbit = dict(
                folder=folder.name,
                confirmed=False,
                xy_mm=np.round(np.array(hint) * 1000, 1).tolist(),
                left_clipped=bool(row["boxes"][0][0] < 8),
                width_px=round(row["boxes"][0][2] - row["boxes"][0][0]),
            )
        return hint

    def info(self, queue):
        return dict(
            rabbit=self.rabbit,
            square=self.square,
            drop_confirmed=self.ready,
            suggested_square_views=[] if self.ready else [i for i in (5, 8, 4) if i in queue],
        )

    def destinations(self, goal):
        result = {}
        if self.ready and self.deferred is not None and max(abs(self.deferred - goal)) > 0.5:
            result["revisit"] = a.geom(self.deferred)
        if self.wide is not None and not self.widened and max(abs(a.act(self.wide) - goal)) > 0.5:
            result["widen"] = self.wide
        return result


def watch_frame(s, img, x):
    """Use only the local detector during standby. Never return motion commands."""
    paper = square(s.m, x, img)
    boxes = a.detect(s.proc, img)["boxes"]
    rabbit = None
    if len(boxes) == 1 and suit(img, boxes[0]):
        try:
            obs = a.white_rabbit(s.m, a.geom(x), a.CAM, img[:, :, ::-1], boxes[0], a.TABLE)
            rabbit = dict(confirmed=True, xy_mm=np.round(np.array(obs["xy"]) * 1000, 1).tolist())
        except ValueError:
            rabbit = dict(confirmed=False)
    return dict(square=paper, rabbit=rabbit)


def signature(found):
    paper = found["square"]
    rabbit = found["rabbit"]
    return (
        bool(paper),
        bool(paper and paper["covers_drop"]),
        bool(rabbit),
        bool(rabbit and rabbit["confirmed"]),
    )


def wait_for_change(s, free):
    """Stationary standby. Stop controls, live pose, voltage, load and camera remain active."""
    w = s.win
    a.insist(w.held() and free(s), "Нет свободной позы для наблюдения")
    goal, x = s.arm.get("Goal_Position"), s.arm.get()
    w.ready = False
    s.pause_planner()
    s.log("standby")
    print("ASPIRE · поиск на месте · ожидаю кролика или белый квадрат · без движения", flush=True)
    last_frame = -1
    checked = sampled = float("-inf")
    previous = baseline = None
    count = 0
    while True:
        i, stamp, img = s.cam.sample
        now = perf_counter()
        # show() pumps the stop keys and window events even while disarmed.
        w.show(img, "Ищу кролика и квадрат · без движения")
        a.insist(
            not w.ready and not (RUNS / "STOP").exists() and 0 <= now - stamp < 0.25,
            "Стоп или устаревший кадр при ожидании",
        )
        if now - checked >= 0.25:
            s.arm.inspect()
            a.insist(
                free(s)
                and max(abs(s.arm.get("Goal_Position") - goal)) < 0.1
                and max(abs(s.arm.get() - x)) < 0.8,
                "Поза или нагрузка изменилась при ожидании",
            )
            checked = now
        if i == last_frame or now - sampled < 0.16:
            sleep(0.012)
            continue
        last_frame, sampled = i, now
        found = watch_frame(s, img, x)
        if perf_counter() - stamp > 0.25:
            previous = None
            count = 0
            continue
        key = signature(found)
        count = count + 1 if previous == key else 1
        previous = key
        if count < 3:
            continue
        if baseline is None:
            baseline = key
        elif any(seen and not old for seen, old in zip(key, baseline, strict=True)):
            save(s.root / f"appeared-{s.n}-{s.segment}.json", dict(frame=i, **found))
            s.log("appeared", frame=i, **found)
            return
        else:
            baseline = key
