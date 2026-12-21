"""Passive SO-101 observer. Servo callbacks only hand off references to immutable frames."""

from collections import deque
from threading import Event, Thread
from time import perf_counter, sleep
import json
import math

from stand import a, cv2, np, RUNS, read, save
from discovery import suit

STORE = RUNS / "observer"
LIBRARY = STORE / "skills"
TRANSIT = ("lift", "transfer", "lower")
UNKNOWN = dict(center="unknown", overlap="unknown", stable=None)


def append(path, data):
    with path.open("a", encoding="utf8") as out:
        out.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def bbox(img, boxes):
    if len(boxes) != 1 or len(boxes[0]) != 6:
        return None
    x, y, u, v, conf, label = boxes[0]
    if (
        not np.isfinite(boxes[0]).all()
        or label != 0
        or not 0.7 <= conf <= 1
        or not (6 < x < u < 634 and 6 < y < v < 474)
        or not suit(img, boxes[0])
    ):
        return None
    return [round(float(c), 2) for c in (x, y, u, v, conf)]


def estimate(points, stamps, square):
    """Geometric proxy only. A centered box does not imply full containment."""
    result = dict(UNKNOWN)
    if (
        len(stamps) != 4
        or len(points) != 4
        or any(p is None for p in points)
        or not np.isfinite(stamps).all()
        or not np.isfinite(points).all()
        or any(i >= j or t >= u for (i, t), (j, u) in zip(stamps, stamps[1:], strict=False))
        or stamps[-1][1] - stamps[0][1] < 1
    ):
        return result
    xy = np.median(points, axis=0)
    drift = float(np.max(np.ptp(points, axis=0)))
    result.update(
        stable=drift <= 4.0, spread_mm=round(drift, 2), estimated_xy_mm=xy.round(2).tolist()
    )
    if not result["stable"]:
        return result
    if not square or not square.get("covers_drop"):
        result["reference"] = "no_confirmed_square"
        return result
    delta = np.abs(xy - np.array(square["center_mm"]))
    margin = float(np.min(np.array(a.CELL["goal_size_xy_m"]) * 500 - delta))
    result.update(
        reference="observed_square",
        margin_mm=round(margin, 2),
        center="inside" if margin > 6 else "outside" if margin < -6 else "unknown",
    )
    return result


def measure_release(model, proc, images, stamps, state, square, guard=lambda: None):
    points = []
    boxes = []
    for image in images:
        guard()
        box = bbox(image, a.detect(proc, image)["boxes"]) if image is not None else None
        boxes.append(box)
        point = None
        if box and state is not None:
            pixel = np.asarray(box[:4]).reshape(2, 2).mean(0)
            try:
                point = a.ground(model, a.geom(state), a.CAM, [pixel], a.TABLE + 0.019)[0] * 1000
                if not np.isfinite(point).all():
                    point = None
            except ValueError:
                pass
        points.append(point)
    guard()
    return dict(estimate(points, stamps, square), boxes=boxes, frames=stamps)


class Overhead:
    """Explicit opt-in. Frames are visual context only, never world coordinates."""

    def __init__(self, index):
        wrist = next(iter(a.read("configs/hardware.local.json")["cameras"].values()))[
            "index_or_path"
        ]
        if index < 0 or index == wrist:
            raise ValueError("Нужен отдельный индекс камеры над столом")
        self.index = index
        self.sample = None
        self.done = Event()

    def __enter__(self):
        self.cam = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        self.cam.set(3, 640)
        self.cam.set(4, 480)
        self.worker = Thread(target=self._read, daemon=True, name="observer-top")
        self.worker.start()
        for _ in range(150):
            if self.sample is not None:
                return self
            sleep(0.02)
        self.__exit__()
        raise RuntimeError("Нет кадров второй камеры")

    def _read(self):
        while not self.done.is_set():
            ok, frame = self.cam.read()
            if not ok or frame is None:
                return
            t = perf_counter()
            self.sample = (t, frame)

    def __exit__(self, *args):
        self.done.set()
        self.worker.join(1)
        if not self.worker.is_alive():
            self.cam.release()


class Trace:
    """Only describe what was observed. Loss of visibility alone cannot establish a drop."""

    def __init__(self, folder, detector, grana=None):
        self.folder = folder
        self.detector = detector
        self.grana = grana
        self.summary = dict(samples=0, events=[], phases=[], placement=dict(UNKNOWN))
        self.latest = None
        self.previous = None
        self.anchor = None
        self.lost = 0
        self.risk = None
        self.count = 0
        self.keyframes = {}

    def process(self, phase, jaw, command, sample, top=None):
        index, stamp, frame = sample
        start = perf_counter()
        box = bbox(frame, self.detector(frame))
        if self.grana is not None:
            self.grana.feed(index, stamp, frame, None if top is None else top[1])
        status = "visible" if box else "unconfirmed"
        if phase == "close" and self.previous != "close":
            self.anchor = None
            self.lost = 0
            self.risk = None
            self.keyframes.clear()
        if phase in TRANSIT:
            center = np.array(box[:4]).reshape(2, 2).mean(0) if box else None
            if self.anchor is None and center is not None and jaw >= 9:
                self.anchor = center
            shift = (
                None
                if center is None or self.anchor is None
                else float(np.linalg.norm(center - self.anchor))
            )
            problem = (
                "jaw_closed"
                if jaw < 9
                else "lost_sight"
                if box is None
                else "object_shift"
                if shift is not None and shift > 55
                else None
            )
            self.lost = self.lost + 1 if problem and self.risk == problem else int(bool(problem))
            self.risk = problem
            if self.lost >= 3:
                status = problem
            elif problem is None:
                status = "held_evidence"
            else:
                status = "uncertain"
        row = dict(
            frame=index,
            t=stamp,
            phase=phase,
            jaw=round(jaw, 2),
            command=round(command, 2),
            box=box,
            status=status,
            ms=round((perf_counter() - start) * 1000, 2),
        )
        if top is not None:
            row["overhead_delta_ms"] = round((top[0] - stamp) * 1000, 2)
        if self.grana is not None:
            grana = self.grana.latest
            if grana and 0 <= stamp - grana["captured"] < 3:
                row["grana"] = grana
        self.count += 1
        events = self.summary["events"]
        if status in ("lost_sight", "object_shift", "jaw_closed") and self.lost == 3:
            events = (events + [dict(frame=index, phase=phase, alert=status)])[-10:]
            print("OBSERVER ·", phase, status, index, flush=True)
        phases = self.summary["phases"]
        if phase != self.previous:
            phases = (phases + [phase])[-18:]
            if phase in TRANSIT or phase in ("close", "release", "verify"):
                print("OBSERVER ·", phase, status, flush=True)
        if phase != self.previous or (self.lost == 3 and phase in TRANSIT):
            label = f"{self.count:06}-{index}"
            cv2.imwrite(str(self.folder / (label + "-wrist.jpg")), frame)
            if top:
                cv2.imwrite(str(self.folder / (label + "-overhead.jpg")), top[1])
        if phase in TRANSIT:
            self.keyframes[phase] = (index, frame)
        self.previous = phase
        self.latest = row
        self.summary = dict(
            self.summary, samples=self.count, events=events, phases=phases, last=row
        )
        append(self.folder / "frames.jsonl", row)


class Observer:
    def __init__(self, stack, root, args):
        from vision import yolo

        folder = root / "observer"
        folder.mkdir()
        self.folder = folder
        self.area = args.area
        self.relative_release = bool(getattr(args, "nv_session", False))
        self.top = None
        grana = None
        if args.grana_port is not None:
            from grana_live import Grana

            grana = Grana(
                args.grana_port, a.CELL["task_instruction"], folder, args.overhead is not None
            )
            stack.callback(grana.close)
        if args.overhead is not None:
            self.top = stack.enter_context(Overhead(args.overhead))
        # Separate worker and pipes. A motion sample cannot consume the planner's detector reply.
        self.worker_proc, _ = yolo(stack, folder)
        self.trace = Trace(folder, lambda image: a.detect(self.worker_proc, image)["boxes"], grana)
        self.pending = deque(maxlen=1)
        self.done = Event()
        self.last_stamp = -math.inf
        self.last_phase = None
        self.error = None
        self.placement = dict(UNKNOWN)
        self.submitted = 0
        self.lesson = None
        self.loaded_area = None
        self.worker = Thread(target=self._consume, daemon=True, name="observer-wrist")
        self.worker.start()
        stack.callback(self.close)

    def motion(self, phase, jaw, command, sample):
        # One producer, one consumer. Discard obsolete samples, no disk, model or wait here.
        _, stamp, _ = sample
        if (
            stamp <= self.last_stamp
            or not 0 <= perf_counter() - stamp < 0.14
            or (phase == self.last_phase and stamp - self.last_stamp < 0.095)
        ):
            return
        self.last_stamp, self.last_phase = stamp, phase
        top = self.top.sample if self.top else None
        if top and abs(top[0] - stamp) > 0.12:
            top = None
        self.submitted += 1
        self.pending.append((phase, jaw, command, sample, top))

    def _consume(self):
        try:
            while not self.done.is_set() or self.pending:
                if self.pending:
                    self.trace.process(*self.pending.popleft())
                else:
                    self.done.wait(0.008)
        except Exception as exc:
            self.error = str(exc)[:250]
            print("OBSERVER · ошибка наблюдения", self.error, flush=True)

    def release(self, s, folder, stamps, square):
        def guard():
            s.win.show(s.cam.sample[2], "Observer · оценка размещения")
            a.insist(s.win.held(), "Остановлено")
            s.arm.inspect()

        images = [cv2.imread(str(folder / f"goal-{i}.png")) for i in range(4)]
        state = s.arm.get()
        self.placement = measure_release(s.m, s.proc, images, stamps, state, square, guard)
        if self.relative_release and self.placement.get("stable"):
            from bench_cap.release import analyze, summarize

            q = a.geom(state)

            def project(uv, z_mm):
                return a.ground(s.m, q, a.CAM, uv, a.TABLE + z_mm * 0.001) * 1000.0

            relative = analyze(
                images,
                self.placement["boxes"],
                project,
                1000 * float(a.CELL["goal_size_xy_m"][0]),
                guard,
            )
            guard()
            save(
                self.folder / "release-relative.json", dict(relative, joint_deg_pct=state.tolist())
            )
            self.placement["relative_release"] = summarize(relative)
        save(self.folder / "placement.json", self.placement)
        print("OBSERVER center", self.placement["center"], flush=True)

    def verdict(self, overlap, reason):
        # Keep the agent's judgement, but do not publish a full placement if
        # independent motion or center evidence is missing or contradicts it.
        verified = overlap
        if overlap == "full" and (
            self.placement.get("center") != "inside" or self.placement.get("stable") is not True
        ):
            verified = "unknown"
        self.placement = dict(
            self.placement, overlap=verified, visual_overlap=overlap, visual_reason=reason
        )
        save(self.folder / "placement.json", self.placement)
        print("OBSERVER overlap", verified, flush=True)

    def preview(self, image):
        # Annotate a copy for the operator. Never feed overlays to the detector, the log or Astra.
        row = self.trace.latest
        now = perf_counter()
        if self.error:
            label = "Observer unavailable"
            color = (60, 150, 255)
        elif row is not None and 0 <= now - row["t"] < 0.35:
            label = "Observer  " + row["status"]
            color = (
                (130, 255, 140) if row["status"] in ("visible", "held_evidence") else (60, 190, 255)
            )
            grana = self.trace.grana.latest if self.trace.grana else None
            if grana and "progress_D" in grana and 0 <= now - grana["captured"] < 2:
                label += f"   Grana D {grana['progress_D']:.2f}"
        else:
            return image
        result = image.copy()
        cv2.rectangle(result, (0, 0), (min(639, 18 * len(label)), 40), (35, 26, 15), -1)
        cv2.putText(result, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        return result

    def enrich(self, state, images):
        images = list(images)
        area = state.get("area", self.area)
        if self.loaded_area != area:
            path = STORE / (area + "-lesson.json")
            self.lesson = read(path) if path.is_file() else None
            self.loaded_area = area
        summary = self.trace.summary
        evidence = dict(
            events=summary["events"][-3:], lesson=self.lesson, extra_images=[], error=self.error
        )
        last = self.trace.latest
        if last is not None:
            age = perf_counter() - last["t"]
            if 0 <= age <= 3:
                evidence["motion"] = dict(last, age_s=round(age, 3))
        if self.trace.grana is not None:
            latest = self.trace.grana.latest
            if latest and 0 <= perf_counter() - latest["captured"] <= 3:
                evidence["grana"] = latest
            else:
                evidence["grana"] = dict(available=False)
        if state["phase"] == "verify" and state.get("result") == "released":
            evidence["placement"] = self.placement
            for phase in ("lift", "transfer"):
                if phase in self.trace.keyframes:
                    index, img = self.trace.keyframes[phase]
                    images.append(img)
                    evidence["extra_images"].append(dict(history=phase, frame=index))
        if self.top:
            top = self.top.sample
            if top and 0 <= perf_counter() - top[0] <= 0.2:
                images.append(top[1])
                evidence["extra_images"].append(
                    dict(camera="overhead", age_ms=round((perf_counter() - top[0]) * 1000))
                )
            else:
                evidence["overhead_missing"] = True
        return dict(state, observer=evidence), images

    def close(self):
        self.done.set()
        self.worker.join(1)
        if self.worker.is_alive():
            self.worker_proc.terminate()
            self.worker.join(1)
            self.error = "Detector did not finish"
        save(
            self.folder / "summary.json",
            dict(
                self.trace.summary,
                placement=self.placement,
                submitted=self.submitted,
                error=self.error,
                last_grana=self.trace.grana.latest if self.trace.grana else None,
            ),
        )
