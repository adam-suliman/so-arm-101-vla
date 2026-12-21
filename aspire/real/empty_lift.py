"""Fresh, vertical-only clearance after a verified empty reset. Never resume the pick."""

from hashlib import sha256
from itertools import takewhile
import time
from types import SimpleNamespace

from home import validate
from nv_support import stop_pressed
from stand import a, pilot, cv2, np, sample, save


def vertical_route(m, cal, state):
    """Plan from fresh registers. Return only the vertical prefix, never a lateral move."""
    g, x = np.array(state["goal"]), np.array(state["measured"])
    loads = state["loads_raw"]
    a.insist(
        state["max_change"] < 0.32
        and min(g[5], x[5]) > 27
        and abs(x[5] - g[5]) < 1.5
        and np.all(abs(x[:5] - g[:5]) < pilot.limits_for_motion(False))
        and loads[1] < 260
        and loads[2] < 300
        and loads[5] < 120,
        "Проверьте пустой захват и удержание",
    )

    def points(v):
        return a.edges(m, a.geom(v))

    origin_xyz = points(x)
    z0 = origin_xyz[:, 2].min()
    a.insist(0.039 < z0 < 0.068, "Не нужна отдельная вертикальная фаза")
    _, full = validate(m, g, x, cal)
    lift = list(takewhile(lambda item: item[0] == "view_lift", full))
    a.insist(0 < len(lift) < len(full), "Нет отдельного отрезка строго вверх")
    ticks = pilot.half_steps(g, lift, pilot.SPEED, pilot.ACCEL, np.ptp(a.PROFILE["gripper_deg"]))
    drift = 0.0
    for bias in (np.zeros(6), x - g):
        base = prior = points(g + bias)
        for name, u, _ in ticks:
            q = a.geom(u + bias)
            pilot.check_view_links(m, q)
            a.pose_check(m, q, 0.038, True)
            xyz = points(u + bias)
            drift = max(drift, float(np.linalg.norm(xyz[:, :2] - base[:, :2], axis=1).max()))
            a.insist(
                name == "view_lift"
                and max(abs((u - g)[[0, 4, 5]])) < 1e-5
                and (xyz[:, 2] - prior[:, 2]).min() >= -1e-6
                and drift < 0.005,
                "Смещение в сторону или вниз",
            )
            prior = xyz
        a.insist(prior[:, 2].min() > 0.067, "Недостаточная высота на выходе")
    report = dict(
        commands=len(ticks),
        joint_error_limit_deg=pilot.limits_for_motion(True).tolist(),
        peak_drift_mm=1000 * drift,
        initial_mm=float(1000 * z0),
        final_mm=float(1000 * prior[:, 2].min()),
        goal=g.tolist(),
        measured=x.tolist(),
        trajectory_sha256=sha256(np.array([u for _, u, _ in ticks]).tobytes()).hexdigest(),
    )
    peak = z0

    def watch(v, prev, u, loads):
        nonlocal peak
        xyz = points(v)
        z = xyz[:, 2].min()
        a.insist(
            g[1] - u[1] < 0.85 or x[1] - v[1] >= 0.16, "Нет отклика плеча при вертикальном отводе"
        )
        drift_now = float(np.linalg.norm(xyz[:, :2] - origin_xyz[:, :2], axis=1).max())
        for index, limit in ((1, 260), (2, 300), (5, 120)):
            a.insist(
                loads[index] < limit,
                f"Нагрузка {a.JOINTS[index]} {loads[index]:.0f} при пороге {limit}",
            )
        a.insist(max(abs((v - x)[[0, 4, 5]])) < 0.65, "Смещение неподвижных осей при подъёме")
        a.insist(abs(v[5] - prev[5]) < 1.5, "Изменение раскрытия при подъёме")
        a.insist(
            z > max(0.039, peak - 0.0015),
            f"Снижение кромки до {z * 1000:.2f} мм, максимум {peak * 1000:.2f} мм",
        )
        a.insist(drift_now < 0.005, f"Боковое смещение при подъёме {drift_now * 1000:.2f} мм")
        peak = max(peak, z)

    return lift, report, watch


def inspect_low_start(s, state):
    return supervised_lift(s, state, None)


def supervised_lift(s, state, proof):
    """An operator inspects the joint before a new vertical move from low clearance."""
    import tkinter as tk

    w = s.win
    a.insist(not w.ready and w.auto_once and w.servo_substeps == 2, "Ожидался неактивный старт")
    g, x = np.array(state["goal"]), np.array(state["measured"])
    confirmed = proof is not None and getattr(s, "low_inspection", None) is state
    if proof is not None:
        a.insist(confirmed, "Нужен осмотр перед выбором Astra")
        s.low_inspection = None

    def confirm():
        nonlocal confirmed
        if w.api.GetForegroundWindow() == w.hwnd and not w.cancel:
            confirmed = True

    button = tk.Button(
        w.win,
        text="Плечо, кабель и поле свободны · разрешить подъём",
        font=("Segoe UI", 10, "bold"),
        takefocus=False,
        command=confirm,
        bg="#79ebc8",
    )
    button.bind("<KeyPress-space>", lambda _: "break")
    button.bind("<KeyRelease-space>", lambda _: "break")
    if proof is None:
        button.pack(before=w.pic, pady=4)
        w.win.geometry(f"450x{w.win.winfo_height() + 44}")
    start = None
    next_check = 0.0
    try:
        while True:
            now = time.perf_counter()
            if confirmed and proof is None:
                a.insist(not stop_pressed() and not w.ready, "Стоп при осмотре")
                s.low_inspection = state
                s.log("operator_inspection", shoulder_and_cable_clear=True)
                return
            _, stamp, frame = s.cam.sample
            a.insist(
                not stop_pressed() and not w.ready and 0 <= now - stamp < 0.25,
                "Стоп или нет свежего кадра",
            )
            if confirmed and start is None:
                start = now
                button.config(state="disabled")
            left = 5 - (now - start) if start is not None else None
            w.show(
                frame,
                "Осмотрите плечо и кабель · без движения"
                if left is None
                else f"Вертикальный отвод через {max(0, int(np.ceil(left)))} с",
            )
            if now >= next_check or (left is not None and left <= 0):
                s.arm.inspect()
                v = s.arm.get()
                loads = abs(s.arm.get("Present_Load", False))
                a.insist(
                    max(abs(s.arm.get("Goal_Position") - g)) < 0.1
                    and max(abs(v - x)) < 0.32
                    and loads[1] < 260
                    and loads[2] < 300
                    and loads[5] < 120
                    and abs(v[5] - g[5]) < 1.5,
                    "Изменились поза или нагрузка перед отводом",
                )
                next_check = now + 0.25
            if left is not None and left <= 0:
                break
            time.sleep(0.012)
    finally:
        button.destroy()
    fresh = sample(s.arm, s.m)
    path, report, guard = vertical_route(s.m, s.cal, fresh)
    a.insist(
        fresh["calibration"] == state["calibration"]
        and max(abs(np.subtract(fresh["measured"], x))) < 0.32
        and report["trajectory_sha256"] == proof["trajectory_sha256"]
        and not stop_pressed(),
        "Маршрут или поза изменились до подъёма",
    )
    folder = s.root / "startup-lift"
    folder.mkdir()
    save(
        folder / "plan.json", dict(report, operator_checked=True, calibration=fresh["calibration"])
    )
    w.ready = True
    w.deadline = time.perf_counter() + 20
    a.insist(w.held(), "Стоп перед подъёмом")
    opts = SimpleNamespace(
        stage="overview",
        control="aspire_view",
        pilot=False,
        source=None,
        view_start=np.array(fresh["measured"]),
        start_model=s.m,
        empty_lift=guard,
    )
    outcome = pilot.execute(
        s.arm, s.cam, s.m, folder, path, g, opts, None, None, window=w, title="ASPIRE · "
    )
    after = sample(s.arm, s.m)
    save(folder / "measured.json", after)
    a.insist(
        outcome == "complete"
        and after["min_edge_mm"] > 67
        and after["max_change"] < 0.32
        and max(abs(np.subtract(after["measured"], after["goal"]))) < 4.5
        and w.held(),
        "Нет подтверждения высокого отвода",
    )
    save(folder / "done.json", dict(result="raised", height_mm=after["min_edge_mm"]))
    w.deadline = time.perf_counter() + 120


def compare(before, current, *, settling=False):
    a.insist(
        before is not None and current is not None and before.shape == current.shape,
        "Нет пары кадров",
    )
    diff = cv2.absdiff(before, current).max(2)
    # Only the old fault frame precedes mechanical settling. The moving scene
    # and camera-fixed fingers have different optical flow. Never warp live checks.
    if settling and (diff > 40).mean() >= 0.025:
        first, now = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, current)]
        pts = cv2.goodFeaturesToTrack(first, 150, 0.01, 8)
        a.insist(pts is not None and len(pts) >= 24, "Недостаточно точек сравнения")
        paired, status, _ = cv2.calcOpticalFlowPyrLK(first, now, pts, None)
        ok = status[:, 0] == 1
        a.insist(ok.sum() >= 24, "Не сопоставлены точки наблюдения")
        affine, inliers = cv2.estimateAffinePartial2D(pts[ok], paired[ok])
        a.insist(
            affine is not None
            and inliers.sum() >= max(24, 0.55 * ok.sum())
            and abs(affine[0, 0] - 1) < 0.04
            and abs(affine[0, 1]) < 0.025
            and np.linalg.norm(affine[:, 2]) < 14,
            "Смена сцены при стабилизации",
        )
        shifted = cv2.warpAffine(before, affine, first.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        diff = np.minimum(diff, cv2.absdiff(shifted, current).max(2))
    a.insist((diff > 40).mean() < 0.025, "Сцена изменилась перед подъёмом")
