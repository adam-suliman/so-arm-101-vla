"""Аппаратные стадии разделены по процессам. Не обращаться к стенду или внешним службам."""

from __future__ import annotations

import os
import sys
from zipfile import ZipFile, ZIP_STORED
import hashlib

from simv4_isaac_compact import digest, file_sha, folder, insist


def render_views(stage, d, job, mark, check):
    """Одна запястная текстура. Пишем кадры сразу в последовательный контейнер."""
    import numpy as np

    first = True
    views = []
    for requested in job["views"]:
        check()
        states = np.ascontiguousarray(requested["states"], dtype=np.float32)
        n = 9 if job["generation"] == 0 else 1
        insist(
            states.shape == (n, 13)
            and np.isfinite(states).all()
            and digest(states) == requested["state_sha256"],
            "Неверное физическое состояние для съёмки",
        )
        np.testing.assert_allclose(np.linalg.norm(states[:, 9:13], axis=1), 1, atol=1e-5, rtol=0.0)
        q = np.ascontiguousarray(states[:, :6])
        path = d / f"in-{requested['slot']:03d}.npz"
        rgb = hashlib.sha256()
        hashes = []
        with ZipFile(path, "x", compression=ZIP_STORED) as z:
            with z.open("q_rad.npy", "w") as out:
                np.lib.format.write_array(out, q, allow_pickle=False)
            with z.open("rgb.npy", "w") as out:
                np.lib.format.write_array_header_1_0(
                    out, dict(descr="|u1", shape=(n, 480, 640, 3), fortran_order=False)
                )
                for i, state in enumerate(states):
                    check()
                    stage.pose(state[:6], state[6:13], requested["goal"])
                    if first:
                        mark("texture_created")
                    image, _ = stage.image(24 if first else 5)
                    if first:
                        mark("first_rgb")
                    first = False
                    stage.buffer = None
                    insist(
                        image.shape == (480, 640, 3)
                        and image.dtype == np.uint8
                        and image.flags.c_contiguous
                        and image.min() != image.max(),
                        "Пустой или неполный RGB",
                    )
                    b = memoryview(image).cast("B")
                    hashes.append(hashlib.sha256(b).hexdigest())
                    rgb.update(b)
                    insist(out.write(b) == 640 * 480 * 3, "Не записан кадр")
                    del b, image
        insist(len(set(hashes)) == n, "Повтор кадра одной станции")
        views.append(
            dict(
                slot=requested["slot"],
                path=path.name,
                sha256=file_sha(path),
                goal=requested["goal"],
                state_sha256=digest(states),
                rgb_sha256=rgb.hexdigest(),
                q_sha256=digest(q),
                images=hashes,
            )
        )
        mark("scene_" + str(requested["slot"]))
    return views


def render(d, job, mark, check, publish):
    import simv4_isaac_capped as b

    c, f = b.c, b.f
    c.STOP["commit"] = f.SOFT
    c.ensure_budget = f.ensure_budget
    app = stage = None
    try:
        insist(
            job["serial"] is True
            and job["render_profile"] == b.PROFILE
            and job["requested_settings"] == c.profile(True, d)
            and job["shader_seed"] == c.shader_seed(),
            "Профиль рендера",
        )
        app = c.boot(d, True)
        mark("boot")
        stage = f.SingleStage(app, d, mark)
        mark("usd")
        views = render_views(stage, d, job, mark, check)
        check()
        insist(not c.BANNED.intersection(sys.modules), "Тяжёлый модуль в RTX процессе")
        publish(
            dict(
                views=views,
                renderer="rtx",
                render_profile=b.PROFILE,
                product=stage.tex.get_render_product_path(),
                events=stage.count,
            )
        )
    finally:
        if stage is not None:
            stage.close()
        if app is not None:
            app.shutdown()


def cpu(d, job, mark, check, publish):
    from simv4_physx import Sim, boot
    from simv4_isaac_horizon_physics import physics

    insist(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Требуется физика CPU")
    app = boot()
    mark("boot")
    try:

        def new_scene():
            check()
            sim = Sim()
            mark("usd")
            return sim

        publish(physics(d, job, new_scene, check))
    finally:
        app.shutdown()


def visual_input(item, run, gen):
    """Во входном NPZ нет физических координат, фактической цели или идентификатора сцены."""
    import numpy as np

    keys = {"slot", "folder", "path", "sha256", "rgb_sha256", "q_sha256"}
    insist(
        set(item) == keys | ({"features"} if gen else set()), "Нарушена изоляция входов политики"
    )
    insist(item["path"] == f"in-{item['slot']:03d}.npz", "Подмена номера")
    d = folder(run, item["folder"])
    path = d / item["path"]
    insist(
        path.resolve().parent == d.resolve() and file_sha(path) == item["sha256"], "Изменился вход"
    )
    with np.load(path, allow_pickle=False) as f:
        insist(set(f.files) == {"q_rad", "rgb"}, "Лишние поля в NPZ")
        q, pixels = f["q_rad"], f["rgb"]
    n = 1 if gen else 9
    insist(
        q.shape == (n, 6)
        and q.dtype == np.float32
        and np.isfinite(q).all()
        and pixels.shape == (n, 480, 640, 3)
        and pixels.dtype == np.uint8
        and digest(q) == item["q_sha256"]
        and digest(pixels) == item["rgb_sha256"],
        "Несовместимые RGB или q",
    )
    # Штатный транспорт Client.step передаёт float64 из исходных измерений float32.
    return q.astype("<f8"), pixels


def infer(model, localize, d, job, check):
    import numpy as np
    from src.simv4_features import observed_features

    replies = {}
    gen = job["generation"]
    tick = 10 * gen
    insist(0 <= gen < 45 and model.sha == job["weights"], "Подмена модели")
    for item in job["inputs"]:
        check()
        q, pixels = visual_input(item, d.parent, gen)
        key = str(item["slot"])
        insist(key not in replies, "Повтор номера сцены")
        data = replies[key] = dict(
            tick=tick, input_rgb=item["rgb_sha256"], input_q=item["q_sha256"]
        )
        if not gen:
            try:
                loc = localize(list(zip(q, pixels, strict=True)))
                feats = observed_features(loc)
                data["scan"] = dict(
                    estimate=loc, features=feats.tolist(), rgb_sha256=digest(pixels)
                )
            except (ValueError, RuntimeError) as exc:
                # Аппаратные ошибки требуют повтора стадии и не являются промахом зрения.
                if isinstance(exc, MemoryError) or any(
                    t in str(exc).lower()
                    for t in ("cuda", "memory", "allocat", "cublas", "cudnn", "driver")
                ):
                    raise
                data["scan"] = dict(error=str(exc), rgb_sha256=digest(pixels))
                continue
        else:
            feats = np.asarray(item["features"], np.float64)
        insist(feats.shape == (2, 3) and np.isfinite(feats).all(), "Память поиска")
        check()
        # Последний кадр поиска и текущее наблюдение совпадают до первой команды.
        result = model.act(q[-1], pixels[-1].copy(), feats, tick)
        actions = np.asarray(result.pop("actions"), np.float64)
        insist(actions.shape == (50, 6) and np.isfinite(actions).all(), "Нет 50×6")
        data.update(
            block=dict(result, tick=tick, rgb_sha256=digest(pixels[-1:])),
            features=feats.tolist(),
            actions=actions.tolist(),
        )
        del q, pixels
    return dict(
        replies=replies,
        weights=model.sha,
        white="1",
        checkpoint=job["checkpoint"],
        vision=job["vision"],
    )


def predict(d, job, mark, check):
    insist(
        set(job)
        == {
            "stage",
            "generation",
            "kind",
            "stamp",
            "previous_hash",
            "checkpoint",
            "weights",
            "vision",
            "inputs",
        },
        "Лишнее поле для инференса",
    )
    insist(
        os.environ.get("SIMV4_RTX_WHITE") == "1" and os.environ.get("NVIDIA_TF32_OVERRIDE") == "0",
        "Параметры зрения RTX",
    )
    from simv4_horizon_model import Wrist
    from so101_kinematics import SO101Kinematics
    from src.simv4_cases import SETUP
    from src.simv4_intent import prepare_observation
    from src.simv4_multiface import estimate
    import cv2

    cv2.setNumThreads(1)
    mark("imports")
    check()
    model = Wrist(job["checkpoint"])
    mark("model")
    check()
    rig = SO101Kinematics()

    def localize(views):
        if job["vision"] == "six":
            from src.simv4_rgb6 import localizer

            return localizer(rig, views, SETUP["wrist"])
        return prepare_observation(estimate(rig, views, SETUP["wrist"]), True, True)

    return infer(model, localize, d, job, check)
