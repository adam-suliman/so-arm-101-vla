"""Свежая RTX-съёмка по фактическим траекториям CPU PhysX. Только симуляция."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from simv4_budget import ROOT, SIM, OUT, check, free
from simv4_isaac_contract import file_sha, read

sys.path.insert(0, str(ROOT))
from src.benchmark_sources import matches_kinematics

SELF = Path(__file__).resolve()
BASE = ROOT / "outputs/rabbit-sim-v4-isaac"
USD = ROOT / "sim/so101_pick_place.usda"
SETTING = ROOT / "configs/sim_rabbit_vla_smooth.json"
PERFORMANCE = SIM / "kit/python/Lib/site-packages/isaaclab/apps/rendering_modes/performance.kit"
WORKER = "SIMV4_COMPACT_WORKER"
CAM = "/World/CompactWrist"
SHADER_SEED = BASE / "compact-shaders-69cbf6ad"
SHADER_HASH = "ad98447cecf984adc439af5c4deaa871dcef27c87a4dde2e9d064ae9a5e5ec27"
MODES = (
    "omni.kit.renderer.core",
    "omni.hydra.rtx",
    "omni.kit.hydra_texture",
    "omni.kit.renderer.capture",
)
# Стартовые запасы для измерения. Не являются заявкой на жёсткий лимит CUDA.
NEED = dict(ram=7900, commit=6450, vram=5950, disk=960)
STOP = dict(ram=3100, commit=2450, vram=1000, disk=480)
KILL_COMMIT = 1900
PROFILE = "hydra-rtx-d3d12-native640-sync-v2"
JOINTS = OUT.parent / "rabbit-sim-v4-rgb/joints.json"
SERIAL = {
    "/rtx/materialDb/syncLoads": True,
    "/rtx/hydra/materialSyncLoads": True,
    "/omni.kit.plugin/syncUsdLoads": True,
    "/rtx/post/aa/op": 0,
    "/rtx-defaults/post/aa/op": 0,
    "/rtx-transient/resourcemanager/textureLoaderThreadCount": 1,
    "/gpu/shadercompiler/warmcount": 1,
    "/gpu/shadercompiler/warmcountMax": 1,
    "/rtx-transient/psoDb/serializeAllCompiles": True,
    "/rtx-transient/psoDb/rtPsoAsyncInit": False,
    "/rtx-transient/psoDb/verboseShaderGroupCompilationStats": True,
    "/rtx/multiThreading/enabled": False,
}


def profile(serial, d):
    return {
        "/rtx-transient/resourcemanager/texturestreaming/memoryBudget": 0.06 if serial else 0.12,
        "/plugins/carb.tasking.plugin/threadCount": 2 if serial else 4,
        **(
            {
                **SERIAL,
                "/rtx/shaderDb/shaderCachePath": (d / "shadercache").as_posix(),
                "/rtx/shaderDb/driverShaderCachePath": (d / "nv_shadercache").as_posix(),
            }
            if serial
            else {}
        ),
    }


BANNED = {"torch", "isaaclab", "isaacsim", "omni.replicator.core"}
SUPPORTED_SPLITS = {
    "dev",
    "rtx_dev",
    "sides_dev",
    "dev_flush",
    "dev_anywhere",
    "vision",
    "demo",
    "demo_anywhere",
}


def insist(value, message):
    if not value:
        raise ValueError(message)


def folder(base, name):
    dest = base / name
    insist(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,66}", name)
        and "test" not in name.lower()
        and dest.resolve().parent == base.resolve(),
        "Некорректное имя dev-каталога",
    )
    return dest


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    temp.replace(path)


def digest(x):
    import numpy as np

    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def shader_seed(path=SHADER_SEED):
    """Проверяем копию ShaderDb этого проекта по имени и содержимому каждого файла."""
    files = {
        p.name: file_sha(p)
        for p in path.iterdir()
        if p.is_file()
        and re.fullmatch(r"[a-f0-9]{32}\.d(?:\.l)?(?:\.desc)?", p.name)
        and p.resolve().parent == path.resolve()
    }
    checksum = hashlib.sha256(
        "\n".join(sorted(f"{k} {v}" for k, v in files.items())).encode("ascii")
    ).hexdigest()
    insist(len(files) == 60 and checksum == SHADER_HASH, "Другая версия ShaderDb")
    return files


def prepare_shader_cache(d, job):
    if not job["serial"]:
        return
    cache = d / "shadercache"
    cache.mkdir()
    (d / "nv_shadercache").mkdir()
    for name in shader_seed():
        shutil.copyfile(SHADER_SEED / name, cache / name)
    insist(shader_seed(cache) == job["shader_seed"], "Ошибка копирования ShaderDb")


def source_record(a):
    """Отбор до начала рендера, по порядку скана, независимо от успеха контроллера."""
    src = folder(OUT, a.source)
    m = read(src / "run.json")
    settings = read(SETTING)
    insist(
        m["args"]["split"] in SUPPORTED_SPLITS and m["args"]["mode"] in ("scan", "learned"),
        "Требуется dev-трек поиска",
    )
    insist(
        m["hz"] == 30
        and all(m["setup"][k] == settings[k] for k in ["wrist", "drives", "light_intensity"]),
        "Изменена камера или физика",
    )
    selected = m["cases"][a.begin : a.begin + a.count]
    insist(a.begin >= 0 and a.count >= 1 and len(selected) == a.count, "Диапазон выходит за серию")
    samples = []
    for c in selected:
        uid = c["id"]
        insist(re.fullmatch(r"[A-Za-z0-9_-]+", uid) and "test" not in uid.lower(), "Идентификатор")
        path = src / (uid + ".npz")
        insist(path.resolve().parent == src.resolve(), "Нет локального трека")
        samples.append(dict(id=uid, goal=c["goal"], file_sha256=file_sha(path)))
    sources = (
        SELF,
        USD,
        SETTING,
        PERFORMANCE,
        JOINTS,
        src / "run.json",
        ROOT / "sim/workcell.usda",
        ROOT / "sim/robot.usda",
        ROOT / "scripts/so101_kinematics.py",
        ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
        ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
        ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
    )
    return dict(
        source=a.source,
        split=m["args"]["split"],
        begin=a.begin,
        count=a.count,
        run=a.run,
        cases=samples,
        hold=a.hold,
        warmup=a.warmup,
        rtx="rtx",
        fps=30,
        image_shape=[480, 640, 3],
        serial=a.serial,
        requested_settings=profile(a.serial, folder(BASE, a.run)),
        render_profile=PROFILE if a.serial else "hydra-rtx-d3d12-default",
        shader_seed=shader_seed() if a.serial else {},
        mode="USD pose replay only",
        extensions=list(MODES),
        files={p.relative_to(ROOT).as_posix(): file_sha(p) for p in sources},
    )


def load_views(job, item):
    import numpy as np

    path = folder(OUT, job["source"]) / (item["id"] + ".npz")
    insist(file_sha(path) == item["file_sha256"], "Изменён трек")
    with np.load(path, allow_pickle=False) as d:
        if "scan_track" in d:
            states, stops = d["scan_track"], d["observations"]
        elif "track" in d and "q" in d and "pose" in d:
            states, stops = d["track"], d["ends"]
            np.testing.assert_array_equal(d["goal"], item["goal"])
            np.testing.assert_array_equal(states[stops - 1, :6], d["q"])
            np.testing.assert_array_equal(states[stops - 1, 6:13], d["pose"])
        else:
            raise ValueError("Отсутствует скан. Не исключаем случай из серии " + item["id"])
        np.testing.assert_array_equal(stops, [21, 42, 67, 90, 111, 133, 154, 178, 201])
        insist(states.shape == (201, 21) and np.isfinite(states).all(), "Недопустимый трек")
        subset = states[stops - 1]
        q = subset[:, :6].astype(np.float32)
        pose = subset[:, 6:13].astype(np.float64)
        np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1.0, atol=1e-5, rtol=0)
        return q, pose


def ensure_budget(d):
    if (d / "STOP").exists():
        raise InterruptedError("Запрос STOP")
    if sys.platform == "win32":
        mem = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            raise OSError("GlobalMemoryStatusEx")
        if mem[4] < STOP["commit"] * 2**20 or mem[2] < STOP["ram"] * 2**20:
            save(d / "budget.json", dict(commit=mem[4] // 2**20, ram=mem[2] // 2**20))
            raise MemoryError(
                f"Запас памяти исчерпан. Commit {mem[4] // 2**20} RAM {mem[2] // 2**20} МиБ"
            )


def renderer_options(d, serial=False):
    opts = [
        str(SELF),
        str(SIM / "kit/apps/omni.app.empty.kit"),
        "--no-window",
        "--/app/window/enabled=false",
        "--/app/vulkan=false",
        "--/app/audio/enabled=false",
        "--/app/fastShutdown=true",
        "--/app/file/ignoreUnsavedOnExit=true",
        "--/app/settings/persistent=false",
        "--/app/extensions/registryEnabled=false",
        "--/app/renderer/skipWhileMinimized=false",
        "--/renderer/active=rtx",
        "--/renderer/enabled=rtx",
        "--/renderer/multiGpu/maxGpuCount=1",
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        "--/app/asyncRendering=false",
        "--/app/asyncRenderingLowLatency=false",
        "--/app/useFabricSceneDelegate=false",
        "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
        "--/app/renderer/waitIdle=true",
        "--/app/hydraEngine/waitIdle=true",
        "--/app/updateOrder/checkForHydraRenderComplete=1000",
        "--/exts/omni.renderer.core/present/enabled=false",
        "--/exts/omni.kit.renderer.core/present/enabled=false",
        "--/app/runLoops/main/rateLimitEnabled=false",
        "--/rtx/rendermode=RaytracedLighting",
        "--/rtx-transient/resourcemanager/enableTextureStreaming=true",
        "--/rtx-transient/resourcemanager/texturestreaming/enabled=true",
        "--/log/file=" + (d / "engine.log").as_posix(),
        "--ext-folder",
        str(SIM / "extscache"),
        "--ext-folder",
        str(SIM / "exts"),
    ]
    # Установленный профиль IsaacLab 2.3. Не требуется импорт пакета и torch.
    import tomllib

    def options(node, parent=""):
        for name, value in node.items():
            key = parent + "/" + name
            if isinstance(value, dict):
                yield from options(value, key)
            else:
                yield "--" + key + "=" + str(value).lower()

    opts.extend(options(tomllib.loads(PERFORMANCE.read_text("utf8"))))
    for path, value in profile(serial, d).items():
        opts.append(f"--{path}={value if isinstance(value, str) else str(value).lower()}")
    for ext in MODES:
        opts.extend(("--enable", ext))
    return opts


def boot(d, serial):
    import carb
    import omni.kit.app

    k = SIM / "kit"
    ensure_budget(d)
    carb.get_framework().load_plugins(
        loaded_file_wildcards=["omni.kit.app.plugin"], search_paths=[str(k / "kernel/plugins")]
    )
    app = omni.kit.app.get_app()
    opts = renderer_options(d, serial)
    save(d / "kit_options.json", opts)
    app.startup("simv4_rtx", str(k), opts)
    import carb.settings

    settings = carb.settings.get_settings()
    requested = profile(serial, d)
    observed = {
        key: settings.get(key)
        for key in (
            *requested,
            "/renderer/active",
            "/app/vulkan",
            "/app/hydraEngine/waitIdle",
            "/rtx/rendermode",
            "/rtx/raytracing/cached/enabled",
        )
    }
    save(
        d / "settings.json",
        dict(
            requested=requested,
            observed=observed,
            render_profile=PROFILE if serial else "hydra-rtx-d3d12-default",
            env={
                k: os.getenv(k)
                for k in ("PXR_WORK_THREAD_LIMIT", "TBB_NUM_THREADS", "OMP_NUM_THREADS")
            },
        ),
    )
    print("RTX_APPLIED", json.dumps(observed), flush=True)
    for key, value in requested.items():
        if key in (
            "/rtx/post/aa/op",
            "/rtx/materialDb/syncLoads",
            "/rtx/hydra/materialSyncLoads",
            "/omni.kit.plugin/syncUsdLoads",
        ):
            insist(observed.get(key) == value, "Не подтверждена настройка " + key)
        if key.startswith("/rtx/shaderDb/"):
            insist(
                observed[key] and Path(observed[key]).resolve() == Path(value).resolve(),
                "Kit не подтвердил отдельный кеш " + key,
            )
    ensure_budget(d)
    app.update()
    print("RTX_STARTED", flush=True)
    return app


def rotate_wxyz(q):
    import numpy as np

    q = np.asarray(q, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Rig:
    """Извлечённые из этого USD преобразования SO101Kinematics без scipy в Kit."""

    def __init__(self):
        import numpy as np

        cal = read(JOINTS)
        insist(
            matches_kinematics(
                [file_sha(ROOT / "scripts/so101_kinematics.py"), file_sha(USD)], cal["sha256"]
            )
            and len(cal["links"]) == 6,
            "Несовместимая кинематика",
        )
        self.base = np.asarray(cal["base"], dtype=float)
        self.links = [
            (a, b, np.array(before), np.array(after), np.array(axis, dtype=float))
            for a, b, before, after, axis in cal["links"]
        ]

    def forward(self, q):
        import numpy as np

        matrices = {"base": self.base}
        for value, (parent, name, before, after, axis) in zip(q, self.links, strict=True):
            half = float(value) * 0.5
            rotation = np.eye(4)
            rotation[:3, :3] = rotate_wxyz((np.cos(half), *list(axis * np.sin(half))))
            matrices[name] = matrices[parent] @ before @ rotation @ after
        return matrices


class Stage:
    def __init__(self, app, directory):
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux
        import numpy as np

        self.d = directory
        self.settings = read(SETTING)
        self.app = app
        self.model = Rig()
        self.ctx = omni.usd.get_context()
        # На быстром старте GPU Foundation ещё создаётся после первого app.update.
        for i in range(250):
            self.tick()
            if "rtx" in self.ctx.get_attached_hydra_engine_names():
                break
            if i >= 10 and i % 5 == 0:
                omni.usd.create_hydra_engine("rtx", self.ctx)
            time.sleep(0.02)
        else:
            raise RuntimeError("Не удалось присоединить движок RTX к USD")
        print("RTX_READY", i, self.ctx.get_attached_hydra_engine_names(), flush=True)
        opened = self.ctx.open_stage(str(USD))
        insist(opened is not False, "Не открылся USD")
        for _ in range(120):
            self.tick()
            if self.ctx.get_stage() and self.ctx.get_stage().GetPrimAtPath("/World/Robot/base"):
                break
        stage = self.stage = self.ctx.get_stage()
        insist(stage and stage.GetPrimAtPath("/World/Workcell/cube/cube"), "Другая сцена")
        self.session = stage.GetSessionLayer()
        stage.SetEditTarget(self.session)
        wrist = self.settings["wrist"]
        self.relative = np.eye(4)
        self.relative[:3, 3] = wrist["position"]
        self.relative[:3, :3] = rotate_wxyz(wrist["rotation_opengl_wxyz"])
        aperture = 38.11
        camera = UsdGeom.Camera.Define(stage, CAM)
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(aperture * 0.75)
        camera.CreateFocalLengthAttr(
            float(aperture / (2 * np.tan(np.deg2rad(wrist["horizontal_fov_deg"]) / 2)))
        )
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        camera.CreateFocusDistanceAttr(400.0)
        light = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Light"))
        insist(light, "Нет DomeLight")
        light.CreateIntensityAttr(float(self.settings["light_intensity"]))
        light.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
        self.zone = stage.GetPrimAtPath("/World/Workcell/TargetZone").GetAttribute(
            "xformOp:translate"
        )
        self.paths = {k: "/World/Robot/" + k for k in self.model.forward(np.zeros(6))}
        self.paths.update(rabbit="/World/Workcell/cube/cube", camera=CAM)
        self.ops = {}
        for key, path in self.paths.items():
            obj = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            insist(obj, "Нет примитива " + path)
            self.ops[key] = obj.MakeMatrixXform()
            obj.SetResetXformStack(True)
        self.tex = None
        self.sub = None
        self.pending = False
        self.error = None
        self.buffer = None
        self.count = 0
        print("RTX_STAGE", self.paths, flush=True)

    def tick(self):
        ensure_budget(self.d)
        self.app.update()
        if getattr(self, "error", None):
            raise self.error

    def pose(self, q, p, goal):
        import numpy as np
        from pxr import UsdGeom, Gf, Usd

        matrices = self.model.forward(q)
        rabbit = np.eye(4)
        rabbit[:3, 3] = p[:3]
        rabbit[:3, :3] = rotate_wxyz(p[3:])
        matrices.update(camera=matrices["gripper"] @ self.relative, rabbit=rabbit)
        self.stage.SetEditTarget(self.session)
        for k, m in matrices.items():
            insist(self.ops[k].Set(Gf.Matrix4d(*m.T.ravel().tolist())), "Ошибка трансформации " + k)
        insist(
            self.zone.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), self.zone.Get()[2])),
            "Ошибка цели",
        )
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for k, m in matrices.items():
            actual = np.asarray(
                cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.paths[k]))
            ).T
            np.testing.assert_allclose(m, actual, rtol=0, atol=1e-7)
        if self.tex is None:
            self.create_texture()

    def create_texture(self):
        import omni.kit.hydra_texture as ht
        import omni.renderer_capture

        self.capture = omni.renderer_capture.acquire_renderer_capture_interface()
        self.tex = ht.create_hydra_texture("simv4_wrist", 640, 480, "", CAM, "rtx", is_async=False)
        insist(self.tex and self.tex.get_camera_path() == CAM, "Камера Hydra не подключена")
        self.tex.updates_enabled = True
        self.sub = self.tex.get_event_stream().create_subscription_to_push_by_type(
            ht.EVENT_TYPE_DRAWABLE_CHANGED, self.draw, name="simv4_wrist_capture"
        )
        print("RTX_PRODUCT", self.tex.get_render_product_path(), flush=True)

    def draw(self, event):
        # RpResource действителен только внутри синхронного обработчика события.
        try:
            self.count += 1
            if self.pending:
                info = self.tex.get_aov_info(
                    event.payload["result_handle"], "LdrColor", include_texture=True
                )
                if not info or not info[0].get("texture"):
                    return
                self.pending = False
                if not hasattr(self, "first_read"):
                    self.first_read = self.count
                    print(
                        "RTX_READ",
                        self.first_read,
                        self.tex.get_frame_info(event.payload["result_handle"]).get("resolution"),
                        flush=True,
                    )
                self.capture.capture_next_frame_rp_resource_callback(
                    self.receive, info[0]["texture"]["rp_resource"]
                )
        except Exception as exc:
            self.error = exc

    def receive(self, buffer, size, width, height, fmt):
        try:
            name = getattr(fmt, "name", str(fmt)).split(".")[-1]
            insist(
                (width, height, size) == (640, 480, 640 * 480 * 4)
                and name in ("RGBA8_UNORM", "RGBA8_SRGB", "BGRA8_UNORM", "BGRA8_SRGB"),
                "Неизвестный формат " + str((width, height, size, name)),
            )
            get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
            get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            get_pointer.restype = ctypes.c_void_p
            capsule_name = ctypes.pythonapi.PyCapsule_GetName
            capsule_name.argtypes = [ctypes.py_object]
            capsule_name.restype = ctypes.c_char_p
            pointer = get_pointer(buffer, capsule_name(buffer))
            insist(pointer, "Пустой буфер LdrColor")
            self.buffer = (name, ctypes.string_at(pointer, size))
        except Exception as exc:
            self.error = exc

    def image(self, hold):
        import numpy as np

        start = self.count
        goal = start + hold
        # UsdContext возвращает (сообщение, загружено, всего), включая завершённые файлы.
        # Первая синхронная компиляция шейдеров может занять дольше тайм-аута чтения.
        self.tick()
        limit = time.monotonic() + 100
        for i in range(5000):
            status = self.ctx.get_stage_loading_status()
            if (not start and i in (0, 23, 119, 499, 1499)) or i == 1000:
                print("RTX_WAIT", self.count, goal, status, self.tex.updates_enabled, flush=True)
            if self.count >= goal and status[1] >= status[2]:
                break
            if time.monotonic() >= limit:
                raise RuntimeError(f"Тайм-аут Hydra {self.count}/{goal} {status}")
            if status[1] < status[2]:
                time.sleep(0.025)
            elif i >= 120:
                time.sleep(0.005)
            self.tick()
        else:
            raise RuntimeError(f"Нет готового кадра Hydra {self.count}/{goal} {status}")
        self.buffer = None
        self.pending = True
        for i in range(360):
            self.tick()
            if self.buffer is not None:
                break
            if i in (10, 60) and not self.pending:
                self.capture.wait_async_capture()
            if i >= 5:
                time.sleep(0.001)
        else:
            raise RuntimeError(f"Нет обратного вызова LdrColor {self.count} pending={self.pending}")
        fmt, data = self.buffer
        rgba = np.frombuffer(data, dtype=np.uint8).reshape(480, 640, 4)
        rgb = rgba[:, :, :3]
        if fmt.startswith("BGRA"):
            rgb = rgb[:, :, ::-1]
        insist(rgb.max() != rgb.min(), "Пустой RTX")
        return rgb.copy(), fmt

    def close(self):
        self.sub = None
        self.tex = None
        self.ctx.close_stage()


def render(d):
    job = read(d / "job.json")
    if job.get("reserve_commit", 2450) == 2250:
        reserve = read(d / "reserve.json")
        insist(stable_budget(reserve["samples"]), "Не подтверждён резерв запуска")
        STOP["commit"] = 2250  # Изменение только в дочернем процессе Kit этой серии.
    ensure_budget(d)
    app = boot(d, job["serial"])
    stage = None
    try:
        import numpy as np

        stage = Stage(app, d)
        results = []
        for item in job["cases"]:
            ensure_budget(d)
            uid = item["id"]
            q, poses = load_views(job, item)
            frames = np.empty((9, 480, 640, 3), np.uint8)
            formats = []
            for i, (angle, pose) in enumerate(zip(q, poses, strict=True)):
                stage.pose(angle, pose, item["goal"])
                hold = job["warmup"] if not results and i == 0 else job["hold"]
                frames[i], fmt = stage.image(hold)
                formats.append(fmt)
                print("RTX_FRAME", uid, i, fmt, stage.count, digest(frames[i])[:16], flush=True)
            insist(len(set(map(digest, frames))) == 9, "Получены повторные кадры RTX")
            path = d / (uid + "-frames.npz")
            np.savez(path, q_rad=q, rgb=frames)
            results.append(
                dict(
                    id=uid,
                    file_sha256=file_sha(path),
                    rgb_sha256=digest(frames),
                    q_sha256=digest(q),
                    poses_sha256=digest(poses),
                    formats=formats,
                )
            )
            save(d / "progress.json", dict(n=len(results), episodes=results))
        heavy = sorted(BANNED & sys.modules.keys())
        insist(not heavy, "Лишние модули " + str(heavy))
        save(
            d / "result.json",
            dict(
                job_sha256=file_sha(d / "job.json"),
                hardware_renderer="rtx",
                render_profile=job["render_profile"],
                render_product=stage.tex.get_render_product_path(),
                n=len(results),
                episodes=results,
                rendered=stage.count,
                loaded_heavy=heavy,
            ),
        )
    except BaseException:
        import traceback

        (d / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        traceback.print_exc()
        raise
    finally:
        if stage is not None:
            stage.close()
        app.shutdown()


def engine_stats(d):
    log = d / "engine.log"
    if not log.exists():
        return {}
    text = log.read_text("utf8", errors="replace")
    groups = re.findall(r"Max allowing (\d+) shader compiler sessions", text)
    wait = re.findall(r"Waiting for RtPso.*?([0-9]+) seconds so far", text)
    sessions = [int(n) for n in groups]
    result = dict(shader_sessions=sessions, rtpso_logged_wait_s=max(map(int, wait), default=0))
    if (d / "settings.json").is_file():
        settings = read(d / "settings.json")

        def matches(key, wanted):
            actual = settings["observed"].get(key)
            if key.startswith("/rtx/shaderDb/"):
                return bool(actual) and Path(actual).resolve() == Path(wanted).resolve()
            if isinstance(wanted, float):
                return isinstance(actual, (int, float)) and abs(actual - wanted) < 1e-6
            return actual == wanted

        result["registry_mismatch"] = [
            k for k, v in settings["requested"].items() if not matches(k, v)
        ]
        limit = settings["requested"].get("/gpu/shadercompiler/warmcountMax")
        if limit is not None:
            result["compiler_limit_confirmed"] = max(sessions) <= limit if sessions else None
    return result


def emergency_stop(proc, d):
    """Закрывать только собственный Kit и только после STOP при исходном дереве процессов."""
    import psutil

    if proc.poll() is not None or not (d / "STOP").is_file():
        return None
    root = psutil.Process(proc.pid)
    if root.name().lower() != "cmd.exe" or not " ".join(root.cmdline()).rstrip(
        '"'
    ).lower().endswith(str(SELF).lower()):
        return None
    candidates = []
    for p in root.children(recursive=False):
        try:
            if (
                p.name().lower() == "kit.exe"
                and p.ppid() == proc.pid
                and Path(p.exe()).resolve() == (SIM / "kit/python/kit.exe").resolve()
                and Path(p.cmdline()[-1]).resolve() == SELF
                and p.create_time() >= root.create_time()
            ):
                candidates.append(p)
        except psutil.NoSuchProcess:
            continue
    if len(candidates) != 1:
        return None
    p = candidates[0]
    if p.is_running() and p.ppid() == root.pid and proc.poll() is None:
        p.terminate()
        return p.pid
    return None


def stable_budget(samples):
    values = [s["commit"] for s in samples]
    return (
        len(values) == 4
        and min(values) >= 7600
        and max(values) - min(values) <= 150
        and all(all(s[k] >= v for k, v in NEED.items()) for s in samples)
    )


def monitor(proc, d, before, serial, reserve=2450):
    import psutil

    start = time.monotonic()
    limits = dict(STOP, commit=reserve)
    mins = {k: before[k] for k in limits}
    peaks = dict(tree_rss=0, tree_private=0)
    stop_cause = None
    stopped_pid = None
    timeout = 420 if serial else 180
    try:
        with (d / "resources.jsonl").open("x", encoding="utf8", buffering=1) as log:
            while proc.poll() is None:
                try:
                    root = psutil.Process(proc.pid)
                    rss, private = 0, 0
                    for child in [root, *root.children(recursive=True)]:
                        try:
                            m = child.memory_info()
                        except psutil.NoSuchProcess:
                            continue
                        rss += m.rss
                        private += getattr(m, "private", getattr(m, "pagefile", 0))
                    sample = free()
                    t = round(time.monotonic() - start, 3)
                    values = dict(tree_rss=rss // 2**20, tree_private=private // 2**20)
                    log.write(json.dumps(dict(t=t, **values, **sample)) + "\n")
                    for k, v in values.items():
                        peaks[k] = max(peaks[k], v)
                    for k, bound in limits.items():
                        mins[k] = min(mins[k], sample[k])
                        if sample[k] < bound:
                            stop_cause = stop_cause or k
                    if t > timeout and not (d / "progress.json").is_file():
                        stop_cause = stop_cause or "first_scene_timeout"
                    if stop_cause:
                        (d / "STOP").touch()
                        if sample["commit"] < KILL_COMMIT and stopped_pid is None:
                            stopped_pid = emergency_stop(proc, d)
                            if stopped_pid is not None:
                                print("COMPACT_STOP", stopped_pid, sample["commit"], flush=True)
                except psutil.NoSuchProcess:
                    pass
                except Exception as exc:
                    stop_cause = repr(exc)
                    (d / "STOP").touch()
                try:
                    proc.wait(0.7)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        (d / "STOP").touch()
        proc.wait()
        raise
    finally:
        if (d / "budget.json").is_file():
            for k, v in read(d / "budget.json").items():
                mins[k] = min(mins[k], v)
                if v < limits[k]:
                    stop_cause = stop_cause or k
        result = dict(
            before=before,
            minimum_free=mins,
            peak=peaks,
            wall=round(time.monotonic() - start, 2),
            reserve=limits,
            kill_commit=KILL_COMMIT,
            stop=stop_cause,
            exit_code=proc.poll(),
            system_delta={k: before[k] - v for k, v in mins.items()},
            terminated_worker=stopped_pid,
            engine=engine_stats(d),
        )
        save(d / "resources.json", result)
        print("RTX_MEMORY", json.dumps(result), flush=True)
    return result


def launch(a, job, d, before):
    from simv4_isaac import environment, WORKER as ISAAC_WORKER
    from types import SimpleNamespace

    reserve = job.get("reserve_commit", 2450)
    insist(reserve in (2250, 2450), "Недопустимый резерв")
    if reserve == 2250:
        samples = []
        for _ in range(32):
            insist(not d.exists(), "Резервирование отменено или занята папка запуска")
            sample = free()
            samples.append(sample)
            print("RTX_RESERVE", sample["commit"], flush=True)
            if stable_budget(samples[-4:]):
                break
            time.sleep(0.8)
        else:
            raise RuntimeError("Не подтверждены стабильные 7600 МиБ commit")
        before = samples[-1]
    d.mkdir(exist_ok=False, parents=True)
    if reserve == 2250:
        save(d / "reserve.json", dict(samples=samples[-4:], minimum=7600, spread=150))
    save(d / "job.json", job)
    prepare_shader_cache(d, job)
    cmd, env = environment(SimpleNamespace(mode="scan", run=a.run, vision="multi-aim"), d)
    cmd[-1] = str(SELF)
    env.pop(ISAAC_WORKER, None)
    env[WORKER] = a.run
    env.update(
        OPENCV_OPENCL_RUNTIME="disabled",
        OMP_NUM_THREADS="1",
        PXR_WORK_THREAD_LIMIT="1" if a.serial else "2",
        TBB_NUM_THREADS="1" if a.serial else "3",
    )
    with (d / "kit.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stats = monitor(proc, d, before, a.serial, reserve)
    if proc.returncode or stats["stop"] is not None or not (d / "result.json").is_file():
        raise RuntimeError(f"Не завершён RTX, см. {d / 'kit.log'} и {d / 'engine.log'}")


def audit(d):
    """На CPU и только после выхода Kit. Координаты и номера сцен видит оценщик."""
    os.environ.update(
        SIMV4_RTX_WHITE="1", CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled"
    )
    import numpy as np
    import cv2
    from simv4_rgb_data import Calibration
    from src.simv4_multiface import estimate
    from src.simv4_cases import vertices
    from types import SimpleNamespace

    cv2.setNumThreads(1)
    job = read(d / "job.json")
    result = read(d / "result.json")
    insist(job == source_record(SimpleNamespace(**job)), "Изменены исходные файлы")
    insist(
        result["job_sha256"] == file_sha(d / "job.json")
        and result["n"] == job["count"]
        and not result["loaded_heavy"]
        and result["hardware_renderer"] == "rtx",
        "Нет подтверждения RTX",
    )
    model = Calibration(OUT.parent / "rabbit-sim-v4-rgb/joints.json")
    wrist = read(SETTING)["wrist"]
    reports = []
    for m, row in zip(job["cases"], result["episodes"], strict=True):
        uid = m["id"]
        q, p = load_views(job, m)
        path = d / (uid + "-frames.npz")
        insist(uid == row["id"] and row["file_sha256"] == file_sha(path), "Неверный источник")
        with np.load(path, allow_pickle=False) as arrays:
            insist(set(arrays.files) == {"rgb", "q_rad"}, "Посторонние поля")
            np.testing.assert_array_equal(arrays["q_rad"], q)
            rgb = arrays["rgb"]
        insist(
            rgb.shape == (9, 480, 640, 3)
            and rgb.dtype == np.uint8
            and digest(rgb) == row["rgb_sha256"]
            and digest(q) == row["q_sha256"]
            and digest(p) == row["poses_sha256"],
            "Изменено наблюдение",
        )
        r = dict(id=uid)
        try:
            decision = estimate(model, list(zip(q, rgb, strict=True)), wrist)
            hull = vertices(p)
            center = 0.5 * (hull.min(1) + hull.max(1))
            errors = np.linalg.norm(center[:, :2] - decision["xy"], axis=1) * 1000
            r.update(
                estimate=decision,
                object_mm=float(errors[decision["frame"]]),
                goal_mm=float(np.linalg.norm(np.subtract(m["goal"], decision["goal"])) * 1000),
            )
        except ValueError as exc:
            r.update(error=str(exc))
        reports.append(r)
        print("RTX_AUDIT", uid, r.get("object_mm"), r.get("goal_mm"), r.get("error"), flush=True)
        if len(reports) <= 3:
            thumb = np.vstack([np.hstack(line) for line in rgb.reshape(3, 3, 480, 640, 3)])
            insist(
                cv2.imwrite(
                    str(d / (uid + "-preview.png")),
                    cv2.resize(thumb[:, :, ::-1], (960, 720), interpolation=cv2.INTER_AREA),
                ),
                "Не записано превью",
            )
    stats = dict(
        n=len(reports),
        detected=sum("estimate" in r for r in reports),
        episodes=reports,
        result_sha256=file_sha(d / "result.json"),
        vision="multiface",
        SIMV4_RTX_WHITE="1",
    )
    save(d / "audit.json", stats)
    print("RTX_VERIFIED", d, "detected", stats["detected"], "/", stats["n"], flush=True)


def main():
    worker = os.environ.pop(WORKER, "")
    if worker:
        render(folder(BASE, worker))
        return
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", default="compact-ry4dev-pilot")
    a.add_argument("--source", default="ry4dev")
    a.add_argument("--count", type=int, default=1)
    a.add_argument("--begin", type=int, default=0)
    a.add_argument("--warmup", type=int, default=24)
    a.add_argument(
        "--serial", action="store_true", help="Последовательная компиляция шейдеров и PSO"
    )
    a.add_argument("--hold", type=int, default=5)
    g = a.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = a.parse_args()
    directory = folder(BASE, args.run)
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    if args.verify:
        audit(directory)
        return
    insist(3 <= args.hold <= 30 and args.hold <= args.warmup <= 90, "Параметры прогрева")
    job = source_record(args)
    print(
        "RTX_PLAN",
        args.run,
        args.source,
        job["count"],
        "scenes",
        job["count"] * 9,
        "views",
        NEED,
        job["requested_settings"],
        flush=True,
    )
    if args.plan:
        for c in job["cases"]:
            q, pose = load_views(job, c)
            print("SOURCE", c["id"], digest(q)[:12], digest(pose)[:12], flush=True)
        return
    insist(not directory.exists(), "Папка занята, укажите новый --run")
    before = check(**dict(NEED, disk=NEED["disk"] + 10 * args.count))
    if args.check:
        return
    launch(args, job, directory, before)
    audit(directory)


if __name__ == "__main__":
    main()
