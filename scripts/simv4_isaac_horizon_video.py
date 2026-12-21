"""Повтор первого полного замкнутого опыта slots-1. Без управления роботом и повторного инференса."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import simv4_isaac_video as clip
from simv4_isaac_compact import read, save, file_sha, insist

SELF = Path(__file__).resolve()
HOME = clip.ROOT / "outputs/rabbit-sim-v4-isaac-horizon"
SOURCE = HOME / "sx1hold"
FINAL = SOURCE / "c45_0-a00"
ID = "rtx_test-000100"
TRACK = FINAL / (ID + ".npz")
VERIFY_SHA = "45675b56241a0a1a7d02898bccbfe23ad356c3201ff72f3c745f78f6f311cac3"
MIX_SHA = "15b7b2a527a0085fffad445984023fe37bc2d2cbb751e220c0d4c69bb87883f6"
TRACK_SHA = "8307b823ab83972b72186286fdeffc2fbf46c0685fd75940c0e38c4330ff2dee"
INPUTS = (20, 41, 66, 89, 110, 132, 153, 177, 200, *range(210, 641, 10))
FRAMES = 738
HZ = 30
SCAN = 201
# Фиксируем ссылки на общие реализации. Настройки локальны для этого процесса.
_request = clip.request
_plan = clip.plan


def canonical(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def evidence():
    verified = read(SOURCE / "verify.json")
    mixed = read(SOURCE / "mixture.json")
    insist(
        file_sha(SOURCE / "verify.json") == VERIFY_SHA
        and file_sha(SOURCE / "mixture.json") == MIX_SHA
        and canonical(dict(physical=mixed["physical_chain"], mixture=MIX_SHA)) == verified["chain"],
        "Другой аудит slots-1",
    )
    insist(
        file_sha(SOURCE / "c45_0.json") == mixed["physical_chain"],
        "Итоговая стадия не соответствует журналу",
    )
    final = read(SOURCE / "c45_0.json")
    insist(
        final["folder"] == verified["final_folder"] == FINAL.name
        and final["files"][TRACK.name] == file_sha(TRACK) == TRACK_SHA
        and final["files"]["result.json"] == file_sha(FINAL / "result.json"),
        "Подмена исходного трека",
    )
    spec = read(SOURCE / "spec.json")
    insist(
        verified["stamp"] == file_sha(SOURCE / "spec.json") == final["stamp"] == mixed["stamp"]
        and spec["renderer_profile"] == clip.PROFILE
        and verified["model"] == "slots-1"
        and verified["fps"] == HZ
        and verified["attempts"] == 1
        and spec["steps"] == 450
        and spec["rounds"] == 45
        and spec["stride"] == 10
        and spec["horizon"] == 50
        and spec["cases"][0]["id"] == ID
        and spec["scan"] == [i + 1 for i in INPUTS[:9]],
        "Изменился протокол",
    )
    row = read(FINAL / "result.json")["rows"][0]
    insist(
        row["track_sha"] == TRACK_SHA
        and row["id"] == ID
        and row["n_actions"] == 45
        and row["total_steps"] == FRAMES
        and row["eval_from"] == SCAN
        and row["strict"]
        and row["events"][-1] == dict(name="home", begin=651, end=738),
        "Не совпадает первый эпизод",
    )
    return spec, row


def source():
    spec, row = evidence()
    setup = read(clip.SETUP)
    overview = dict(setup["overview"])
    overview["camera_look_at_xyz_m"] = [*overview["camera_look_at_xyz_m"][:2], clip.NEW_LOOK_Z]
    overview["camera_resolution"] = [640, 480]
    c = clip.c
    files = [
        SELF,
        Path(clip.__file__),
        Path(clip.base.__file__),
        Path(clip.f.__file__),
        Path(c.__file__),
        Path(clip.base.trim.__file__),
        c.JOINTS,
        c.PERFORMANCE,
        clip.SETUP,
        c.USD,
        clip.ROOT / "sim/workcell.usda",
        clip.ROOT / "sim/robot.usda",
        clip.ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
        clip.ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
        clip.ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
    ]
    assets = {p.absolute().relative_to(clip.ROOT).as_posix(): file_sha(p) for p in files}
    for k, v in assets.items():
        if k in spec["files"]:
            insist(v == spec["files"][k], "Другие файлы визуализации " + k)
    return dict(
        id=ID,
        verify_sha256=VERIFY_SHA,
        track_sha256=TRACK_SHA,
        render_profile=clip.PROFILE,
        files=assets,
        size_wh=[640, 480],
        fps=HZ,
        frames=FRAMES,
        scan=SCAN,
        ends=spec["ends"],
        goal=spec["cases"][0]["goal"],
        height_mm=row["height_mm"],
        margin_mm=row["margin_mm"],
        distance_mm=row["distance_mm"],
        wrist=setup["wrist"],
        overview=overview,
        light_intensity=setup["light_intensity"],
        weights=spec["weights"],
        block_starts=list(clip.STARTS),
        warmup=24,
        hold=5,
        minimum_commit=clip.MINIMUM,
        reserve_commit=clip.f.SOFT,
        input_indices=list(INPUTS),
        scan_rgb=row["calls"][0]["rgb_sha256"],
        policy_rgb=[r["rgb_sha256"] for r in row["calls"][1:]],
    )


def states(meta):
    import numpy as np

    insist(meta["track_sha256"] == file_sha(TRACK) == TRACK_SHA, "Хеш траектории")
    with np.load(TRACK, allow_pickle=False) as f:
        tr = f["track"]
        insist(
            tr.shape == (FRAMES, 21)
            and np.isfinite(tr).all()
            and f["outputs"].shape == (45, 50, 6),
            "Используйте фактически исполненный трек",
        )
    np.testing.assert_allclose(np.linalg.norm(tr[:, 9:13], axis=1), 1.0, rtol=0, atol=1e-5)
    return np.ascontiguousarray(tr[:, :13]), np.asarray(INPUTS)


def records():
    stamp = file_sha(SOURCE / "spec.json")
    chain = stamp
    out = []
    for i in range(46):
        for name in [f"c{i:02d}_0"] + (
            [f"r{i:02d}_0"] + (["r00_1"] if not i else []) + [f"p{i:02d}_0"] if i < 45 else []
        ):
            path = SOURCE / (name + ".json")
            item = read(path)
            insist(
                item["stamp"] == stamp and item["previous_hash"] == chain and item["stage"] == name,
                "Разрыв цепи " + name,
            )
            chain = file_sha(path)
            if name.startswith("r") and name.endswith("_0"):
                d = clip.c.folder(SOURCE, item["folder"])
                insist(item["files"]["result.json"] == file_sha(d / "result.json"), "Журнал кадров")
                view = read(d / "result.json")["views"][0]
                insist(
                    view["slot"] == 0
                    and view["path"] == "in-000.npz"
                    and item["files"][view["path"]] == view["sha256"],
                    "Другой слот",
                )
                out.append((d / view["path"], view))
    insist(
        len(out) == 45 and chain == read(SOURCE / "mixture.json")["physical_chain"],
        "Нет всех кадров",
    )
    return out


class Inputs:
    """Читаем не больше одного блока скана или одного кадра управления за раз."""

    def __init__(self, meta, track):
        self.sources = records()
        self.meta = meta
        self.track = track
        self.index = {tick: i for i, tick in enumerate(INPUTS)}
        self.cached = None
        self.rgb = None

    def __contains__(self, tick):
        return tick in self.index

    def __getitem__(self, tick):
        import numpy as np

        j = self.index[tick]
        group = max(0, j - 8)
        if self.cached != group:
            self.rgb = None
            self.cached = None
            path, view = self.sources[group]
            positions = list(INPUTS[:9]) if group == 0 else [tick]
            insist(
                file_sha(path) == view["sha256"] and self.meta["goal"] == view["goal"],
                "Изменились входы",
            )
            with np.load(path, allow_pickle=False) as f:
                insist(set(f.files) == {"rgb", "q_rad"}, "Поля наблюдения")
                q, rgb = f["q_rad"], f["rgb"]
            track = self.track[positions]
            np.testing.assert_array_equal(q, track[:, :6])
            insist(
                clip.c.digest(q) == view["q_sha256"]
                and clip.c.digest(track) == view["state_sha256"]
                and rgb.dtype == np.uint8
                and rgb.shape == (len(positions), 480, 640, 3)
                and clip.c.digest(rgb) == view["rgb_sha256"],
                "Камера сняла другую позу",
            )
            if group == 0:
                insist(view["rgb_sha256"] == self.meta["scan_rgb"], "Изменился поиск")
            insist(
                clip.c.digest(rgb[-1]) == self.meta["policy_rgb"][group],
                "Кадр не был входом политики",
            )
            self.rgb = rgb
            self.cached = group
        payload = self.rgb[j if not group else 0].tobytes()
        insist(
            hashlib.sha256(payload).hexdigest()
            == self.sources[group][1]["images"][j if not group else 0],
            "Кадр внутри NPZ",
        )
        return payload


def plan(meta):
    _plan(meta)
    frames = Inputs(meta, states(meta)[0])
    checks = [hashlib.sha256(frames[t]).hexdigest() for t in INPUTS]
    insist(len(checks) == 53, "Нет всех RGB")
    print("INPUTS_VERIFIED", len(checks), canonical(checks), "slot", ID, flush=True)


def request(*args):
    job = _request(*args)
    job["rendered_inputs"] = "sx1hold/c45_0-a00/rtx_test-000100.npz track[:, :13]"
    return job


def verify(meta):
    import numpy as np

    insist(read(clip.OUT / "source.json") == meta, "Изменена конфигурация")
    data, _ = states(meta)
    original = Inputs(meta, data)
    rig = clip.c.Rig()
    fixed = clip.overview_matrix(meta["overview"])
    offset = np.eye(4)
    offset[:3, 3] = meta["wrist"]["position"]
    offset[:3, :3] = clip.c.rotate_wxyz(meta["wrist"]["rotation_opengl_wxyz"])
    blocks = []
    measurements = []
    ticks = {v: [] for v in clip.CAMERAS}
    for start, camera, count in clip.chunks():
        d, summary = clip.block(meta, start, camera, count)
        blocks.append(summary)
        result = read(d / "result.json")
        fov = meta[camera][
            "horizontal_fov_deg" if camera == "wrist" else "camera_horizontal_fov_deg"
        ]
        insist(abs(result["fov"] - fov) < 0.0001, "Изменён угол обзора")
        with (d / "frames.rgb").open("rb") as stream:
            for item, image in clip.checked_frames(stream, result["views"]):
                i = item["tick"]
                state = data[i]
                insist(
                    item["state_sha256"] == clip.c.digest(state), "Неверное физическое состояние"
                )
                matrix = clip.transforms(rig, state[:6], state[6:13], camera, offset, fixed)[
                    "camera"
                ]
                np.testing.assert_allclose(matrix, item["camera_world_matrix"], rtol=0, atol=1e-10)
                ticks[camera].append(i)
                if camera == "wrist" and i in original:
                    obs = original[i]
                    delta = np.abs(
                        np.frombuffer(image, np.uint8).astype(np.int16)
                        - np.frombuffer(obs, np.uint8)
                    )
                    measurements.append(
                        dict(
                            tick=i,
                            mae=round(float(delta.mean()), 5),
                            source_sha256=hashlib.sha256(obs).hexdigest(),
                            clip_sha256=item["rgb_sha256"],
                        )
                    )
    insist(
        all(t == list(range(FRAMES)) for t in ticks.values())
        and [v["tick"] for v in measurements] == list(INPUTS),
        "Пропуск кадра",
    )
    report = dict(
        id=ID,
        source_sha256=file_sha(clip.OUT / "source.json"),
        track_sha256=TRACK_SHA,
        attempts_sha256=file_sha(clip.OUT / "attempts.jsonl"),
        views=list(clip.CAMERAS),
        hz=HZ,
        frames_each=FRAMES,
        duration_s=FRAMES / HZ,
        blocks=blocks,
        original_inputs=measurements,
    )
    path = clip.OUT / "verify.json"
    if path.exists():
        insist(read(path) == report, "Изменён результат")
    else:
        save(path, report)
    print(
        "VERIFIED_VIEWS",
        FRAMES,
        FRAMES,
        "inputs",
        len(measurements),
        "max_MAE",
        max(m["mae"] for m in measurements),
        flush=True,
    )
    return report


def configure():
    clip.SELF = SELF
    clip.c.BASE = HOME
    clip.RUN = "sx1hold-clip"
    clip.OUT = HOME / clip.RUN
    clip.FRAMES = FRAMES
    clip.STARTS = tuple(range(0, FRAMES, clip.BATCH))
    clip.source = source
    clip.request = request
    clip.states = states
    clip.plan = plan
    clip.verify = verify


if __name__ == "__main__":
    configure()
    clip.main()
