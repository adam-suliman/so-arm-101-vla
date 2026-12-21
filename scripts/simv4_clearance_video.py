"""Повтор завершённой серии поиска SO-101 на исходном либо сдвинутом коврике. Только CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

from simv4_budget import OUT
from simv4_clearance_wide_plan import PROFILES, route_info, fingerprint, read, digest
from simv4_clearance_physics import LAYOUTS, SETUP, renderer, mat_points, cell_for, LINKS, EPS
import numpy as np

HERE = Path(__file__).resolve()
LABELS = {"original": "Исходный коврик", "shifted": "Сдвиг коврика", "angles": "Новые ракурсы"}
TOKEN = re.compile(r"[a-zA-Z0-9_-]{1,130}")


def source(name):
    if not TOKEN.fullmatch(name) or not name.startswith("tempo-clearance-"):
        raise ValueError("Ожидается имя завершённой серии tempo-clearance-…")
    folder = OUT / name
    if folder.resolve().parent != OUT.resolve():
        raise ValueError("Ссылка выходит из каталога серий")
    spec = read(folder / "run.json")
    result = read(folder / "result.json")
    args = SimpleNamespace(**spec["args"])
    if (
        args.run != name
        or not args.checkpoint
        or args.layout not in LAYOUTS
        or spec.get("schema") not in ("paired-mat-run-1", "wide-mat-run-1")
    ):
        raise ValueError("Ожидается полный перенос с журналом политики")
    profile = getattr(args, "profile", args.layout)
    assert PROFILES[profile] == args.layout and spec["setup"] == SETUP
    assert spec["mat"] == mat_points(args.layout).tolist()
    for k in ("mat_size_xy_m", "mat_center_xy_m", "goal_size_xy_m", "table_surface_z_m"):
        assert spec["cell"][k] == cell_for(args.layout)[k]
    if spec["schema"] == "wide-mat-run-1":
        assert spec["route"] == route_info(profile)
    assert spec["hash"] == fingerprint(spec["cases"]) and result["n"] == len(spec["cases"])
    assert result["spec"] == digest(folder / "run.json") and result["rows"] == digest(
        folder / "episodes.jsonl"
    )
    proof = folder / "checked.json"
    if proof.exists():
        audit = read(proof)
        assert audit["result"] == digest(folder / "result.json")
        assert result["rows"] == audit["rows"] and result["spec"] == audit["spec"]
    return folder, spec, args, profile


def open_review(name, selector="0", *, parent=None, verify_only=False):
    """Drop-in player for the gallery, including the original sensor checksum verification."""
    if not __debug__:
        raise ValueError("Проверки обязательны")
    import simv4_review as review

    review.resources()
    _, _, args, profile = source(name)
    record = review.read_record(name, selector)

    class Cameras(review.Cameras):
        def __init__(self, r):
            self.record = r
            self.capture = {}
            self.sensor = None
            self.base = renderer(args.layout)

    cameras = Cameras(record)
    n = cameras.verify()
    print("VERIFIED", record.case["id"], record.n, "ticks", n, "RGB", profile, flush=True)
    if verify_only:
        return
    import tkinter as tk

    window = tk.Tk() if parent is None else tk.Toplevel(parent)
    obj = review.Review(window, record, cameras)
    window.title("SO-101   /   " + LABELS[profile] + "   /   " + record.case["id"])
    window.review = obj
    if parent is None:
        window.mainloop()
    return obj


def shoulder_events(folder, row):
    """Only timestamps with an active, logged impulse on the shoulder are marked."""
    path = folder / "contacts" / (row["id"] + ".npy")
    if not path.is_file():
        return None
    assert digest(path) == row["contact_sha"]
    raw = np.load(path, allow_pickle=False)
    active = raw[(raw[:, 0] >= 0) & (raw[:, 1] == LINKS.index("shoulder")) & (raw[:, 5] > EPS)]
    if not len(active):
        return dict(ticks=[], peak=None, peak_Ns=0.0)
    peak = active[np.argmax(active[:, 5])]
    return dict(
        ticks=np.unique(active[:, 0].astype(int) // 4).tolist(),
        peak=int(peak[0]) // 4,
        peak_Ns=float(peak[5]),
    )


class Selected:
    """Read each episode on demand, including when the user selects a long series."""

    def __init__(self, folder, spec, args, profile, indices):
        self.folder, self.spec, self.args = folder, spec, args
        self.profile, self.indices = profile, indices
        self.positions = {}
        chosen = set(indices)
        if (
            not chosen
            or len(chosen) != len(indices)
            or min(chosen) < 0
            or max(chosen) >= len(spec["cases"])
        ):
            raise ValueError("Нужны уникальные индексы с нуля в пределах серии")
        with (folder / "episodes.jsonl").open("rb") as stream:
            for i in range(len(spec["cases"])):
                if i in chosen:
                    self.positions[i] = stream.tell()
                if not stream.readline():
                    raise ValueError("Неполный журнал")
            if stream.read(1):
                raise ValueError("Лишние эпизоды в журнале")

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        from simv4_horizon_video import Episode, Story
        from simv4_online_video import schedule
        from simv4_clearance_wide_track import replay
        import simv4_video as video

        profile = self.profile

        class Timeline(Story):
            def label(self, stage, tick):
                attempt, phase, accent, note, color = super().label(stage, tick)
                if self.detail[stage][0] == "scan":
                    note = LABELS[profile]
                if int(tick) in self.active:
                    note, color = "Касание плечом", video.CORAL
                return attempt, phase, accent, note, color

        class Paired(Episode):
            def __init__(self, folder, cfg, case, row):
                super().__init__(folder, cfg, case, row)
                self.contact = shoulder_events(folder, row)
                self.feedback = Timeline(row)
                self.feedback.active = set(self.contact["ticks"]) if self.contact else set()
                self.detections = self.feedback.det

            def verify_observations(self, sensor):
                n = replay(self.folder, self.case, self.row, sensor, self.config)
                assert n == 9 * len(self.feedback.scans) + len(self.feedback.queries)

            def info(self):
                return dict(
                    super().info(),
                    profile=profile,
                    layout=self.config.layout,
                    shoulder=self.contact,
                )

            def sequence(self, fps, speed):
                points = {i for scans in self.feedback.scans for i in scans}
                points.update(q["input_tick"] for q in self.feedback.queries)
                points.update(end - 1 for _, end, _ in self.feedback.timeline)
                points.add(self.poster())
                if self.feedback.active:
                    points.update(
                        [min(self.feedback.active), max(self.feedback.active), self.contact["peak"]]
                    )
                return schedule(self.length, fps, speed, sorted(points))

        with (self.folder / "episodes.jsonl").open("rb") as stream:
            for i in self.indices:
                stream.seek(self.positions[i])
                row = json.loads(stream.readline())
                case = self.spec["cases"][i]
                assert row["id"] == case["id"] and TOKEN.fullmatch(row["id"])
                yield Paired(self.folder, self.args, case, row)


def record(args):
    import simv4_video as video

    video.guard(start=True)
    folder, spec, config, profile = source(args.run)
    items = Selected(folder, spec, config, profile, args.indices)
    sensor = renderer(config.layout)
    if args.check_only:
        for episode in items:
            episode.verify_observations(sensor)
            print("VERIFIED", episode.uid, profile, episode.length, "ticks", flush=True)
        return
    dest = video.VIDEOS / args.name
    if dest.resolve().parent != video.VIDEOS.resolve():
        raise ValueError("Некорректная папка видео")
    dest.mkdir(exist_ok=False, parents=True)
    result, timeline = video.record(sensor, items, dest, args)
    proof = folder / "checked.json"
    report = dict(
        schema="wide-mat-video-1",
        run=args.run,
        profile=profile,
        script=digest(HERE),
        checked=digest(proof) if proof.is_file() else None,
        source=digest(folder / "run.json"),
        route=spec.get("route", route_info(profile)),
        mat=spec["mat"],
        indices=args.indices,
        video=result,
        speed=args.speed,
        hz=spec["hz"],
        episodes=timeline,
        note="Повтор измерений PhysX. Для каждого прогноза и обзора сверены входные RGB. "
        "Вид со стороны использует ту же геометрию. Подсветка YOLO наложена при показе. "
        "Время снимков и импульсов с нуля, sample_ticks с единицы.",
    )
    with (dest / "index.json").open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print("VIDEO", dest / "replay.mp4", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--name")
    parser.add_argument("--indices", nargs="+", type=int, default=[0])
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--hold", type=float, default=1.5)
    parser.add_argument("--highlight", type=float, default=0.5)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check-only", action="store_true")
    options.add_argument("--review", action="store_true")
    args = parser.parse_args()
    args.name = args.name or args.run
    if not __debug__ or not TOKEN.fullmatch(args.name):
        parser.error("Проверьте имя папки и режим assert")
    if not (
        1 <= args.fps <= 30
        and 0.1 <= args.speed <= 12
        and 0 <= args.hold <= 10
        and 0 <= args.highlight <= 10
    ):
        parser.error("Недопустимые параметры времени видео")
    if args.review:
        if len(args.indices) != 1:
            parser.error("Для просмотра задайте один индекс")
        return open_review(args.run, str(args.indices[0]))
    record(args)


if __name__ == "__main__":
    main()
