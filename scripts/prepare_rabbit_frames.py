"""Отбор оригинальных wrist-кадров для CVAT. Аннотации не создаются."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
import pyarrow.parquet as pq

from fetch_rabbit_sources import ARCHIVE, DATA, verify


EXP = Path("experiments/rabbit-search-v1")
DEC = Path("datasets/recordings-20261210")
CACHE = Path(".cache/rabbit-review")
WRIST = "observation.images.wrist"
AXES = [
    s + ".pos"
    for s in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def sources():
    for row in read_json(ARCHIVE / "data/shared-dataset-manifest.json"):
        verify(DATA / row["path"], row)
    yield DATA, "", {}
    for row in read_json(EXP / "archives.json"):
        path = DEC / row["path"]
        verify(path, row)
        with ZipFile(path) as z:
            quality = {}
            if "QUALITY/episode-quality.csv" in z.namelist():
                lines = z.read("QUALITY/episode-quality.csv").decode("utf-8-sig").splitlines()
                quality = {
                    (q["dataset"], int(q["episode_index"])): q for q in csv.DictReader(lines)
                }
            for session in row["sessions"]:
                root = CACHE / "raw" / session
                for name in z.namelist():
                    if not name.startswith(session + "/") or name.endswith("/"):
                        continue
                    file = root.parent / name
                    if not file.resolve().is_relative_to(root.resolve()):
                        raise ValueError(name)
                    file.parent.mkdir(parents=True, exist_ok=True)
                    original = z.read(name)
                    if not file.exists():
                        file.write_bytes(original)
                    elif file.read_bytes() != original:
                        raise ValueError(f"Кэш отличается от архива {file}")
                yield root, path.name, quality


def episodes():
    task = read_json(Path("configs/sim_workcell.json"))["task_instruction"]
    split = read_json(ARCHIVE / "data/training-splits/reviewed/meta/train_validation_split.json")
    provenance = read_json(DATA / "meta/real_provenance.json")["episodes"]
    seen = set()
    for root, archive, quality in sources():
        info = read_json(root / "meta/info.json")
        features = info["features"]
        if (
            info["fps"] != 30
            or features[WRIST]["shape"] != [480, 640, 3]
            or any(features[key]["names"] != AXES for key in ["observation.state", "action"])
        ):
            raise ValueError(f"Несовместимая запись {root}")
        # В этих восьми наборах по одному parquet с данными и по одному с эпизодами.
        (table_file,) = (root / "data").rglob("*.parquet")
        (meta_file,) = (root / "meta/episodes").rglob("*.parquet")
        data = pq.read_table(table_file)
        meta = pq.read_table(meta_file)
        if (len(data), len(meta)) != (info["total_frames"], info["total_episodes"]):
            raise ValueError(root)
        if not np.array_equal(data["index"].to_numpy(), np.arange(len(data))):
            raise ValueError(f"Пропуск в индексах {root}")
        for column in ("observation.state", "action"):
            values = np.asarray(data[column].to_pylist())
            if values.shape != (len(data), 6) or not np.isfinite(values).all():
                raise ValueError((root, column))
        frames = data["frame_index"].to_numpy()
        times = data["timestamp"].to_numpy()
        indices = data["episode_index"].to_numpy()
        cursor = 0
        for raw in meta.to_pylist():
            i, count = raw["episode_index"], raw["length"]
            sl = slice(cursor, cursor + count)
            if (
                count <= 0
                or raw["tasks"] != [task]
                or raw["dataset_from_index"] != cursor
                or raw["dataset_to_index"] != sl.stop
                or not (indices[sl] == i).all()
                or not np.array_equal(frames[sl], np.arange(count))
                or not np.allclose(times[sl], np.arange(count) / 30, atol=1e-4, rtol=0)
            ):
                raise ValueError(f"Нарушены границы эпизода {root} {i}")
            cursor = sl.stop
            prefix = f"videos/{WRIST}/"
            video = info["video_path"].format(
                video_key=WRIST,
                chunk_index=raw[prefix + "chunk_index"],
                file_index=raw[prefix + "file_index"],
            )
            start, end = [30 * raw[prefix + k + "_timestamp"] for k in ("from", "to")]
            if abs(start - round(start)) > 0.01 or abs(end - start - count) > 0.01:
                raise ValueError((root, video, i, start, end))
            excluded = ""
            if root == DATA:
                rec = provenance[i]
                if rec["episode_index"] != i or rec["frames"] != count:
                    raise ValueError(i)
                session, orig, outcome = (
                    rec["recording"],
                    rec["source_episode_index"],
                    rec["outcome"],
                )
                if i in split["excluded_episode_indices"]:
                    excluded = "reviewed_split"
                part = "val" if session in split["validation_sessions"] else "train"
            else:
                session, orig, outcome = root.name, i, "unknown"
                if quality:
                    note = quality[session, i]
                    if int(note["frames"]) != count:
                        raise ValueError(note)
                    if note["status"] != "good":
                        excluded = note["reason"]
                if session.endswith("-172646") and i >= 10:
                    excluded = "10-of-12, 13 entries in metadata, keep first ten"
                part = {"172646": "val", "181038": "test", "161842": "test", "163202": "test"}.get(
                    session[-6:], "train"
                )
            uid = f"{session}:{orig}"
            if uid in seen:
                raise ValueError(f"Повтор эпизода {uid}")
            seen.add(uid)
            yield dict(
                dataset=root.name,
                archive=archive,
                episode=i,
                uid=uid,
                source="real",
                task=task,
                outcome=outcome,
                video=video,
                video_start=round(start),
                count=count,
                split=part,
                excluded=excluded,
                file=root / video,
            )
        if cursor != len(data):
            raise ValueError(root)


def decode(rows, process):
    by_video = defaultdict(list)
    for ep in rows:
        by_video[ep["file"]].append(ep)
    for path, group in by_video.items():
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.001:
                raise ValueError(path)
            cursor = 0
            for ep in sorted(group, key=lambda q: q["video_start"]):
                if cursor != ep["video_start"]:
                    raise ValueError((path, cursor, ep["video_start"]))
                for t in range(ep["count"]):
                    ok, frame = cap.read()
                    if not ok or frame.shape != (480, 640, 3):
                        raise ValueError((path, cursor))
                    if not ep["excluded"]:
                        process(ep, t, frame)
                    cursor += 1
            if cap.read()[0] or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != cursor:
                raise ValueError((path, cursor))
        finally:
            cap.release()


def review(rows):
    # Десять интервалов с упором на поиск и подход. Выбираем резкий кадр из каждого.
    cuts = [0, 0.07, 0.14, 0.21, 0.28, 0.35, 0.43, 0.52, 0.63, 0.78, 1]
    best = {}

    def consider(ep, t, frame):
        if t % 3:
            return
        slot = next(k for k, upper in enumerate(cuts[1:]) if t < ep["count"] * upper)
        small = cv2.resize(frame, (144, 108), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small[:, :108], cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_32F).var()
        key = (ep["uid"], slot)
        if key not in best or best[key][0] < sharp:
            best[key] = (sharp, t, small)

    decode(rows, consider)
    good = [ep for ep in rows if not ep["excluded"]]
    for base in range(0, len(good), 10):
        gallery = []
        for i, ep in enumerate(good[base : base + 10], base):
            cells, ep["candidates"] = [], []
            for k in range(10):
                _, t, thumb = best[ep["uid"], k]
                ep["candidates"].append(t)
                cell = cv2.copyMakeBorder(thumb, 17, 0, 0, 2, cv2.BORDER_CONSTANT)
                cv2.putText(
                    cell,
                    f"{i:03}.{k}  {t}",
                    (4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (200, 230, 255),
                )
                cells.append(cell)
            gallery.append(np.hstack(cells))
        cv2.imwrite(str(CACHE / f"sheet-{base:03}.jpg"), np.vstack(gallery))
    write_json(
        CACHE / "episodes.json", [{k: v for k, v in ep.items() if k != "file"} for ep in rows]
    )


def export(rows, output):
    selected = {}
    with (EXP / "selection.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["uid"], int(row["frame_index"])
            if key in selected:
                raise ValueError(f"Повтор кадра {key}")
            selected[key] = row["pool"]
    if Counter(selected.values()) != {"rabbit": 300, "background": 50}:
        raise ValueError("Ожидаются 300 + 50 кадров")
    if output.exists():
        raise FileExistsError(f"Выберите новый каталог вместо {output}")
    images = output / "images"
    images.mkdir(parents=True)
    manifest, hashes, previous, sessions = [], set(), {}, {}

    def save(ep, t, frame):
        uid = ep["uid"]
        pool = selected.pop((uid, t), None)
        if pool is None:
            return
        if t - previous.get(uid, -12) < 12:
            raise ValueError(f"Слишком близкие кадры в {uid}")
        previous[uid] = t
        session, local = uid.split(":")
        if sessions.setdefault(session, ep["split"]) != ep["split"]:
            raise ValueError(session)
        name = f"wrist_{session[-15:]}_e{int(local):03}_f{t:04}.png"
        ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok or not np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_COLOR), frame):
            raise ValueError(name)
        digest = sha256(encoded).hexdigest()
        if digest in hashes:
            raise ValueError(f"Идентичное изображение {name}")
        hashes.add(digest)
        (images / name).write_bytes(encoded)
        manifest.append(
            dict(
                file=name,
                pool=pool,
                split=ep["split"],
                uid=uid,
                frame_index=t,
                timestamp_s=f"{t / 30:.6f}",
                dataset=ep["dataset"],
                episode_index=ep["episode"],
                video=ep["video"],
                video_frame=ep["video_start"] + t,
                archive=ep["archive"],
                source="real",
                outcome=ep["outcome"],
                task=ep["task"],
                sha256=digest,
            )
        )

    decode(rows, save)
    if selected:
        raise ValueError(f"Не найдены разрешённые кадры {selected}")
    manifest.sort(key=lambda r: r["file"])
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    package = output / "cvat-images.zip"
    with ZipFile(package, "x") as z:
        for item in manifest:
            z.writestr(ZipInfo(item["file"]), (images / item["file"]).read_bytes())
    with ZipFile(package) as z:
        if len(z.namelist()) != len(manifest) or any(
            sha256(z.read(r["file"])).hexdigest() != r["sha256"] for r in manifest
        ):
            raise ValueError("Повреждён архив")
    counts = {}
    for split in ("train", "val", "test"):
        group = [r for r in manifest if r["split"] == split]
        counts[split] = dict(
            Counter(r["pool"] for r in group), episodes=len({r["uid"] for r in group})
        )
    summary = {
        "schema_version": 1,
        "camera": WRIST,
        "format": "RGB PNG 640x480",
        "fps": 30,
        "opencv": cv2.__version__,
        "source_episodes": len(rows),
        "source_frames": sum(r["count"] for r in rows),
        "selected": len(manifest),
        "episodes": len(previous),
        "sessions": sessions,
        "split": counts,
        "split_method": "fixed sessions, no random sampling",
        "seed": None,
        "excluded": {r["uid"]: r["excluded"] for r in rows if r["excluded"]},
        "archive_sha256": sha256(package.read_bytes()).hexdigest(),
        "manifest_sha256": sha256((output / "manifest.csv").read_bytes()).hexdigest(),
    }
    write_json(output / "summary.json", summary)
    print(counts, summary["archive_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("datasets/rabbit-search-v1"))
    args = parser.parse_args()
    rows = list(episodes())
    print(
        len(rows),
        sum(r["count"] for r in rows),
        Counter(r["split"] for r in rows if not r["excluded"]),
        flush=True,
    )
    if args.review:
        review(rows)
    else:
        export(rows, args.output)


if __name__ == "__main__":
    main()
