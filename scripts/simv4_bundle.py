"""Собрать переносимый архив результатов и дополнение к локальному проекту."""

import argparse
import re
from pathlib import Path
import json
import zipfile
from simv4_budget import ROOT, OUT, check
import hashlib
import sys

sys.path.insert(0, str(ROOT))
from src.simv4_manifest import digest

EXP = ROOT / "experiments/rabbit-sim-v4"
INDEX = "SIMV4-CONTENTS.json"
DEPLOY = OUT.parent / "rabbit-sim-v4-delivery"
VIDEO = OUT.parent / "rabbit-sim-v4-video"


def read(path):
    return json.loads(path.read_bytes())


def collect(*, media=True, base=False):
    selected = read(EXP / "selection-primary.json")
    paths = set()

    def add(p):
        p = Path(p)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            raise FileNotFoundError(p)
        if not p.resolve().is_relative_to(ROOT.resolve()) and not p.relative_to(
            ROOT
        ).as_posix().startswith(".cache/backbone/"):
            raise ValueError(p)
        paths.add(p)

    for name, fingerprint in selected["files"].items():
        add(name)
        assert digest(ROOT / name) == fingerprint, name
    for name in (
        "rabbit-sim.cmd",
        "rabbit-gui.cmd",
        "scripts/simv4_bundle.py",
        "scripts/simv4_demo.py",
    ):
        add(name)
    add(OUT.parent / "rabbit-sim-v4-rgb/joints.json")
    if (OUT / "v4-final-tests.log").is_file():
        add(OUT / "v4-final-tests.log")
    # External USD references must resolve even in an otherwise empty extracted project.
    for subtree in ("sim/textures", "sim/vendor/flora_rabbit", "sim/vendor/leisaac/assets"):
        for f in (ROOT / subtree).rglob("*"):
            if f.is_file() and f.suffix.lower() in (
                ".jpg",
                ".png",
                ".json",
                ".usd",
                ".usdc",
                ".usda",
                ".gltf",
            ):
                add(f)
    for folder, pattern in [
        ("src", "simv4_*"),
        ("scripts", "simv4_*"),
        ("tests", "test_simv4*.py"),
    ]:
        for f in (ROOT / folder).glob(pattern):
            if f.name.startswith(
                ("simv4_pure_", "simv4_fused_", "test_simv4_pure_", "test_simv4_fused_")
            ):
                continue
            if f.is_file() and f.suffix in (".py", ".cpp", ".c", ".h"):
                add(f)
    for folder in EXP.parent.glob("rabbit-sim-v4*"):
        for f in folder.rglob("*"):
            if f.is_file() and f.suffix in (
                ".md",
                ".csv",
                ".py",
                ".json",
                ".npz",
                ".cpp",
                ".c",
                ".h",
                ".png",
                ".svg",
                ".onnx",
            ):
                add(f)
    for name in ("result.json", "best.safetensors", "progress.json", "ablation.json", "info.json"):
        add(OUT / "key4" / name)
    add(OUT / "graph4b" / "verification.json")
    for name in ("index.json", "train-scenes.json", "val-scenes.json"):
        add(OUT / "keyset4" / name)
    for name in ("index.json", "train-scenes.json", "val-scenes.json"):
        add(OUT / "marks1" / name)
    for folder, name in [
        ("rabbit-sim-v4-rgb6", "first/weights"),
        ("rabbit-sim-v4-selfcal", "hand"),
    ]:
        for ext in (".json", ".npz"):
            add(OUT.parent / folder / (name + ext))
    for file in (
        "info.json",
        "result.json",
        "best.safetensors",
        "progress.json",
        "diagnostics.npz",
    ):
        add(OUT / "direct-brisk" / file)
    for name, expected in read(EXP / "direct-choice.json")["runtime"].items():
        add(name)
        assert digest(ROOT / name) == expected, name
    for file in (
        "scripts/h200_train_entry.py",
        "scripts/run_leisaac_pick_place.py",
        "scripts/so101_vla_task.py",
        "scripts/so101_sim_task.py",
        "src/rabbit_search.py",
    ):
        if (ROOT / file).is_file():
            add(file)
    for group in (
        "direct-policy128",
        "direct-policy24",
        "direct-final128",
        "sector24",
        "absent-control",
        "adpilot",
        "addevclean",
        "addevedges",
        "addevshift",
        "addevloss",
        "r6devbase",
        "r6devsix",
        "r6testbase",
        "r6testsix",
        *[p.name for p in OUT.glob("ad-final-*") if p.is_dir()],
    ):
        unit = OUT / group
        for key in (
            "result.json",
            "audit.json",
            "adaptive-rgb.json",
            "transport.json",
            "policy.json",
            "audit-vision-rgb.json",
            "paired.json",
            "run.json",
            "episodes.jsonl",
            "six.json",
        ):
            if (unit / key).is_file():
                add(unit / key)
    for group in (
        "sought-yolo-pilot",
        "sought-yolo-dev24",
        "sought-yolo-final128",
        "sought-retry-pilot2",
        "sought-retry-dev24",
        "sought-retry-first128",
        "sought-retry-final128",
        "sought-paired128",
        "sought-ab-final128",
        "ablate-100",
    ):
        for p in (OUT / group).rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl"):
                add(p)
    # В архиве есть выбранные модели. Память обучения и сплошные треки массовой оценки остаются локальными.
    variants = {
        "marksnet2",
        "marksselect",
        "flow2",
        "horizon-1",
        "eye1",
        "eye2",
        "direct-boost1",
        "slots-2",
        "slots-3",
    }
    for key in ("readout.npz", "fit.json"):
        add(OUT / "latent-basis" / key)
    for family in ("horizon", "eye", "slots"):
        lock = EXP / (family + "-choice.json")
        if lock.is_file():
            variants.add(read(lock)["chosen"]["options"]["checkpoint"])
    if (EXP / "slots-extended-choice.json").is_file():
        variants.update(read(EXP / "slots-extended-choice.json")["models"])
    for key in ("index.json", "train-scenes.json", "val-scenes.json"):
        if (OUT / "eye-data" / key).is_file():
            add(OUT / "eye-data" / key)
    for best in ("direct-boost2", "direct-boost3"):
        if (OUT / best / "result.json").exists():
            variants.add(best)
    for name in sorted(variants):
        d = OUT / name
        if not d.is_dir():
            continue
        for key in (
            "best.safetensors",
            "mapping.npz",
            "choice.json",
            "result.json",
            "usage.json",
            "info.json",
            "progress.json",
            "ablation.json",
        ):
            if (d / key).is_file():
                add(d / key)
        if (OUT / (name + "-gpu.csv")).is_file():
            add(OUT / (name + "-gpu.csv"))
    for glob in (
        "horizon-dev*",
        "horizon-final-*",
        "ad-pool-*",
        "cross-*",
        "camera-*",
        "land4*",
        "eye-dev*",
        "sought-ab-*",
        "flow*dev",
        "horizon-1024",
        "horizon-pilot",
        "horizon-jitter*",
        "mat64*",
        "matdev1*",
        "matprobe1*",
        "rx100",
        "rx_dev",
        "direct-dagger1",
        "eye-final-*",
        "drive64*",
        "driveprobe1*",
        "drivedev1*",
        "tempo-dev*",
        "tempo-final-*",
        "tempo-slots-dev*",
        "tempo-slots-final-*",
        "tempo-pilot",
        "tempo-slots-pilot",
        "slots-pilot",
        "tempo-slots-points-*",
        "tempo-slots-space-*",
        "tempo-slots-slip-*",
        "slots-pool-*",
        "horizon-extreme*",
        "horizon-mixed*",
        "square-*",
        "tempo-slots-*-extended-*",
        "tempo-slots-live-*",
        "extended-pool-*",
        "tempo-clearance-*",
        "tempo-slots-dynamics-*",
        "tempo-feedback-slots-*",
        "tempo-precision-*",
        "tempo-latent-test",
        "tempo-latent-dev-*",
        "tempo-latent-probe3-*",
    ):
        for path in OUT.glob(glob):
            if not path.is_dir():
                continue
            for p in path.iterdir():
                if p.is_file() and p.suffix in (".json", ".jsonl", ".csv"):
                    add(p)
    for folder in ("horizon-tokens", "horizon-noisy-tokens", "eye-data", "direct-cache-dagger1"):
        if (OUT / folder / "index.json").is_file():
            add(OUT / folder / "index.json")
    for folder in [
        p.name
        for pattern in ("horizon-[0-9]*", "slots-[0-9]*", "eye[0-9]*")
        for p in OUT.glob(pattern)
        if p.is_dir()
    ]:
        for f in ("info.json", "result.json", "progress.json", "usage.json"):
            p = OUT / folder / f
            if p.is_file():
                add(p)
        if (OUT / (folder + "-gpu.csv")).is_file():
            add(OUT / (folder + "-gpu.csv"))
    for section in ("rabbit-sim-v4-isaac-horizon", "rabbit-sim-v4-piwide"):
        # Сводки и протоколы без многогигабайтных кэшей признаков и изображений.
        for f in (OUT.parent / section).rglob("*"):
            if not f.is_file():
                continue
            if any("synthetic-" in part for part in f.relative_to(OUT.parent / section).parts):
                continue
            if f.suffix in (".json", ".jsonl", ".csv") and f.stat().st_size < 12 * 2**20:
                add(f)
            if f.suffix == ".mp4" and media:
                add(f)
    for f in (OUT.parent / "rabbit-sim-v4-isaac").glob("*/verify.json"):
        add(f)
        for ext in ("submission.json", "render.json", "replay/result.json", "predict/result.json"):
            if (f.parent / ext).is_file():
                add(f.parent / ext)
    if media:
        for rtx_clip in (OUT.parent / "rabbit-sim-v4-isaac-horizon").glob("*-clip/export"):
            for f in rtx_clip.iterdir():
                if f.is_file() and f.suffix in (".zip", ".png"):
                    add(f)
    rtx = OUT.parent / "rabbit-sim-v4-isaac"
    for folder in ("pair100", "pair100-clip", "pair100-clip/export", "pair100-evidence"):
        for f in (rtx / folder).iterdir():
            if f.is_file() and (
                f.suffix in (".json", ".jsonl", ".png") or (media and f.suffix == ".mp4")
            ):
                add(f)
    # Первые три наблюдаемые траектории выбранных серий можно открыть без полного каталога исходов.
    add(OUT / "live-final-edge" / "test_flush-090040.npz")
    add(OUT / "final-flush" / "test_flush-000061.npz")
    natural = OUT / "tempo-slots-final-field" / "test_anywhere-535115.npz"
    if natural.is_file():
        add(natural)
    # All principal outcomes are available offline, including failed episodes.
    for group in (
        "tempo-slots-final-field",
        "tempo-slots-final-edge",
        "tempo-slots-1-extended-test",
        "tempo-slots-4-extended-test",
        "tempo-latent-probe3-eye1",
        "tempo-latent-dev-eye1",
        "tempo-latent-dev-eye2",
        "tempo-latent-test",
        "eye-dev1",
        "eye-dev2",
        "eye-final-field",
        "eye-final-edge",
        *(f"tempo-slots-{i}-extended-dev" for i in (1, 2, 3, 4)),
    ):
        unit = OUT / group
        if not (unit / "result.json").exists():
            continue
        for scene in read(unit / "run.json")["cases"]:
            add(unit / (scene["id"] + ".npz"))
    for i in (0, 1, 5, 13):
        add(OUT / "live-final-lower" / f"test_anywhere-{91000 + i:06d}.npz")
    for group in (
        "final-random",
        "final-anywhere",
        "final-loop",
        "final-slip",
        "ad-final-shifted",
        "ad-final-loss",
        "live-final-regular",
        "live-final-transfer",
        "sought-yolo-final128",
        "sought-yolo-final128/scan",
        "horizon-final-field",
        "horizon-final-edge",
        "eye-final-field",
        "tempo-final-field",
        "tempo-slots-final-field",
        "tempo-slots-final-edge",
        "tempo-slots-points-field",
        "tempo-slots-points-edge",
        "tempo-final-edge",
        "eye-final-edge",
        "square-edge",
        "square-near",
        "tempo-slots-slip-test",
        "tempo-slots-slip-test-six",
        *("tempo-slots-space-" + s for s in ("field", "flush", "sides", "edge", "near", "drop")),
        *(p.name for p in OUT.glob("tempo-slots-*-extended-*") if p.is_dir()),
        *(
            p.name
            for pat in (
                "tempo-slots-live-*",
                "tempo-clearance-*",
                "tempo-slots-dynamics-*",
                "tempo-feedback-slots-*",
                "tempo-precision-*",
            )
            for p in OUT.glob(pat)
            if p.is_dir()
        ),
    ):
        for p in sorted((OUT / group).glob("*.npz"))[:3]:
            add(p)
        for p in sorted((OUT / group / "drops").glob("*.npz"))[:3]:
            add(p)
        spec = OUT / group / "run.json"
        if spec.is_file():
            for c in read(spec).get("cases", [])[:3]:
                track = OUT / group / (c["id"] + ".npz")
                if track.is_file():
                    add(track)
    for path in (
        ROOT / "experiments/rabbit-real-v3/selection.json",
        ROOT / "src/__init__.py",
        ROOT / "docs/resource-pilot.md",
    ):
        if path.is_file():
            add(path)
    for group in ("chunk-real", "chunk-mixed", "flow1", "flow2", "marksnet1", "marksnet2"):
        for name in ("info.json", "result.json"):
            path = OUT / group / name
            if path.is_file():
                add(path)
    assert digest(OUT / "key4" / "best.safetensors") == selected["policy_sha256"]
    for name in (
        "final-random",
        "final-anywhere",
        "final-fixed",
        "final-edge",
        "final-flush",
        "final-near",
        "final-loop",
        "final-slip",
        "final-sides",
        "tumble4control",
        "tumble4pilot",
        "tumble4rest",
        "supp-flush-loop",
        "native24",
        "chunkreal24",
        "chunkmixed24",
        "live4pilot",
        "live4bpilot",
        "live4bwide",
        "live4bquick",
        "live4bfull",
        *[p.name for p in OUT.glob("live-final-*") if p.is_dir()],
    ):
        unit = OUT / name
        if not (unit / "result.json").is_file():
            continue
        for filename in (
            "episodes.jsonl",
            "run.json",
            "result.json",
            "audit.json",
            "online-rgb.json",
            "policy.json",
            "tracks.json",
        ):
            path = unit / filename
            if path.is_file():
                add(path)
    config = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    for entry in config["files"]:
        filename = entry["path"]
        f = ROOT / config["checkpoint"] / filename
        if filename == "model.safetensors":
            if not base:
                continue
            assert digest(f) == config["sha256"]
        assert digest(f) == entry["sha256"], filename
        add(f)
    if base:
        backbone = ROOT / ".cache/backbone/4cde9d208e19519c36917aa170fffc7e381aa0ad"
        for f in backbone.iterdir():
            if f.suffix in (".json", ".txt") and f.is_file():
                add(f)
    if media:
        for name in (
            "full-loop-first-three",
            "heldout-first-three",
            "natural-drop-61",
            "edge-retry",
            "regrasp-first",
            "tumble4-dev",
        ):
            add(VIDEO / name / "replay.mp4")
        for name in (
            "live4b-video",
            "live4b-late",
            "tumble4-control",
            "live4-3-6-9",
            "adpilot",
            "ad-final",
            "ad-fall",
            "lost-transfer",
            "sought-yolo-final128",
            "live-final-hits",
            "live-final-miss",
            "ad-edge",
            "horizon-initial",
            "horizon-first",
            "horizon-edge",
            "horizon-retry",
            "eye-first",
            "ad-review",
            "sought-retry-final128",
            "sought-ab-final128",
            "tempo-first",
            "slots-first",
            "slots-edge",
            "slots-dev-first",
            "slots-points-first",
            "slots-retry",
            "slots-slip",
            "slots-space-edge",
            "slots-space-drop",
            "slots-space-near",
            "slots-space-flush",
            "slots-space-sides",
            "slots-miss",
            "square-first",
            "slots-tuned-first",
            "slots-tuned-known",
            "slots-live-first",
            "slots-live-shifted",
            "clearance-first",
            "clearance-far",
            "clearance-edge",
            "latent-first",
            "latent-miss",
            "slots-tuned-miss",
            "slots-tuned-retry",
        ):
            f = VIDEO / name / "replay.mp4"
            if f.is_file():
                add(f)
            if (f.parent / "manifest.json").is_file():
                add(f.parent / "manifest.json")
            if (f.parent / "index.json").is_file():
                add(f.parent / "index.json")
            if name in (
                "slots-tuned-first",
                "slots-tuned-retry",
                "slots-tuned-miss",
                "latent-first",
                "latent-miss",
            ):
                for cover in f.parent.glob("*-poster.png"):
                    add(cover)
        add(VIDEO / "direct-brisk" / "direct-brisk.mp4")
        add(VIDEO / "direct-brisk" / "index.json")
        for f in (VIDEO / "sought-yolo-final128").glob("*.mp4"):
            add(f)
    # Include the local evidence cited directly by the v4 reports. Do not traverse the
    # documentation of earlier projects or general user directories recursively.
    past = {
        "configs/real_mat.json",
        "experiments/rabbit-motion-v1/README.md",
        "experiments/rabbit-motion-v1/fit.json",
        "experiments/rabbit-motion-v1/metrics.json",
        "experiments/rabbit-placement-v1/README.md",
        "experiments/rabbit-real-v3/split.json",
        "experiments/rabbit-wrist-fit-v1/README.md",
        "outputs/sim/vla-ir9vav0j/run.json",
    }
    allowed = {".json", ".jsonl", ".csv", ".log", ".npz", ".png", ".safetensors"}
    if media:
        allowed.add(".mp4")
    for doc in tuple(paths):
        if doc.suffix != ".md" or not doc.relative_to(ROOT).as_posix().startswith(
            "experiments/rabbit-sim-v4"
        ):
            continue
        for raw in re.findall(r"\]\(([^)\n]+)\)", doc.read_text("utf-8-sig")):
            local = raw.split("#")[0].strip()
            if not local or ":" in local or Path(local).is_absolute():
                continue
            f = (doc.parent / local).resolve()
            if not f.is_relative_to(ROOT) or not f.is_file():
                continue
            rel = f.relative_to(ROOT).as_posix()
            if rel in past or (
                rel.startswith("outputs/rabbit-sim-v4")
                and f.suffix in allowed
                and f.stat().st_size < 250 * 2**20
            ):
                add(f)
    return sorted(paths)


def compute(p):
    return dict(path=p.relative_to(ROOT).as_posix(), size=p.stat().st_size, sha256=digest(p))


def verify(path):
    with zipfile.ZipFile(path) as archive:
        index = json.loads(archive.read(INDEX))
        names = [x["path"] for x in index["files"]]
        assert archive.namelist() == [INDEX, *names] and len(names) == len(set(names))
        for item in index["files"]:
            n = item["path"]
            assert ".." not in Path(n).parts and not Path(n).is_absolute()
            assert archive.getinfo(n).file_size == item["size"]
            with archive.open(n) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]
    return dict(name=path.name, files=len(names), size=path.stat().st_size, sha256=digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--with-base", action="store_true")
    p.add_argument("--without-video", action="store_true")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if not args.name.replace("-", "").isalnum() or not __debug__:
        p.error("Некорректное имя или python -O")
    files = collect(media=not args.without_video, base=args.with_base)
    size = sum(x.stat().st_size for x in files)
    print("SELECTED", len(files), round(size / 2**20, 2), "MiB", flush=True)
    if args.plan:
        return
    check(2100, 0, 512 + size // 2**20, commit=1520)
    DEPLOY.mkdir(exist_ok=True)
    dest = DEPLOY / (args.name + ".zip")
    if dest.exists():
        raise FileExistsError(dest)
    index = dict(
        read_first="experiments/rabbit-sim-v4/RESULTS.md",
        install="experiments/rabbit-sim-v4/DELIVERY.md",
        guide="experiments/rabbit-sim-v4/README.md",
        mode="project-overlay",
        base_included=args.with_base,
        simulation_only=True,
        dependencies="Локальное окружение LeRobot, scipy и USD из simv4-extra, Isaac Sim 5.1. Для сверки потери захвата нужна отдельная копия NumPy 1.26.0. Сцена и текстуры внутри. Команды в experiments/rabbit-sim-v4/reproduction.md.",
        files=[compute(x) for x in files],
    )
    temporary = dest.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "x", allowZip64=True) as archive:
        archive.writestr(
            INDEX,
            json.dumps(index, indent=2, ensure_ascii=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        for f in files:
            compressed = f.suffix in (
                ".mp4",
                ".safetensors",
                ".torchscript",
                ".onnx",
                ".png",
                ".zip",
            )
            archive.write(
                f,
                f.relative_to(ROOT).as_posix(),
                compress_type=zipfile.ZIP_STORED if compressed else zipfile.ZIP_DEFLATED,
            )
    receipt = verify(temporary)
    temporary.rename(dest)
    receipt["name"] = dest.name
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("VERIFIED", receipt, flush=True)


if __name__ == "__main__":
    main()
