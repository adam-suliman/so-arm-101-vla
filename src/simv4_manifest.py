"""Снимок зависимостей физического эксперимента. Веса политики хешируются в policy.json."""

import hashlib
import json

from src.simv4_cases import ROOT, EXP, OUT


def digest(path):
    """SHA-256 фактических байтов. В новые протоколы всегда записывается этот хеш."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(a):
    paths = [
        ROOT / "src" / f"simv4_{s}.py"
        for s in ("action", "cases", "features", "manifest", "render", "rgb", "score", "wrist")
    ]
    paths.extend(
        [
            *(
                ROOT / "scripts" / f"simv4_{s}.py"
                for s in ("run", "physx", "predict", "client", "smol", "budget")
            ),
            ROOT / "scripts/so101_kinematics.py",
            ROOT / "src/rabbit_placement.py",
            ROOT / "configs/sim_workcell.json",
            ROOT / "configs/sim_rabbit_vla_smooth.json",
            ROOT / "src/rabbit_sim.py",
            ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json",
            ROOT / "sim/so101_pick_place.usda",
            ROOT / "sim/workcell.usda",
            ROOT / "sim/robot.usda",
            ROOT / ".cache/simv4-render/raster_fast.dll",
            ROOT / ".cache/simv4-render/scene.npz",
            EXP / "hull.json",
            EXP / "benchmark.json",
            EXP / "wide.json",
            EXP.parent / "rabbit-sim-v4-wrist/shape.json",
        ]
    )
    if getattr(a, "split", "").startswith("sides_"):
        paths.extend([ROOT / "src/simv4_support.py", EXP / "supports.json"])
    if a.mode == "feedback":
        paths.extend([ROOT / "src/simv4_feedback.py", ROOT / "scripts/simv4_feedback_run.py"])
    vision = getattr(a, "vision", "wrist")
    branch = vision.removesuffix("-aim")
    if branch == "yolo-gpu-retry":
        paths.append(ROOT / "src/simv4_yolo_retry.py")
        branch = "yolo-gpu"
    if branch in ("rgb", "multi", "yolo", "yolo25", "yolo-gpu"):
        paths.append(EXP.parent / "rabbit-sim-v4-rgb/weights.npz")
    if branch in ("multi", "yolo", "yolo25", "yolo-gpu"):
        paths.extend(
            [ROOT / "src/simv4_multiface.py", EXP.parent / "rabbit-sim-v4-multiface/weights.npz"]
        )
    if branch in ("yolo", "yolo25", "yolo-gpu"):
        folder = EXP.parent / "rabbit-sim-v4-yolo"
        index = folder / ("torchscript.json" if branch == "yolo-gpu" else "export.json")
        if branch == "yolo-gpu":
            paths.append(ROOT / "src/simv4_yolo_torch.py")
        paths.extend(
            [
                ROOT / "src/simv4_yolo.py",
                ROOT / "models/rabbit-yolo26s-nms-v1/inference.json",
                index,
                folder / json.loads(index.read_bytes())["file"],
            ]
        )
    if branch in ("marks", "landmarks"):
        folder = OUT / "marksnet1"
        if branch == "landmarks":
            spec = OUT / "marksselect/choice.json"
            paths.append(spec)
            folder = OUT / json.loads(spec.read_bytes())["selected"]["network"]
        paths.extend(
            [
                ROOT / "src/simv4_marks.py",
                ROOT / "scripts/simv4_marks_net.py",
                folder / "mapping.npz",
                folder / "best.safetensors",
            ]
        )
    if vision.endswith("-aim"):
        paths.extend([ROOT / "src/simv4_aim.py", EXP / "aim.npz"])
    if a.mode == "smooth":
        paths.extend([ROOT / "scripts/simv4_teacher.py", EXP / "teacher_reference.py"])
        if a.params.endswith(".json"):
            paths.append(EXP / a.params)
    if a.mode in ("learned", "feedback"):
        info = OUT / a.checkpoint / "info.json"
        paths.extend([info, ROOT / "src/simv4_intent.py", ROOT / "scripts/simv4_pool.py"])
        conf = json.loads(info.read_bytes())
        if conf["config"].get("inner"):
            paths.extend([ROOT / "src/simv4_inner.py", EXP / "inner_train.json"])
            if vision.endswith("-aim"):
                paths.append(EXP / "inner_aim.json")
        if conf.get("schema") == "simv4-flow-1":
            paths.append(ROOT / "scripts/simv4_flow.py")
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
