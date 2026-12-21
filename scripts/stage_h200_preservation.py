"""Select and hash the artifacts that must survive H200 project removal."""

import hashlib
import json
import os
from pathlib import Path

from h200_supervise import complete_checkpoint


PROJECT = Path(__file__).resolve().parent.parent
STAGE = PROJECT / ".preservation-stage"
ARTIFACTS = STAGE / "artifacts"
MODELS = {
    "real-baseline-step-007500": "real-baseline-v1/full/checkpoints/007500",
    "real-baseline-step-010000": "real-baseline-v1/full/checkpoints/010000",
    "short-jitter-step-001250": "real-short-jitter-v1/checkpoints/001250",
    "reviewed-data-refinement-step-000250": "real-clean-late-v1/checkpoints/000250",
}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def link(source: Path, target: Path) -> None:
    if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(PROJECT):
        raise ValueError(f"Invalid artifact: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def preserve_datasets() -> None:
    source = PROJECT / "datasets" / "flora-rabbit-real-v2-h200"
    reviewed = source.with_name(source.name + "-reviewed")
    variant_files = {"meta/stats.json", "meta/train_validation_split.json"}
    shared = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source).as_posix()
        if not path.is_file() or relative in variant_files:
            continue
        digest = sha256(path)
        if digest != sha256(reviewed / relative):
            raise ValueError(f"The reviewed copy has a different common file: {relative}")
        shared.append({"path": relative, "size": path.stat().st_size, "sha256": digest})
    if not shared:
        raise ValueError("No recorded dataset files were found")
    write_json(ARTIFACTS / "data" / "shared-dataset-manifest.json", shared)
    for label, dataset in (("baseline", source), ("reviewed", reviewed)):
        for relative in sorted(variant_files):
            link(dataset / relative, ARTIFACTS / "data" / "training-splits" / label / relative)


def preserve_evidence() -> None:
    evidence = ARTIFACTS / "evidence"
    for name in (
        "h200_bootstrap.sh",
        "h200_supervise.py",
        "h200_train_entry.py",
        "run_h200_real.py",
        "prepare_h200_dataset.py",
        "run_smolvla_refinement.py",
        "evaluate_h200_policy.py",
    ):
        link(PROJECT / "scripts" / name, evidence / "scripts" / name)
    link(PROJECT / "training-environment.txt", evidence / "training-environment.txt")
    metrics = sorted((PROJECT / "outputs" / "real-generalization-audit").glob("*.json"))
    if len(metrics) != 18:
        raise ValueError(f"Expected 18 evaluation reports, found {len(metrics)}")
    for path in metrics:
        link(path, evidence / "metrics" / path.name)
    outputs = PROJECT / "outputs"
    for label, path in (
        ("real-baseline", outputs / "real-baseline-v1" / "full.supervisor"),
        ("short-jitter", outputs / "real-short-jitter-v1.supervisor"),
        ("reviewed-data-refinement", outputs / "real-clean-late-v1.supervisor"),
    ):
        status = json.loads((path / "status.json").read_text(encoding="utf-8"))
        if status["state"] != "complete" or status["trainer_pid"] is not None:
            raise RuntimeError(f"{label} still has unfinished training")
        for name in ("status.json", "plan.json"):
            link(path / name, evidence / "runs" / label / name)
    for name in ("pilot-argv.json", "full-argv.json"):
        link(outputs / "real-baseline-v1" / name, evidence / "runs" / "real-baseline" / name)
    hub = PROJECT / ".cache" / "huggingface" / "hub"
    versions = {
        "lerobot_commit": "dc0cee9c75e3cc684e4756013e214888176f2c15",
        "repositories": {},
    }
    for repository in ("lerobot/smolvla_base", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"):
        repo = hub / f"models--{repository.replace('/', '--')}"
        versions["repositories"][repository] = {
            "snapshots": sorted(p.name for p in (repo / "snapshots").iterdir() if p.is_dir()),
            "main_revision": (repo / "refs" / "main").read_text(encoding="utf-8").strip(),
        }
    write_json(evidence / "hf-versions.json", versions)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=False)
    for label, location in MODELS.items():
        checkpoint = PROJECT / "outputs" / location
        if not complete_checkpoint(checkpoint):
            raise ValueError(f"Incomplete checkpoint: {checkpoint}")
        for path in sorted((checkpoint / "pretrained_model").iterdir()):
            link(path, ARTIFACTS / "models" / label / "pretrained_model" / path.name)
    preserve_datasets()
    preserve_evidence()
    files = [
        {
            "path": path.relative_to(ARTIFACTS).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(ARTIFACTS.rglob("*"))
        if path.is_file()
    ]
    write_json(ARTIFACTS / "evidence" / "server-artifact-manifest.json", files)
    print(
        f"Selected {len(files)} artifacts and {sum(item['size'] for item in files):,} bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
