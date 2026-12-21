"""Подбор варианта π0.5 / π0 по пяти полным траекториям без чтения тестовых результатов."""

import argparse
from collections import Counter
import hashlib
import os
import json
import math

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from simv4_pi_audit import DESC, OUT, MODELS, ROOT, digest, read, write

REPLAY = ROOT / "outputs/rabbit-sim-v4"
POLICIES = ("base", "adapted", "readout")
PRIMARY = ("pi05", "pi0")


def seal(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Ранее утверждён другой вариант {path}")
    else:
        write(path, data)


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [max(0.0, (a - b) / (1 + z * z / n)), min(1.0, (a + b) / (1 + z * z / n))]


def replay(pred, split="pi_val"):
    src = OUT / "fixed-val-input.npz" if split == "pi_val" else REPLAY / "sector24/input.npz"
    with np.load(src, allow_pickle=False) as f:
        uid, q = f["uid"], f["q_rad"]
    with np.load(pred, allow_pickle=False) as f:
        assert np.array_equal(uid, f["uid"])
        keys = f["key_rad"]
    n = 5 if split == "pi_val" else 24
    assert len(uid) == n and keys.shape == (n, 8, 6) and np.isfinite(keys).all()
    sha = digest(pred)
    found = []
    for p in sorted(REPLAY.glob("*/external.json")):
        if (p.parent / "result.json").is_file() and read(p)["sha256"] == sha:
            rows = [
                json.loads(row) for row in (p.parent / "episodes.jsonl").read_bytes().splitlines()
            ]
            if len(rows) == n and all(r["id"].startswith(split + "-") for r in rows):
                found.append((p.parent, rows))
    if not found:
        raise ValueError("Нет готового физического прогона " + str(pred))
    folder, rows = found[0]
    # Повторы одной и той же предикции не увеличивают количество эпизодов и не выбираются по качеству.
    if len(found) > 1:
        for _, other in found[1:]:
            if [r["outcome"] for r in other] != [r["outcome"] for r in rows]:
                raise ValueError("Повторные прогоны имеют разные исходы, нужен разбор " + str(pred))
    for i, r in enumerate(rows):
        if "keys" in r:
            np.testing.assert_allclose(r["keys"], keys[i], atol=1e-7, rtol=1e-6)
        assert r["id"] == f"{split}-{i:06d}"
    fields = ("success", "full", "contact", "lift", "release", "settled")
    scores = {k: sum(bool(r.get(k, False)) for r in rows) for k in fields}
    totals = read(folder / "result.json")
    assert all(totals.get(k, 0) == value for k, value in scores.items())
    delta = np.rad2deg(abs(np.array([r["initial"][:6] for r in rows]) - q))
    info = dict(
        n=n,
        **scores,
        success_rate=scores["success"] / n,
        wilson_95=wilson(scores["success"], n),
        counts=dict(Counter(r["outcome"] for r in rows)),
        initial_max_diff_deg=delta.max(axis=0).tolist(),
        outcomes=[r["outcome"] for r in rows],
        source=str(pred.relative_to(ROOT).as_posix()),
        source_sha256=sha,
        engine=str(folder.relative_to(ROOT).as_posix()),
        rows_sha256=digest(folder / "episodes.jsonl"),
    )
    if split == "sector":
        initial = np.array([r["initial"] for r in rows], dtype="<f8")
        info.update(
            initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
            run_sha256=digest(folder / "run.json"),
        )
    return info


def select(tag):
    run = OUT / tag / "sim-key-t3"
    fk = read(run / "predictions.fk.json")["metrics"]
    scores = {}
    for name in POLICIES:
        data = replay(run / f"fixed-val-{name}.npz")
        data.update(descend_median_mm=fk[name]["descend_median_mm"])
        scores[name] = data
    selected = min(
        POLICIES,
        key=lambda name: (
            -scores[name]["success"],
            -scores[name]["lift"],
            scores[name]["descend_median_mm"],
        ),
    )
    scores["hybrid"] = replay(run / "spatial/fixed-val-hybrid.npz")
    scores["geometry"] = replay(OUT / "spatial/fixed-val-geometry.npz")
    pan = OUT / "controls/fixed-val-pan_mean.npz"
    scores["pan_mean"] = replay(pan)
    assert digest(run / "fixed-val-pan_mean.npz") == digest(pan)
    frozen = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            run / "deploy.json",
            run / "keys.npz",
            run / "flow-delta.npz",
            run / "spatial/weights.npz",
            run / "spatial/weights.json",
            OUT / "spatial/weights.npz",
            OUT / "spatial/weights.json",
            ROOT / "scripts/simv4_pi_predict.py",
            ROOT / "scripts/simv4_pi_flow.py",
            ROOT / "scripts/simv4_pi_spatial.py",
            ROOT / "scripts/simv4_pi_geometry.py",
            ROOT / "scripts/simv4_pi_stream.py",
            ROOT / "scripts/simv4_pi_so101.py",
            ROOT / "scripts/simv4_pi_controls.py",
            OUT / "controls/pan-mean.npz",
        ]
    }
    report = dict(
        selected=selected,
        scores=scores,
        frozen_sha256=frozen,
        model=tag,
        validation_condition="five_historical_wrist_views_reconstructed_object_and_home",
        rank=["max_success", "max_lift", "min_descend_fk_median_mm"],
        model_sha256=MODELS[tag][3],
        seed=1219047,
        eval_batch=2,
    )
    seal(DESC / f"selection-{tag}.json", report)
    print(tag, selected, {name: scores[name]["success"] for name in scores})


def locked(tags):
    profiles = {}
    for tag in tags:
        choice = read(DESC / f"selection-{tag}.json")
        for path, sha in choice["frozen_sha256"].items():
            if digest(ROOT / path) != sha:
                raise ValueError("Изменился зафиксированный артефакт " + path)
        profiles[tag] = choice
    test_source = digest(REPLAY / "sector24/input.npz")
    summary = dict(
        choices={name: r["selected"] for name, r in profiles.items()},
        compared=[*POLICIES, "hybrid"],
        controls=["geometry", "pan_mean"],
        selection_sha256={name: digest(DESC / f"selection-{name}.json") for name in profiles},
        test_n=24,
        test_sha256=test_source,
    )
    supplementary = tuple(tags) == ("so101",)
    if supplementary:
        primary = read(DESC / "sector24-protocol.json")
        assert primary["test_sha256"] == test_source
        summary["primary_protocol_sha256"] = digest(DESC / "sector24-protocol.json")
    name = "sector24-so101-protocol.json" if supplementary else "sector24-protocol.json"
    seal(DESC / name, summary)
    return profiles


def parity(tag):
    choice = read(DESC / f"selection-{tag}.json")
    run = OUT / tag / "sim-key-t3"
    report = {}
    for path, policy in ((run, choice["selected"]), (run / "spatial", "hybrid")):
        archived = path / f"fixed-val-{policy}.npz"
        deployed = path / "parity.npz"
        with np.load(archived, allow_pickle=False) as a, np.load(deployed, allow_pickle=False) as b:
            assert np.array_equal(a["uid"], b["uid"])
            diff = np.abs(a["key_rad"] - b["key_rad"])
            assert diff.shape == (5, 8, 6) and np.isfinite(diff).all()
        report[policy] = dict(
            max_abs_rad=float(diff.max()),
            max_abs_deg=float(np.rad2deg(diff.max())),
            archive_sha256=digest(archived),
            deployed_sha256=digest(deployed),
        )
        if diff.max() > 1e-4:
            raise ValueError(f"Проверить экспорт {tag} {policy} {diff.max()}")
    write(run / "parity-check.json", report)
    print(tag, {k: x["max_abs_rad"] for k, x in report.items()})


def complete(tags, single=None):
    choices = locked(tags)
    if single:
        if single not in choices:
            raise ValueError("Модель вне выбранного протокола")
        choices = {single: choices[single]}
    summary = {
        "geometry": replay(OUT / "spatial/sector24.npz", "sector"),
        "pan_mean": replay(OUT / "controls/sector24.npz", "sector"),
    }
    for tag, report in choices.items():
        folder = OUT / tag / "sim-key-t3"
        conf = read(folder / "sector24.json")
        assert conf["policy"] == report["selected"] and conf["model"] == tag
        assert conf["input_sha256"] == digest(REPLAY / "sector24/input.npz")
        assert conf["output_sha256"] == digest(folder / "sector24.npz")
        for head in POLICIES:
            file = folder / f"sector24-{head}.npz"
            assert conf["candidates"][head] == digest(file)
            plain = replay(file, "sector")
            plain["selected_on_validation"] = head == report["selected"]
            summary[tag + "/" + head] = plain
        mixed = replay(folder / "spatial/sector24.npz", "sector")
        paired = list(zip(summary["geometry"]["outcomes"], mixed["outcomes"], strict=True))
        mixed["changed_outcomes_vs_geometry"] = [i for i, (a, b) in enumerate(paired) if a != b]
        mixed["vla_rms_deg"] = read(folder / "spatial/sector24.json")["vla_rms_deg"]
        summary[tag + "/hybrid"] = mixed
    for item in summary.values():
        if item["initial_sha256"] != summary["geometry"]["initial_sha256"]:
            raise ValueError("Разные физические стартовые состояния. Проверьте " + item["engine"])
        item["paired"] = {}
        for ref in ("pan_mean", "geometry"):
            score = {}
            for field, valid in (("success", {"full", "partial"}), ("full", {"full"})):
                a = np.asarray([s in valid for s in item["outcomes"]])
                b = np.asarray([s in valid for s in summary[ref]["outcomes"]])
                assert int(a.sum()) == item[field] and int(b.sum()) == summary[ref][field]
                score[field] = dict(
                    gained=np.flatnonzero(a & ~b).tolist(), lost=np.flatnonzero(~a & b).tolist()
                )
            item["paired"][ref] = score
    name = "sector24-so101-results.json" if tuple(tags) == ("so101",) else "sector24-results.json"
    if single:
        name = "sector24-single-" + single + ".json"
    seal(DESC / name, summary)
    print({name: r["success"] for name, r in summary.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "parity", "lock", "complete"))
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument(
        "--supplement", action="store_true", help="Отдельное сравнение дополнительной модели SO101"
    )
    args = p.parse_args()
    tags = ("so101",) if args.supplement else PRIMARY
    if args.stage in ("select", "parity"):
        for tag in [args.model] if args.model else tags:
            (select if args.stage == "select" else parity)(tag)
    elif args.stage == "lock":
        if args.model:
            p.error("Все варианты фиксируются одновременно")
        locked(tags)
        print("Locked")
    else:
        complete(tags, args.model)


if __name__ == "__main__":
    main()
