"""Проверить парность обучения, входов и пересчитать оценки по всем трекам."""

import json
from pathlib import Path
import numpy as np
from simv4_report import OUT, EXP, ROOT, digest, read, seal, stats, HZ
from simv4_audit import audit
from src.simv4_cases import cases, fingerprint, SETUP
from src.simv4_action import LIMITS
from src.rabbit_sim import MotionPlan


def check_pair():
    real, mixed = [read(OUT / ("chunk-" + src) / "info.json") for src in ("real", "mixed")]
    base = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    assert real["source"] == mixed["source"] == base
    for k in (
        "cache_sha256",
        "schema",
        "params",
        "layers",
        "files",
        "seed",
        "selection",
        "versions",
    ):
        assert real[k] == mixed[k], k
    for k in (
        "batch",
        "steps",
        "common_columns",
        "real_common_sha256",
        "time_seed",
        "noise_seed",
        "validation_seed",
        "validation_offset_seed",
        "time_table_sha256",
        "lr_sha256",
        "validation",
    ):
        assert real["plan"][k] == mixed["plan"][k], k
    assert dict(real["config"], source="mixed", run="chunk-mixed") == mixed["config"]
    assert real["plan"]["steps"] == 2800 and real["plan"]["batch"] == 8
    for src, r in (("real", real), ("mixed", mixed)):
        assert r["plan"]["sim_draws"] == (11200 if src == "mixed" else 0)
        assert r["plan"]["sim_draws"] + r["plan"]["real_draws"] == 22400
        for script, sha in r["files"].items():
            assert digest(ROOT / "scripts" / script) == sha, script
        assert digest(OUT / r["config"]["cache"] / "index.json") == r["cache_sha256"]
    records = {}
    for src in ("real", "mixed"):
        folder = OUT / ("chunk-" + src)
        res = read(folder / "result.json")
        assert res["step"] == 2800 and res["weights_sha256"] == digest(folder / "best.safetensors")
        records[src] = dict(
            info=digest(folder / "info.json"),
            train=res["train"],
            validation=res["validation"],
            result=digest(folder / "result.json"),
            step=res["step"],
            weight=res["weights_sha256"],
        )
    assert (
        records["real"]["train"]["noise_probe_sha256"]
        == records["mixed"]["train"]["noise_probe_sha256"]
    )
    return records, base["sha256"]


def check_run(folder, sha, initial, reference):
    report = audit(folder, False)
    rec = read(folder / "run.json")
    assert rec["setup"] == SETUP and rec["hz"] == HZ and rec["horizon"] == 10
    assert rec["sha256"] == sha
    assert rec["cases"] == cases("sector", 24, 0) and rec["hash"] == fingerprint(rec["cases"])
    rows = [json.loads(s) for s in (folder / "episodes.jsonl").read_bytes().splitlines()]
    assert [x["id"] for x in rows] == [str(i) for i in initial["uid"]]
    assert all(r["queries"] == 60 and r["steps"] == 600 and r["initial_mae"] < 1 for r in rows)
    starts = np.array([r["initial"] for r in rows])
    if reference is not None:
        np.testing.assert_allclose(starts, reference, atol=1.0e-6, rtol=0)
    for ix, r in enumerate(rows):
        with np.load(folder / (r["id"] + ".npz")) as f:
            data = f["raw"]
            assert data.shape == (60, 50, 6) and np.isfinite(data).all()
            plan = MotionPlan(SETUP, LIMITS, initial["home"][ix])
            reconstructed = np.array(
                [q for block in data for q, _, _ in plan.block(block.tolist(), 10)]
            )
            np.testing.assert_allclose(reconstructed, f["commands"], atol=1.0e-7, rtol=0)
    print(folder.name, report["success"], report["full"], report["outcomes"], flush=True)
    return dict(
        run=folder.name,
        report=report,
        policy=sha,
        latency_p50_of_medians_ms=stats([r["inference_ms"][0] for r in rows])["p50"],
        same_rgb_error_max=max(r["initial_mae"] for r in rows),
    ), starts


def main():
    if not __debug__:
        raise RuntimeError("Нужны включённые assert")
    training, sha = check_pair()
    with np.load(OUT / "sector24" / "initial.npz") as initial:
        out = {}
        out["initial"], start = check_run(OUT / "native24", sha, initial, None)
        for src in ("real", "mixed"):
            out[src], _ = check_run(
                OUT / ("chunk" + src + "24"), training[src]["weight"], initial, start
            )
    seal(
        EXP / "results-real-vs-mixed.json",
        dict(
            runs=out,
            training=training,
            cmd="simv4_chunk_report.py",
            script=digest(Path(__file__)),
            input_sha256=digest(OUT / "sector24" / "input.npz"),
            poses_sha256=digest(OUT / "sector24" / "initial.npz"),
            base_sha256=sha,
        ),
    )


if __name__ == "__main__":
    main()
