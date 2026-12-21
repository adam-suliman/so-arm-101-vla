"""Парный тест памяти по обученным ориентирам и прогнозов SmolVLA 50×6. Только симуляция."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

from simv4_budget import OUT, ROOT, check, kit
import simv4_horizon_run as base
from simv4_horizon_run import read, save, digest, STEPS, STRIDE, observed_features, fingerprint
from simv4_slots_run import dependency_set, Ensemble, hashes
from src.simv4_cases import EXP, cases
from src.simv4_intent import prepare_observation
from simv4_protocol import seal

P = EXP / "memmarks-protocol.json"
R = EXP / "results-memmarks.json"
B = EXP / "slots-choice.json"
Q = EXP / "slots-protocol.json"
C = OUT / "marksselect" / "choice.json"
INDEX = OUT / "marks1" / "index.json"
PREFIX = "tempo-slots-points-"
GROUPS = ("pilot", "field", "edge")


def inputs():
    selection = read(C)
    folder = OUT / selection["selected"]["network"]
    assert selection["index"] == digest(INDEX)
    assert selection["weights"][folder.name] == digest(folder / "best.safetensors")
    extras = [
        Path(__file__).resolve(),
        ROOT / "src/simv4_marks.py",
        ROOT / "scripts/simv4_marks_net.py",
        INDEX,
        C,
        folder / "best.safetensors",
        folder / "mapping.npz",
        ROOT / "scripts/simv4_horizon_run.py",
    ]
    return {**dependency_set(), **{p.relative_to(ROOT).as_posix(): digest(p) for p in extras}}


def design():
    sets = read(Q)["cases"]
    test = set()
    for group in GROUPS[1:]:
        item = sets[group]
        rows = cases(item["split"], item["count"], item["begin"])
        assert fingerprint(rows) == item["hash"]
        test.update(ex["seed"] for ex in rows)
    assert len(test) == 352
    train_files = {}
    for part in ("train", "val"):
        path = INDEX.parent / (part + "-scenes.json")
        train_files[part] = digest(path)
        assert all(s["seed"] not in test for s in read(path)["cases"])
    if not P.exists():
        for key in GROUPS[1:]:
            for root in ("tempo-slots-final-", PREFIX):
                assert not (OUT / (root + key)).exists()
    return dict(
        schema="memmarks-paired-1",
        reference=digest(Q),
        cases=sets,
        labels=train_files,
        files=inputs(),
        choice=digest(C),
        settings=read(C)["selected"],
        difference="Use the same chosen 50x6 slot model, time code, weights, retry logic, fusion and physical "
        "simulator. Change only the visual estimator at each nine-frame search to learned marks and projection. "
        "No analytical camera calibration in the detector. Both controllers retain the same polar observation "
        "encoding and learned grip drift correction. All cases counted, outcomes paired by initial scene.",
    )


def settings(group, pilot="slots-pilot"):
    if group == "pilot":
        return SimpleNamespace(
            split="dev_anywhere",
            begin=450000,
            count=3,
            run=PREFIX + group,
            attempts=1,
            checkpoint=pilot,
            vision="points",
            scene=None,
            windows=1,
            growth=0.0,
        )
    assert group in GROUPS
    opt = read(B)["chosen"]["options"]
    assert read(B)["lock"] == digest(Q)
    assert digest(OUT / opt["checkpoint"] / "best.safetensors") == opt["model"]
    d = read(P)["cases"][group]
    return SimpleNamespace(
        split=d["split"],
        begin=d["begin"],
        count=d["count"],
        run=PREFIX + group,
        checkpoint=opt["checkpoint"],
        vision="points",
        scene=None,
        windows=opt["windows"],
        growth=opt["growth"],
        attempts=opt["attempts"],
    )


class Listener(base.Broker):
    """Сервер знает только модель, номера тактов, измерения шести суставов и последовательность RGB."""

    def __init__(self, model, checkpoint, marks):
        self.marks = marks
        super().__init__(model, checkpoint)

    def _respond(self, pipe):
        import cv2

        cv2.setNumThreads(1)
        try:
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            feats = None
            while True:
                try:
                    raw = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(raw, dtype="<f8").reshape(-1, 6)
                n = len(q)
                assert n in (1, 9) and np.isfinite(q).all()
                pixels = pipe.recv_bytes(n * 640 * 480 * 3)
                rgb = np.frombuffer(pixels, np.uint8).reshape(n, 480, 640, 3)
                with self.lock:
                    if n == 9:
                        feats = None
                        tick = 0
                        try:
                            loc = self.marks(None, list(zip(q, rgb, strict=True)), None)
                        except ValueError as ex:
                            if str(ex) not in ("target_missing", "rabbit_missing"):
                                raise
                            result = dict(error=str(ex))
                        else:
                            loc["detector"] = "points"
                            loc = prepare_observation(loc, inner=True, compensate=True)
                            feats = observed_features(loc)
                            result = dict(estimate=loc, features=feats.tolist())
                    else:
                        assert feats is not None and tick < STEPS
                        result = self.model.act(q[0], rgb[0].copy(), feats, tick)
                        result["tick"] = tick
                        tick += STRIDE
                    self.calls += 1
                result["rgb_sha256"] = hashlib.sha256(pixels).hexdigest()
                result["q_sha256"] = hashlib.sha256(raw).hexdigest()
                pipe.send_bytes(json.dumps(result, allow_nan=False).encode())
        except Exception as err:
            import traceback

            traceback.print_exc()
            self.errors.append(repr(err))
        finally:
            pipe.close()


def parent(group):
    a = settings(group)
    check(6890, 4580, 1600 + a.count * 4, commit=6500)
    folder = OUT / a.run
    if folder.exists():
        raise FileExistsError(folder)
    if group != "pilot":
        assert read(P) == design()
    deps = inputs()
    original = base.dependencies(a)
    from simv4_slots_model import Wrist
    from simv4_marks_net import MarksDetector

    policy = Ensemble(Wrist(a.checkpoint), a)
    selected = read(C)["selected"]
    head = MarksDetector(OUT / selected["network"], threshold=selected["threshold"])
    server = Listener(policy, a.checkpoint, head)
    try:
        check(3400, 1200, 1050, commit=2100)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        code = kit(Path(__file__).resolve(), ["--run", group])
        if code or server.errors or not (folder / "result.json").exists():
            raise RuntimeError((code, server.errors, server.calls))
        assert deps == inputs()
        assert read(folder / "run.json")["files"] == original
        assert read(folder / "result.json")["query_count"] == server.calls
        save(
            folder / "mixture.json",
            dict(
                args=vars(a),
                files=hashes(),
                calls=server.calls,
                result=digest(folder / "result.json"),
                command=sys.argv[1:],
            ),
        )
        meta = read(OUT / a.checkpoint / "info.json")["args"]
        save(
            folder / "slots.json",
            dict(
                schema="slots-rollout-v1",
                files=dependency_set(),
                mixture=digest(folder / "mixture.json"),
                clock=meta["clock"],
                hint=meta["hint"],
                denoise=meta["denoise"],
            ),
        )
        save(
            folder / "points.json",
            dict(
                schema="paired-points-v1",
                files=deps,
                slots=digest(folder / "slots.json"),
                protocol=digest(P) if group != "pilot" else None,
            ),
        )
    finally:
        server.close()


def child(group):
    a = settings(group)
    a.kit = True
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            base.run(sim, a)
        finally:
            sim.close()
    except BaseException:
        import traceback

        print("ERROR", traceback.format_exc(), flush=True)
        raise
    finally:
        app.shutdown()


def check_stream(group):
    d = OUT / (PREFIX + group)
    a = settings(group)
    meta = read(d / "points.json")
    assert meta["files"] == inputs() and meta["slots"] == digest(d / "slots.json")
    assert meta["protocol"] == (digest(P) if group != "pilot" else None)
    assert read(d / "run.json")["args"] == dict(vars(a), kit=True)
    verified = 0
    pos = base.scan_motion(base.stations())[1] - 1
    for row in map(json.loads, (d / "episodes.jsonl").read_bytes().splitlines()):
        with np.load(d / (row["id"] + ".npz")) as f:
            q = f["track"][:, :6]
        events = iter(e for e in row["events"] if e["name"] in ("scan", "predict"))
        for decision in row["decisions"]:
            for j, block in enumerate((decision["scan"], *decision["blocks"])):
                ev = next(events)
                if j:
                    assert ev["name"] == "predict" and ev["begin"] > 0
                    part = q[[ev["begin"] - 1]]
                else:
                    assert ev["name"] == "scan"
                    part = q[ev["begin"] + pos]
                    assert (
                        block.get("error") in ("rabbit_missing", "target_missing")
                        or block["estimate"]["detector"] == "points"
                    )
                assert (
                    block["q_sha256"]
                    == hashlib.sha256(np.ascontiguousarray(part, dtype="<f8").tobytes()).hexdigest()
                )
                verified += 1
        assert next(events, None) is None
    t = read(d / "slots-checked.json")
    assert verified == t["query_count"] and t["extra"] == digest(d / "slots.json")
    assert t["spec"] == digest(d / "run.json") and t["rows"] == digest(d / "episodes.jsonl")
    return dict(
        signals=verified, audit=digest(d / "slots-checked.json"), points=digest(d / "points.json")
    )


def audit(group):
    from simv4_slots_audit import audit as replay

    replay(PREFIX + group)
    out = check_stream(group)
    save(OUT / (PREFIX + group) / "points-checked.json", out)
    print("POINTS", group, out)


def report():
    from simv4_slots_report import check_group
    from scipy.stats import binomtest

    assert design() == read(P)
    answer = {}
    for group in GROUPS[1:]:
        d = OUT / (PREFIX + group)
        other = OUT / ("tempo-slots-final-" + group)
        assert check_stream(group) == read(d / "points-checked.json")
        opt = read(B)["chosen"]["options"]
        ref, values = check_group(other.name, group)
        unit, points = check_group(d.name, group)
        assert ref["options"] == opt
        actual = unit["options"]
        assert all(
            actual[k] == opt[k] for k in ("checkpoint", "model", "attempts", "windows", "growth")
        )
        assert actual["vision"] == "points"
        for x, y in zip(values, points, strict=True):
            assert x["id"] == y["id"] and x["initial"] == y["initial"]
            assert (
                x["decisions"][0]["scan"]["rgb_sha256"] == y["decisions"][0]["scan"]["rgb_sha256"]
            )
        paired = {}
        for key in ("completed", "strict"):
            gain = sum(y[key] and not x[key] for x, y in zip(values, points, strict=True))
            lost = sum(x[key] and not y[key] for x, y in zip(values, points, strict=True))
            paired[key] = dict(
                gain=gain,
                lost=lost,
                both=sum(x[key] and y[key] for x, y in zip(values, points, strict=True)),
                mcnemar_p=float(binomtest(gain, gain + lost).pvalue) if (gain + lost) else 1.0,
            )
        answer[group] = dict(
            reference=ref, points=unit, paired=paired, incoming=digest(d / "points-checked.json")
        )
        print(group, ref["rank"], unit["rank"], paired)
    seal(R, dict(primary=digest(B), protocol=digest(P), results=answer))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--run", choices=GROUPS)
    g.add_argument("--audit", choices=GROUPS)
    g.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Запрещено отключать assert")
    if args.kit:
        assert args.run
        child(args.run)
    else:
        os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
        if args.run:
            parent(args.run)
        else:
            check(3100, 0, 290, commit=2550)
            if args.audit:
                audit(args.audit)
            elif args.plan:
                seal(P, design())
            else:
                report()
