"""Лёгкие тесты формата. Все кадры и траектории здесь искусственные. Без Kit и torch."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import simv4_isaac as orchestrator
from simv4_isaac import ROOT, local, parse

sys.path[:0] = [str(ROOT), str(ROOT / ".cache/simv4-extra")]
import numpy as np
from simv4_isaac_env import MATCHED, camera_config, camera_mode, profile
from simv4_isaac_eval import (
    compare_scan,
    digest,
    episodes,
    evaluate,
    frame_hashes,
    frames_path,
    load_frames,
    plan,
    verify,
)
from src.simv4_wrist import stations


class Stub:
    metadata = {"test_fixture": True}

    def __init__(self, offset=0):
        self.offset = offset

    def reset(self, pose, home, goal):
        self.row = np.r_[home, pose, np.zeros(8)].astype(np.float32)
        return self.row

    def step(self, commands):
        t = np.tile(self.row, (len(commands), 1))
        t[:, :6] = commands
        t[:, 0] += self.offset
        return t

    def scan(self, commands, stops):
        rgb = np.zeros((len(stops), 480, 640, 3), dtype=np.uint8)
        rgb[:, 0, 0, 0] = np.arange(1, len(stops) + 1)
        return self.step(commands), rgb


class MockPolicy:
    sha = "test-only"

    def __init__(self, checkpoint, directory):
        self.checkpoint = checkpoint

    def predict(self, frames):
        q, rgb = map(np.stack, zip(*frames))
        assert q.shape == (9, 6) and rgb.shape == (9, 480, 640, 3)
        reply = dict(rgb_sha256=digest(rgb))
        if self.checkpoint == "error":
            return dict(reply, error="fixture_no_search")
        keys = np.tile(stations()[-1], (8, 1))
        if self.checkpoint == "far":
            keys[1, 0] = 10.0
        return dict(reply, actions=keys.tolist())

    def close(self):
        pass


class Protocol(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tests", prefix="fixture-")
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_staged_vision(self):
        for name in ("multi-aim", "yolo-gpu-aim", "yolo-gpu-retry-aim"):
            a = parse(
                [
                    "--run",
                    "triplet",
                    "--mode",
                    "staged",
                    "--vision",
                    name,
                    "--checkpoint",
                    "key4",
                    "--device",
                    "cpu",
                    "--lean",
                    "--plan",
                ]
            )
            scan, predict, replay = orchestrator.stages(a)
            self.assertEqual(predict.from_scan, scan.run)
            self.assertEqual(replay.from_scan, scan.run)
            self.assertEqual(replay.predictions, predict.run)
            self.assertEqual([j.checkpoint for j in (scan, predict, replay)], [None, "key4", None])
            self.assertEqual(
                [plan(j)["rtx"] for j in (scan, predict, replay)], [True, False, False]
            )
            folder = self.base / name
            folder.mkdir()
            with patch.dict(
                os.environ, SIMV4_VISION="wrist", SIMV4_PIPE="ignored", SIMV4_NONCE="ignored"
            ):
                args, env = orchestrator.environment(predict, folder)
            self.assertEqual(env["SIMV4_VISION"], name)
            self.assertEqual(env["SIMV4_RTX_WHITE"], "1")
            self.assertNotIn("SIMV4_PIPE", env)
            self.assertNotIn("SIMV4_NONCE", env)
            if name.startswith("yolo-gpu"):
                self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
            self.assertIn("policy-env", args[0])

    def test_staged_execute_and_resume(self):
        def launch(job, directory, **kwargs):
            directory.mkdir()
            evaluate(None if job.mode == "predict" else Stub(), job, self.base, MockPolicy)

        a = parse(
            [
                "--run",
                "stages",
                "--mode",
                "staged",
                "--checkpoint",
                "ok",
                "--vision",
                "multi-aim",
                "--count",
                "1",
                "--split",
                "dev",
            ]
        )
        with (
            patch.object(orchestrator, "BASE", self.base),
            patch.object(orchestrator, "wait_for_budget"),
            patch.object(orchestrator, "policy_contract"),
            patch.object(orchestrator, "launch", side_effect=launch) as task,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            orchestrator.run_jobs(a)
            self.assertEqual(task.call_count, 3)
            self.assertTrue(episodes(self.base / "stages-replay")[0]["replay"]["matched"])
            a.resume = True
            orchestrator.run_jobs(a)
            self.assertEqual(task.call_count, 3)
            a.vision = "yolo-gpu-aim"
            with self.assertRaisesRegex(ValueError, "возобновления"):
                orchestrator.run_jobs(a)

    def test_rejected_changed_predictions(self):
        self.job("scan", "a")
        self.job(
            "predict", "b", ["--from-scan", "a", "--checkpoint", "ok", "--vision", "multi-aim"]
        )
        with self.assertRaisesRegex(ValueError, "распознавания"):
            self.job(
                "replay",
                "wrong",
                ["--from-scan", "a", "--predictions", "b", "--vision", "yolo-gpu-aim"],
            )
        folder = self.base / "b"
        path = folder / "episodes.jsonl"
        data = json.loads(path.read_bytes())
        data["prediction"]["actions"][0][0] += 0.01
        path.write_text(json.dumps(data) + "\n", "utf8")
        with self.assertRaisesRegex(ValueError, "SHA"):
            verify(folder)

    def test_unstable_reset_is_not_dropped(self):
        original = Stub.reset

        def unstable(sim, *args):
            state = original(sim, *args)
            state[13] = 1.0
            return state

        with patch.object(Stub, "reset", unstable):
            a = self.job("scan", "a")
            b = self.job("predict", "b", ["--from-scan", "a", "--checkpoint", "ok"])
            c = self.job("replay", "c", ["--from-scan", "a", "--predictions", "b"])
        for row in (a, b, c):
            self.assertEqual(row["outcome"], "reset_unstable")
            self.assertFalse(row["success"])
            self.assertNotIn("prediction", row)
        self.assertEqual(a["extra_settle_steps"], 90)

    def test_contract_and_changed_model(self):
        from simv4_isaac_contract import policy_contract, file_sha

        def write(name, content):
            path = self.base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                content if isinstance(content, bytes) else json.dumps(content).encode()
            )
            return path

        base = write("pretrained/model.safetensors", b"test-only")
        config = write("pretrained/config.json", {})
        bundle = dict(
            checkpoint="pretrained",
            sha256=file_sha(base),
            files=[dict(path="config.json", sha256=file_sha(config))],
        )
        write("experiments/rabbit-real-v3-sim-v1/setup.json", dict(policy_bundle=bundle))
        write("src/simv4_intent.py", b"# fixture")
        write("src/simv4_inner.py", b"# fixture")
        write("experiments/rabbit-sim-v4/inner_train.json", dict(modes=[]))
        folder = Path("outputs/rabbit-sim-v4/key4")
        write(
            folder / "info.json",
            dict(id="key4", config=dict(run="key4", depth=2, inner=True), checkpoint=bundle),
        )
        data = dict(config="key4", depth="2", step="3600", source=file_sha(base))
        header = json.dumps(dict(__metadata__=data)).encode()
        weights = write(
            folder / "best.safetensors", len(header).to_bytes(8, "little") + header + b"body"
        )
        write(folder / "result.json", dict(best=3600, weights_sha256=file_sha(weights)))
        self.assertEqual(policy_contract("key4", "wrist", self.base)["sha256"], file_sha(weights))
        with self.assertRaisesRegex(ValueError, "Некорректная модель"):
            policy_contract("../key4", "wrist", self.base)
        with weights.open("ab") as f:
            f.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            policy_contract("key4", "wrist", self.base)

    def test_scene_roundoff(self):
        from simv4_isaac_eval import same_scenes

        base = dict(id="dev", start=[0.11, 0.02], goal=[0.24, -0.10], yaw=0.2)
        self.assertTrue(same_scenes([base], [dict(base, yaw=0.2 + 1e-16)]))
        self.assertFalse(same_scenes([base], [dict(base, yaw=0.2 + 1e-8)]))
        self.assertFalse(same_scenes([base], [dict(base, id="different")]))

    def test_modified_track(self):
        row = self.job("scan", "scan")
        path = self.base / "scan" / (row["id"] + ".npz")
        with path.open("ab") as stream:
            stream.write(b"altered")
        with self.assertRaisesRegex(ValueError, "SHA"):
            verify(self.base / "scan")

    def test_profile(self):
        native = dict(
            MATCHED, bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625
        )
        cfg = SimpleNamespace(sim=SimpleNamespace(physx=SimpleNamespace(**native)))
        self.assertEqual(profile(cfg, "native")["configured"], native)
        self.assertEqual(profile(cfg, "matched")["configured"], MATCHED)

    def test_lean_render_modes(self):
        for mode in ("scan", "replay"):
            a = SimpleNamespace(lean=True, mode=mode)
            cfg = SimpleNamespace(
                scene=SimpleNamespace(front=True, wrist=True),
                observations=SimpleNamespace(policy=SimpleNamespace(front=True)),
            )
            camera_config(cfg, a)
            self.assertIsNone(cfg.scene.front)
            self.assertIsNone(cfg.observations.policy.front)
            self.assertEqual(camera_mode(a), mode == "scan")
            self.assertEqual(bool(cfg.scene.wrist), mode == "scan")

    def test_plan(self):
        a = parse(["--run", "test-development", "--split", "dev", "--plan"])
        self.assertEqual(plan(a)["observations"], [21, 42, 67, 90, 111, 133, 154, 178, 201])
        for name in ["../outside", "../", "..", "a/b", "", "*"]:
            with self.assertRaises(ValueError):
                local(name)

    def job(self, mode, tag, opts=(), offset=0):
        args = parse(["--run", tag, "--mode", mode, "--split", "dev", "--count", "1", *opts])
        run = self.base / tag
        run.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(
                None if mode == "predict" else Stub(offset), args, self.base, MockPolicy
            )
        self.assertEqual(result, verify(run))
        return episodes(run)[0]

    def test_split_vs_online(self):
        self.job("scan", "scan")
        self.job("predict", "pred", ["--from-scan", "scan", "--checkpoint", "ok"])
        repeated = self.job("replay", "again", ["--from-scan", "scan", "--predictions", "pred"])
        direct = self.job("learned", "online", ["--checkpoint", "ok"])
        self.assertEqual(direct["outcome"], "no_contact")
        self.assertEqual(direct["keys"], repeated["keys"])
        self.assertEqual(direct["rgb_sha256"], repeated["rgb_sha256"])
        self.assertTrue(repeated["replay"]["matched"])
        self.assertEqual(repeated["success"], False)
        mismatch = self.job(
            "replay", "deviated", ["--from-scan", "scan", "--predictions", "pred"], 0.01
        )
        self.assertEqual(mismatch["outcome"], "replay_mismatch")
        self.assertFalse(mismatch["success"])

    def test_teacher_plumbing(self):
        row = self.job("smooth", "teacher")
        self.assertEqual(row["outcome"], "no_contact")
        self.assertNotIn("prediction", row)

    def test_score_needs_both_fingers(self):
        from src.simv4_cases import reset_pose
        from src.simv4_score import score

        goal = [0.22, -0.13]
        pose = reset_pose({"start": goal, "yaw": 0.0})
        track = np.zeros((50, 21), dtype=np.float32)
        track[:, 6:13] = pose
        track[:12, 8] += 0.035
        track[:12, 19:] = 0.12
        track[:12, 5] = 0.4
        track[12:, 5] = 1.1
        self.assertTrue(score(track, goal)["success"])
        track[:, 20] = 0.0
        self.assertFalse(score(track, goal)["success"])

    def test_failures_kept(self):
        for label, outcome in (("error", "no_search"), ("far", "unreachable")):
            row = self.job("learned", label, ["--checkpoint", label])
            self.assertEqual(row["outcome"], outcome)
            self.assertFalse(row["full"])

    def test_wrong_profile(self):
        self.job("scan", "scan")
        with self.assertRaisesRegex(ValueError, "параметры поиска"):
            self.job(
                "predict",
                "wrong",
                ["--from-scan", "scan", "--checkpoint", "ok", "--physics-profile", "native"],
            )

    def test_corrupt_observations(self):
        row = self.job("scan", "scan")
        directory = self.base / "scan"
        uid = row["id"]
        q, rgb = load_frames(directory, uid)
        rgb[2] = rgb[1]
        with self.assertRaisesRegex(ValueError, "повторный"):
            frame_hashes(q, rgb)
        np.savez(frames_path(directory, uid), q_rad=q, rgb=rgb, goal=np.zeros(2))
        with self.assertRaisesRegex(ValueError, "Посторонние"):
            verify(directory)

    def test_quaternion_sign(self):
        x = np.zeros((1, 21))
        x[0, 9] = 1.0
        y = x.copy()
        y[0, 9] *= -1
        self.assertTrue(compare_scan(x, y, np.array([1]))["matched"])

    def test_no_heavy_imports(self):
        self.assertFalse({"torch", "isaaclab", "leisaac", "omni", "isaacsim"} & sys.modules.keys())


if __name__ == "__main__":
    unittest.main()
