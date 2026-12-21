"""Парный протокол на искусственных данных. Без чтения контрольных сцен и загрузки модели."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / ".cache/simv4-extra")]
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled")
from simv4_isaac_archive import guard as spare
from simv4_isaac_transfer import guard as peak


def guard():
    spare()
    return peak()


guard()
import numpy as np
import simv4_isaac_paired as cli
import simv4_isaac_paired_eval as pair
from simv4_isaac_compact import digest, save, read, file_sha
from simv4_isaac_eval import rollout, load_frames, frame_hashes


class FakeSim:
    def __init__(self, drift=False):
        self.drift = drift
        self.moves = 0

    def reset(self, pose, home, goal):
        self.x = np.r_[home, pose, np.zeros(8)].astype(np.float32)
        return self.x

    def step(self, commands):
        self.moves += 1
        out = np.tile(self.x, (len(commands), 1))
        out[:, :6] = commands
        if self.drift:
            out[:, 1] += 0.02
        return out

    def scan(self, commands, indices):
        rgb = np.zeros((9, 480, 640, 3), np.uint8)
        rgb[:, 0, 0, 0] = np.arange(1, 10)
        return self.step(commands), rgb


class FakePolicy:
    def __init__(self, error=False):
        self.error = error

    def predict(self, frames):
        assert len(frames) == 9
        assert all(q.shape == (6,) and im.shape == (480, 640, 3) for q, im in frames)
        signature = digest(np.stack([im for q, im in frames]))
        if self.error:
            return dict(error="not_seen", rgb_sha256=signature)
        return dict(actions=np.tile(frames[-1][0], (8, 1)).tolist(), rgb_sha256=signature)


def fixture(root):
    home, rgb, raw = root / "paired", root / "paired-rgb", root / "source"
    for d in (home, rgb, raw, home / "predict"):
        d.mkdir()
    case = pair.cases("rtx_dev", 1)[0]
    uid = case["id"]
    a = SimpleNamespace(mode="learned", run=raw.name, from_scan=None)
    row = rollout(
        FakeSim(), a, root, case, *pair.scan_motion(pair.stations()), FakePolicy(), None, None
    )
    (raw / "episodes.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    q, images = load_frames(raw, uid)
    observed = dict(
        id=uid,
        file_sha256=file_sha(raw / (uid + ".npz")),
        outcome="scanned",
        **frame_hashes(q, images),
    )
    with np.load(raw / (uid + ".npz")) as fp:
        poses = fp["scan_track"][fp["observations"] - 1, 6:13]
    images[:, 10, 10, 0] = 90
    out = rgb / (uid + "-frames.npz")
    np.savez(out, rgb=images, q_rad=q)
    record = dict(
        id=uid,
        file_sha256=file_sha(out),
        poses_sha256=digest(poses.astype(np.float64)),
        **frame_hashes(q, images),
    )
    job = dict(count=1, requested_settings={}, render_profile=pair.compact.PROFILE)
    sub = dict(
        job=job,
        policy=dict(sha256="fixture"),
        observations=[observed],
        cases=[case],
        split="rtx_dev",
        scene_sha256=pair.fingerprint([case]),
    )
    save(home / "submission.json", sub)
    save(rgb / "job.json", job)
    save(
        rgb / "settings.json",
        dict(
            requested={},
            render_profile=pair.compact.PROFILE,
            observed={"/renderer/active": "rtx", "/rtx/post/aa/op": 0},
        ),
    )
    save(rgb / "resources.json", dict(stop=None, exit_code=0))
    save(rgb / "kit_options.json", {})
    (rgb / "engine.log").touch()
    save(
        rgb / "result.json",
        dict(
            episodes=[record],
            n=1,
            loaded_heavy=[],
            hardware_renderer="rtx",
            render_profile=pair.compact.PROFILE,
            job_sha256=file_sha(rgb / "job.json"),
        ),
    )
    return home, rgb, raw, sub


class TestPaired(TestCase):
    def setUp(self):
        guard()

    def tearDown(self):
        guard()

    def test_memory_guard(self):
        def make(values):
            return [dict(pair.compact.NEED, commit=v) for v in values]

        self.assertTrue(pair.compact.stable_budget(make([7600, 7600, 7610, 7750])))
        for values in ([7599, 7600, 7601, 7601], [7600] * 3, [7600, 7751, 7600, 7601]):
            self.assertFalse(pair.compact.stable_budget(make(values)))
        self.assertEqual(pair.compact.KILL_COMMIT, 1900)
        self.assertEqual(pair.compact.STOP["commit"], 2450)

    def test_rig(self):
        from so101_kinematics import SO101Kinematics
        from scipy.spatial.transform import Rotation

        rig = pair.compact.Rig()
        rng = np.random.default_rng(65001)
        for q in [*pair.stations(), *rng.uniform(-2, 2, (16, 6))]:
            ref = SO101Kinematics.forward(rig, q)
            for k, v in rig.forward(q).items():
                np.testing.assert_allclose(v, ref[k], atol=1e-12, rtol=0)
            p = rng.normal(size=4)
            np.testing.assert_allclose(
                pair.compact.rotate_wxyz(p),
                Rotation.from_quat(np.roll(p, -1)).as_matrix(),
                atol=1e-12,
                rtol=0,
            )

    def test_dev_cli(self):
        a = cli.options(["plan", "--source", "rx_dev", "--run", "pair-dev", "--split", "rtx_dev"])
        self.assertEqual(a.checkpoint, "key4")

    def test_wrong_split(self):
        args = SimpleNamespace(source="fixture", split="rtx_test", checkpoint="key4")
        b = dict(
            mode="learned",
            run="fixture",
            split=args.split,
            checkpoint="key4",
            vision=pair.VISION,
            begin=0,
            save_tracks=True,
            snapshots=16,
            count=16,
        )
        meta = dict(args=b, setup=pair.SETUP, cell=pair.CELL, hz=pair.HZ)
        with patch.object(
            pair, "cases", side_effect=AssertionError("Контрольные сцены не открываем")
        ):
            with self.assertRaises(ValueError):
                pair.source_criteria(
                    args, meta, dict(splits={"rtx_test": dict(count=100, sha256="_")})
                )

    def test_reset_stays_in_denominator(self):
        row = dict(
            id="one",
            outcome="reset_unstable",
            initial=[0.0] * 21,
            extra_settle_steps=90,
            success=False,
            full=False,
        )
        row["initial"][13] = 0.03
        pair.reset_consistency(row)
        self.assertEqual(pair.paired_counts([row], [row])["success"]["neither"], 1)
        row["initial"][13] = 0.0
        with self.assertRaisesRegex(ValueError, "сброса"):
            pair.reset_consistency(row)
        pair.reset_consistency(row, inherited=True)

    def test_paired_counts(self):
        records = [dict(id=str(i), success=i > 1) for i in range(4)]
        comparison = [dict(id=str(i), success=i % 2 > 0) for i in range(4)]
        result = pair.paired_counts(records, comparison)
        self.assertEqual(result["success"], dict(neither=1, rtx_only=1, cpu_only=1, both=1))
        self.assertEqual(result["full"]["neither"], 4)

    def run_scenario(self, *, drift=False, error=False):
        with tempfile.TemporaryDirectory(prefix="fixture-paired-") as temp:
            root = Path(temp)
            with (
                patch.object(pair.compact, "BASE", root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                home, rgb, raw, sub = fixture(root)
                save(home / "render.json", pair.render_record(home, rgb, raw, sub, True))
                self.assertEqual(
                    read(home / "render.json"), pair.render_record(home, rgb, raw, sub)
                )
                pair.rollouts(home, rgb, sub, "predict", None, FakePolicy(error))
                sim = FakeSim(drift)
                pair.rollouts(home, rgb, sub, "replay", sim)
                summary = pair.verify(home, raw, sub)
                self.assertEqual(sim.moves, 1 if error or drift else 2)
                self.assertEqual(summary["eligibility"]["identical_q"], int(not drift))
                self.assertEqual(summary["rtx"]["n"], 1)
                # Минус один байт должен ломать привязку к прогнозу и проверку физических результатов.
                path = home / "predict/episodes.jsonl"
                path.write_bytes(path.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    pair.verify(home, raw, sub)
                return summary["episodes"][0]["rtx"]

    def test_submission_and_recovery(self):
        with tempfile.TemporaryDirectory(prefix="fixture-paired-") as temp:
            root = Path(temp)
            home, rgb, raw, sub = fixture(root)
            uid = sub["cases"][0]["id"]
            path = raw / (uid + ".npz")
            src = pair.episodes(raw)
            policy = dict(
                sha256="fixture", checkpoint="key4", vision=pair.VISION, SIMV4_RTX_WHITE="1"
            )
            args = SimpleNamespace(
                split="rtx_dev", source=raw.name, run=home.name, checkpoint="key4"
            )
            b = dict(
                mode="learned",
                run=args.source,
                split=args.split,
                checkpoint="key4",
                vision=pair.VISION,
                begin=0,
                save_tracks=True,
                snapshots=1,
                count=1,
            )
            save(
                raw / "run.json",
                dict(
                    args=b,
                    setup=pair.SETUP,
                    cell=pair.CELL,
                    hz=pair.HZ,
                    cases=sub["cases"],
                    hash=sub["scene_sha256"],
                    files={},
                ),
            )
            save(
                raw / "policy.json",
                dict(sha256="fixture", checkpoint="key4", views=pair.stations().tolist()),
            )
            save(raw / "result.json", pair.summary(src))
            with (
                patch.object(pair.compact, "BASE", root),
                patch.object(pair, "policy_contract", return_value=policy),
                patch("src.simv4_manifest.files", return_value={}),
                patch.object(pair.compact, "shader_seed", return_value={}),
                patch.object(pair, "ROOT", root),
                patch.object(
                    pair,
                    "file_sha",
                    side_effect=lambda p: file_sha(p) if p.is_file() else "fixture",
                ),
                patch.object(pair.compact, "JOINTS", root / "joints.json"),
                patch.object(pair.compact, "PERFORMANCE", root / "performance.kit"),
            ):
                full = pair.submission(args, raw, rgb)
                q, images = load_frames(raw, uid)
                (raw / (uid + "-frames.npz")).rename(raw / "hidden.npz")
                with self.assertRaisesRegex(ValueError, "recover"):
                    pair.submission(args, raw, rgb)
                output = root / (args.run + "-cpu")
                output.mkdir()

                def image(x, p, goal):
                    index = next(i for i, view in enumerate(q) if np.array_equal(view, x))
                    return images[index]

                renderer = SimpleNamespace(wrist=image)
                with self.assertRaisesRegex(ValueError, "RGB"):
                    pair.recover_views(
                        sub["cases"][0], path, dict(rgb_sha256="bad"), renderer, output
                    )
                restored = pair.recover_views(
                    sub["cases"][0], path, src[0]["prediction"], renderer, output
                )
                save(
                    output / "result.json",
                    dict(raw_sha256=file_sha(raw / "run.json"), restored=[restored]),
                )
                again = pair.submission(args, raw, rgb)
                self.assertEqual(
                    again["observations"][0].pop("recovery_sha256"),
                    file_sha(output / "result.json"),
                )
                self.assertEqual(full, again)

    def test_profile_cannot_be_mixed(self):
        with tempfile.TemporaryDirectory(prefix="fixture-paired-") as temp:
            home, rgb, raw, sub = fixture(Path(temp))
            path = rgb / "settings.json"
            settings = read(path)
            settings["observed"]["/rtx/post/aa/op"] = 3
            save(path, settings)
            with self.assertRaisesRegex(ValueError, "съёмки"):
                pair.render_record(home, rgb, raw, sub, True)

    def test_roundtrip(self):
        self.assertEqual(self.run_scenario(), "no_contact")

    def test_missing_prediction(self):
        self.assertEqual(self.run_scenario(error=True), "no_search")

    def test_replay_mismatch(self):
        self.assertEqual(self.run_scenario(drift=True), "replay_mismatch")


if __name__ == "__main__":
    main()
