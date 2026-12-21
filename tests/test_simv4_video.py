"""Контракт повтора. Все данные искусственные, запись и динамика Isaac не запускаются."""

from contextlib import nullcontext
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts import simv4_video as video
from src.simv4_cases import reset_pose


class CameraStub:
    @staticmethod
    def wrist(q, pose, goal):
        return np.full((24, 32, 3), round(q[0] * 50), dtype=np.uint8)

    @staticmethod
    def preview(q, pose, goal):
        return np.zeros((24, 32, 3), dtype=np.uint8)


def fixture():
    case = dict(id="synthetic", goal=[0.2, 0.02], start=[0.2, 0.02], yaw=0.2)
    cfg = dict(args=dict(mode="feedback", slip=True), cases=[case], hz=30)
    rest = reset_pose(case)
    rest[2] -= 0.001
    events, decisions, scans = [], [], []
    sample, command, issued, forced = [], [], [], []
    sizes = dict(
        scan=201,
        align=58,
        descend=51,
        close=39,
        lift=51,
        transfer=77,
        lower=51,
        release=44,
        retreat=82,
        reopen=30,
        to_scan=62,
        scan_ready=26,
        home=87,
    )
    t = 0
    for trial in range(2):
        answer = dict(actions=[], estimate=dict(frame=3, goal_frame=6))
        rec = dict(
            trial=trial, prediction=answer, reason="placed_command" if trial else "lost_in_transfer"
        )
        decisions.append(rec)
        path = (
            ["scan", *video.CONTROL_PHASES, "home"]
            if trial
            else ["scan", *video.CONTROL_PHASES[:5], "reopen", "to_scan", "scan_ready"]
        )
        for phase in path:
            n = sizes[phase]
            events.append(dict(phase=phase, begin=t, end=t + n))
            q = np.zeros((n, 6))
            q[:, 0] = 0.25 + trial
            if phase not in ("close", "lift", "transfer", "lower"):
                q[:, 5] = 1.1
            sent = q.copy()
            observed = np.zeros((n, 21))
            observed[:, :6] = q
            observed[:, 6:13] = rest
            if phase in video.CONTROL_PHASES:
                answer["actions"].append(q[-1].tolist())
            if phase == "scan":
                scans.extend([t + k for k in (21, 42, 67, 90, 111, 133, 154, 178, 201)])
                answer["rgb_sha256"] = hashlib.sha256(
                    CameraStub.wrist(q[0], None, None).tobytes() * 9
                ).hexdigest()
                last_search = t + n
            if phase in ("lift", "transfer"):
                observed[:, 5] = 0.2
                observed[:, 8] += 0.035
                observed[:, 19:21] = 0.05
                if phase == "transfer" and not trial:
                    sent[6:60, 5] += 0.76
                    forced.append([t, t + n])
                    observed[10:, 19:21] = 0.0
                    observed[10:, 5] = sent[10:, 5]
                    observed[15:, 8] -= 0.035
                rec[phase] = dict(
                    held=bool(observed[-1, 5]),
                    residual_deg=round(float(np.rad2deg(observed[-1, 5])), 3),
                )
            issued.append(q)
            command.append(sent)
            sample.append(observed)
            t += n
    payload = dict(
        track=np.vstack(sample),
        commands=np.vstack(command),
        issued=np.vstack(issued),
        ends=np.array([e["end"] for e in events]),
        observations=np.array(scans),
    )
    row = dict(
        events=events,
        decisions=decisions,
        intervention=forced,
        provoked_loss=True,
        recovered=True,
        eval_from=last_search,
        scans=2,
        returned=True,
        total_steps=t,
        outcome="full",
    )
    return cfg, payload, row


def replay(cfg, payload, row):
    with (
        patch.object(Path, "is_file", return_value=True),
        patch.object(video.np, "load", return_value=nullcontext(payload)),
    ):
        return video.Replay(Path("."), cfg, 0, {"synthetic": row})


class VideoTest(unittest.TestCase):
    def test_replay(self):
        cfg, payload, row = fixture()
        e = replay(cfg, payload, row)
        self.assertTrue(e.result["full"])
        self.assertEqual(e.result["steps"], len(e.track) - row["eval_from"])
        self.assertGreater(e.poster(), row["eval_from"])
        self.assertTrue(set(e.search).issubset(e.sequence(10, 2) + 1))
        self.assertEqual(set(e.feedback.interesting), {"open", "loss", "search2", "regrasp"})
        m = e.feedback.interesting
        fall = e.feedback.attempts[0]["fall_tick"] - 1
        self.assertLess(m["open"], fall)
        self.assertLess(fall, m["loss"])
        self.assertTrue({m["open"], fall, m["loss"]}.issubset(e.sequence(10, 2)))
        self.assertTrue(np.all(np.diff(e.sequence(10, 2)) > 0))
        notes = {}
        for event, tick in e.feedback.interesting.items():
            notes[event] = e.feedback.label(e.stage(tick), tick)
            self.assertEqual(video.compose(CameraStub(), e, tick, 2, 1, 1).size, (1600, 900))
        self.assertEqual(notes["open"][1], "Принудительное раскрытие")
        self.assertEqual(notes["loss"][3], "Падение подтверждено")
        self.assertEqual(notes["search2"][3], "Повторный поиск")
        self.assertEqual(notes["regrasp"][3], "Повторный захват подтверждён")
        with patch.object(video, "digest", return_value="placeholder"):
            info = e.info()
        self.assertEqual(info["search_ticks"], 402)
        self.assertEqual(info["feedback"]["eval_from"], row["eval_from"])
        self.assertEqual(len(info["observation_sha256"]), 2)

    def test_each_scan_digest(self):
        e = replay(*fixture())
        e.verify_observations(CameraStub())
        e.track[e.search[-1] - 1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "Поиск 2"):
            e.verify_observations(CameraStub())

    def test_no_fabricated_drop(self):
        cfg, data, row = fixture()
        row["provoked_loss"] = False
        with self.assertRaisesRegex(ValueError, "падения"):
            replay(cfg, data, row)
        cfg, data, row = fixture()
        data["commands"] = data["issued"]
        with self.assertRaisesRegex(ValueError, "раскрытие"):
            replay(cfg, data, row)

    def test_empty_search(self):
        cfg, data, row = fixture()
        for name in ("track", "issued", "commands"):
            data[name] = data[name][:201]
        data["ends"] = data["ends"][:1]
        data["observations"] = data["observations"][:9]
        row.update(
            scans=1,
            decisions=row["decisions"][:1],
            events=row["events"][:1],
            intervention=[],
            total_steps=201,
            returned=False,
            recovered=False,
            outcome="no_search",
            eval_from=201,
        )
        row["decisions"][0]["reason"] = "no_search"
        cfg["args"]["slip"] = False
        e = replay(cfg, data, row)
        e.verify_observations(CameraStub())
        self.assertEqual(e.result["outcome"], "no_search")
        self.assertEqual(e.feedback.interesting, {})

    def test_success_without_stress(self):
        cfg, data, row = fixture()
        cfg["args"]["slip"] = False
        begin = row["eval_from"] - 201
        row["events"] = [
            dict(phase=e["phase"], begin=e["begin"] - begin, end=e["end"] - begin)
            for e in row["events"]
            if e["begin"] >= begin
        ]
        row.update(
            scans=1,
            decisions=row["decisions"][-1:],
            intervention=[],
            total_steps=row["total_steps"] - begin,
            recovered=False,
            eval_from=201,
        )
        row["decisions"][0]["trial"] = 0
        for name in ("track", "issued", "commands"):
            data[name] = data[name][begin:]
        data["ends"] = data["ends"][data["ends"] > begin] - begin
        data["observations"] = data["observations"][9:] - begin
        e = replay(cfg, data, row)
        e.verify_observations(CameraStub())
        self.assertTrue(e.result["full"])
        self.assertFalse(e.feedback.stress)
        self.assertEqual(e.feedback.interesting, {})

    def test_no_floor_contact(self):
        cfg, data, row = fixture()
        begin, end = row["intervention"][0]
        data["track"][begin:end, 8] = data["track"][begin, 8]
        row["provoked_loss"] = False
        e = replay(cfg, data, row)
        self.assertNotIn("loss", e.feedback.interesting)
        self.assertEqual(e.feedback.label(e.stage(end - 1), end - 1)[3], "Контакт потерян")

    def test_schema(self):
        with patch.object(Path, "is_file", return_value=True), patch.object(video, "read") as info:
            info.return_value = {"schema": "simv4-flow-1"}
            self.assertEqual(video.controller_name("learned", "mock"), "SmolVLA · Flow")
            self.assertEqual(video.controller_name("feedback", "mock"), "SmolVLA · Flow")
            info.return_value = {}
            self.assertEqual(video.controller_name("learned", "mock"), "SmolVLA · KeyPolicy")
            self.assertEqual(video.controller_name("smooth", "mock"), "Эксперт")


if __name__ == "__main__":
    unittest.main()
