import json
from pathlib import Path
import unittest

from src.rabbit_search import Detection, Search, raster


CONFIG = json.loads(Path("configs/rabbit_search.json").read_text(encoding="utf-8"))
HIT = Detection("flora_rabbit", 0.91, (242, 168, 398, 312))


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.search = Search(CONFIG, [(0, 0), (1, 1)], 0)
        self.search.settled(0, 10)

    def feed(self, t, *hits):
        return self.search.observe(t + 10, t, t, hits, image_size=(640, 480), pose_ok=True)

    def test_coverage(self):
        plan = raster((300, 420), (100, 120), 0.25)
        self.assertEqual(plan, raster((300, 420), (100, 120), 0.25))
        self.assertEqual(len(plan), 20)
        self.assertEqual(plan[:2], [(50, 60), (50, 135)])
        self.assertEqual(plan[4][1], plan[5][1])
        for x in range(0, 301, 2):
            for y in range(0, 421, 2):
                self.assertTrue(any(abs(x - a) <= 50 and abs(y - b) <= 60 for a, b in plan))
        self.assertEqual(raster((30, 40), (50, 50), 0), [(15, 20)])
        for bad in (None, (0, 10), (10, float("nan"))):
            with self.assertRaises(ValueError):
                raster((300, 420), bad, 0.25)

    def test_confirm_and_latch(self):
        for t in (33, 66):
            self.assertEqual(self.feed(t, HIT), "VERIFY")
        self.assertEqual(self.feed(99, HIT), "HANDOFF")
        self.assertEqual(self.search.handoff_frame_ms, 99)
        self.assertEqual(self.feed(132), "HANDOFF")
        self.assertEqual(self.search.tick(65000), "HANDOFF")

    def test_bad_detections(self):
        cases = [
            (),
            (HIT, HIT),
            (Detection("other", 0.99, HIT.xyxy),),
            (Detection(HIT.label, 0.41, HIT.xyxy),),
            (Detection(HIT.label, 0.99, (0, 100, 500, 300)),),
            (Detection(HIT.label, 0.99, (300, 220, 304, 224)),),
            (Detection(HIT.label, 0.99, (20, 100, 180, 220)),),
            (Detection(HIT.label, 0.99, (float("nan"), 20, 400, 320)),),
        ]
        for hits in cases:
            with self.subTest(hits=hits):
                self.setUp()
                self.feed(33, HIT)
                self.feed(66, HIT)
                self.feed(99, *hits)
                self.assertEqual(self.feed(132, HIT), "VERIFY")

    def test_ignore_stale_repeated_skewed_and_unstable(self):
        for now, captured, state in [
            (135, 2, 2),
            (99, 66, 66),
            (99, 96, 50),
            (99, 100, 99),
            (200, 90, 90),
            (180, 165, 165),
            (99, 95, 66),
            (180, 100, 70),
        ]:
            self.setUp()
            self.feed(33, HIT)
            self.feed(66, HIT)
            self.assertEqual(
                self.search.observe(
                    now, captured, state, [HIT], image_size=(640, 480), pose_ok=True
                ),
                "VERIFY",
            )
            self.assertEqual(self.feed(now + 20, HIT), "VERIFY")
        self.setUp()
        self.feed(33, HIT)
        self.feed(66, HIT)
        self.assertEqual(self.feed(99, Detection(HIT.label, 0.9, (310, 170, 460, 300))), "VERIFY")

    def test_no_target_and_motion(self):
        for i in range(1, 9):
            self.feed(i * 33)
        for i in range(9, 12):
            self.assertEqual(self.feed(i * 33, HIT), "MOVE")
        self.assertEqual(self.search.index, 1)
        self.search.settled(1, 400)
        for i in range(8):
            self.feed(433 + i * 33)
        self.assertEqual((self.search.phase, self.search.reason), ("STOP", "not_found"))

    def test_pose_and_timeout(self):
        self.assertEqual(
            self.search.observe(33, 30, 30, [HIT], image_size=(640, 480), pose_ok=False), "STOP"
        )
        self.setUp()
        self.assertEqual(self.search.tick(60000), "STOP")
        self.setUp()
        self.assertEqual(self.search.tick(5), "STOP")

    def test_camera_error(self):
        self.assertEqual(
            self.search.observe(33, 30, 30, [HIT], image_size=(640, 640), pose_ok=True), "STOP"
        )
        self.assertEqual(self.search.reason, "camera_mismatch")
        self.setUp()
        self.assertEqual(self.search.tick(1010), "STOP")
        self.assertEqual(self.search.reason, "station_timeout")

    def test_confirmation_cannot_cross_stations(self):
        for i in range(1, 7):
            self.feed(i * 33)
        self.feed(231, HIT)
        self.assertEqual(self.feed(264, HIT), "MOVE")
        self.search.settled(1, 300)
        self.assertEqual(self.feed(330, HIT), "VERIFY")
        self.assertEqual(self.feed(363, HIT), "VERIFY")
        self.assertEqual(self.feed(396, HIT), "HANDOFF")

    def test_complete_route(self):
        scan = CONFIG["scan"]
        cell = json.loads(Path(scan["mat_reference"]).read_text(encoding="utf-8"))
        route = raster([d * 1000 for d in cell["mat_size_xy_m"]], (100, 120), scan["overlap"])
        for found in (False, True):
            self.search = Search(CONFIG, route, 0)
            for i in range(len(route)):
                self.assertEqual((self.search.phase, self.search.index), ("MOVE", i))
                self.search.settled(i, 1000 * (1 + i))
                for k in range(1, 9):
                    hits = [HIT] if found and i == len(route) - 1 and k > 5 else []
                    self.feed(1000 * (1 + i) + 33 * k, *hits)
            self.assertEqual(self.search.phase, "HANDOFF" if found else "STOP")
            self.assertEqual(self.search.reason, "" if found else "not_found")


if __name__ == "__main__":
    unittest.main()
