"""Read frozen non-actuating MCP files in temporary storage. No processes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from hashlib import sha256
from bench_cap.contract import proposed, digest
from bench_cap.plan_receipts import verify_closed


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.jpg = b"test image for identity"
        self.fields = dict(
            phase="search",
            observation="123",
            allowed=["scan", "skill"],
            views=[dict(id=5)],
            skill=dict(action="scan", view=5),
        )
        self.args = dict(
            observation="123", action="skill", view=-1, reason="look at paper", overlap="unknown"
        )
        self.steps = [dict(state=self.fields, requested=self.args, action="scan", view=5)]
        packet = dict(self.fields, sent=1.0, _images=1)
        proof = dict(
            index=1, observation="123", state=digest(packet), images=[sha256(self.jpg).hexdigest()]
        )
        self.put("001.req", dict(tool="cap_observe", args={}))
        self.put("001.reply", packet)
        self.put("001.proposal.json", proposed(proof, packet, "skill"))
        self.put("002.req", dict(tool="cap_step", args=self.args))
        self.put("002.reply", dict(end=True, interrupted=False))
        (self.folder / "001-0.jpg").write_bytes(self.jpg)
        (self.folder / "closed").touch()

    def put(self, name, obj):
        (self.folder / name).write_text(json.dumps(obj), encoding="utf8")

    def test_skill(self):
        verify_closed(self.folder, self.steps)

    def test_image_mismatch(self):
        (self.folder / "001-0.jpg").write_bytes(b"wrong image")
        with self.assertRaises(ValueError):
            verify_closed(self.folder, self.steps)

    def test_crossed_view(self):
        self.steps[0]["view"] = 4
        with self.assertRaises(ValueError):
            verify_closed(self.folder, self.steps)

    def test_request_mismatch(self):
        self.put("002.req", dict(tool="cap_step", args=dict(self.args, observation="different")))
        with self.assertRaises(ValueError):
            verify_closed(self.folder, self.steps)

    def test_interrupted(self):
        self.put("002.reply", dict(end=True, interrupted=True))
        with self.assertRaises(ValueError):
            verify_closed(self.folder, self.steps)

    def test_unfinished(self):
        (self.folder / "closed").unlink()
        with self.assertRaises(ValueError):
            verify_closed(self.folder, self.steps)
