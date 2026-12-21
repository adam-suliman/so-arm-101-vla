"""Проверка аргументов профиля RTX и сравнения снимков в памяти, без Kit и GPU."""

import io
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_isaac_archive import guard

guard()
import numpy as np
import simv4_isaac_capped_noaf as n


class TestOptions(unittest.TestCase):
    def test_only_one_new_option(self):
        # Синтетические пути и настройки, без чтения ранее снятых кадров.
        a = n.c.BASE / "future-rgb"
        expected = [
            "reference",
            "--/app/settings/persistent=false",
            "--log=" + n.REF.as_posix() + "/engine.log",
        ]
        actual = ["probe", expected[1], "--log=" + a.as_posix() + "/engine.log", n.OPTION]
        with patch.object(n, "read", return_value=expected):
            n.check_cli(actual, a)
            for other in [
                actual[:-1],
                actual + ["--/app/settings/persistent=true"],
                actual + [n.OPTION],
                actual + ["--/renderer/debug/aftermath/enabled=true"],
            ]:
                self.assertRaises(ValueError, n.check_cli, other, a)

    def test_log(self):
        log = Mock()
        log.read_text.return_value = "NVIDIA Aftermath Status: disabled\n"
        self.assertEqual(n.status(log), ["disabled"])
        for line in (
            "NVIDIA Aftermath Status: auto-enabled",
            "NVIDIA Aftermath Status: disabled\nEnabled NVIDIA Aftermath Version: 2024.1",
            "no details",
        ):
            log.read_text.return_value = line
            self.assertRaises(ValueError, n.status, log)

    def test_first_rgb(self):
        target = MagicMock()
        stage = object.__new__(n.Stage)
        stage.d = target
        frame = np.zeros((480, 640, 3), np.uint8)
        ref = dict(rgb_sha256=n.c.digest(frame), format="RGBA8_UNORM")
        carb = ModuleType("carb")
        carb.settings = ModuleType("carb.settings")
        api = {n.PARAM: False, "/app/settings/persistent": False, "/rtx/post/aa/op": 0}
        carb.settings.get_settings = lambda: api
        with (
            patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}),
            patch.object(n, "read", return_value=[]),
            patch.object(n, "check_cli"),
            patch.object(n, "reference", return_value=ref),
            patch.object(n, "save") as save,
            patch.object(n.f.SingleStage, "image", return_value=(frame, ref["format"])),
            patch("builtins.print"),
        ):
            stage.image(24)
            self.assertTrue(save.call_args.args[1]["identical"])
            api["/app/settings/persistent"] = True
            self.assertRaises(ValueError, stage.image, 24)
            api["/app/settings/persistent"] = False
            api[n.PARAM] = True
            self.assertRaises(ValueError, stage.image, 24)
            api[n.PARAM] = False
            frame[0, 0, 0] = 1
            data = io.BytesIO()
            target.__truediv__.return_value.open.return_value.__enter__.return_value = data
            self.assertRaises(ValueError, stage.image, 24)
            self.assertFalse(save.call_args.args[1]["identical"])
            data.seek(0)
            with np.load(data, allow_pickle=False) as archived:
                np.testing.assert_array_equal(archived["rgb"][0], frame)
        guard()


if __name__ == "__main__":
    unittest.main()
