"""Отдельный вариант capped без сбора дампов Nsight Aftermath самим Kit.

Меняется ровно один ключ в аргументах этого дочернего процесса Kit.
Никаких операций с реестром Windows, профилем драйвера или пользовательскими настройками.
"""

from __future__ import annotations

import re
from pathlib import Path

import simv4_isaac_capped as base
from simv4_isaac_compact import insist, read, save, file_sha

c = base.c
f = base.f
SELF = Path(__file__).resolve()
PARAM = "/renderer/debug/aftermath/enabled"
OPTION = "--" + PARAM + "=false"
REF = c.BASE / "frame-probe1"
REFERENCE = "295da90a804bc2b9796c9ada34f37225b90ff17cbfab4a18dfbce33878a00c4e"
PROFILE = base.PROFILE + "+kit-aftermath-off-v1"
AUDIT = base.safety_audit
PATTERN = r"NVIDIA Aftermath Status:\s*([^\r\n]+)"


def reference():
    result = read(REF / "result.json")
    insist(
        file_sha(REF / "result.json") == REFERENCE
        and result["frame"] == "rtx_dev-000000"
        and result["job_sha256"] == file_sha(REF / "job.json")
        and result["file_sha256"] == file_sha(REF / "wrist.npz"),
        "Отсутствует исходный проверочный снимок RTX",
    )
    return result


def normalize(options, folder):
    # Путь самого исполняемого файла и каталоги сохранения зависят от названия запуска.
    return [
        arg.replace(str(folder), "<run>").replace(folder.as_posix(), "<run>") for arg in options[1:]
    ]


def check_cli(opts, d):
    expected = normalize(read(REF / "kit_options.json"), REF)
    actual = normalize(opts, d)
    insist(
        actual.count(OPTION) == 1
        and "--/app/settings/persistent=false" in actual
        and [arg for arg in actual if arg != OPTION] == expected,
        "Изменены аргументы запуска Kit",
    )


def status(log):
    text = log.read_text("utf8", errors="replace")
    flags = re.findall(PATTERN, text)
    insist(
        flags
        and all("disabled" in flag.lower() for flag in flags)
        and "Enabled NVIDIA Aftermath Version:" not in text,
        "Kit не подтвердил отключение диагностики",
    )
    return flags


class Stage(f.SingleStage):
    def image(self, hold):
        import carb.settings

        request = carb.settings.get_settings()
        insist(
            request.get(PARAM) is False and request.get("/app/settings/persistent") is False,
            "Не подтверждены параметры непостоянного профиля",
        )
        first = not getattr(self, "has_rgb", False)
        if first:
            check_cli(read(self.d / "kit_options.json"), self.d)
        rgb, fmt = super().image(hold)
        if first:
            ref = reference()
            sha = c.digest(rgb)
            result = dict(
                sha256=sha,
                reference=ref["rgb_sha256"],
                identical=sha == ref["rgb_sha256"],
                format=fmt,
                op_at_capture=request.get("/rtx/post/aa/op"),
                aftermath=request.get(PARAM),
                persistent=request.get("/app/settings/persistent"),
            )
            save(self.d / "first-comparison.json", result)
            print("AFTERMATH_FIRST", result, flush=True)
            if not result["identical"] or fmt != ref["format"]:
                import numpy as np

                with (self.d / "comparison.npz").open("xb") as file:
                    np.savez(file, rgb=rgb[None])
                raise ValueError("Первый снимок отличается от одиночного пилота, нужен разбор")
        return rgb, fmt


def audit(d):
    import numpy as np

    checks = AUDIT(d)
    ref = reference()
    check_cli(read(d / "kit_options.json"), d)
    observed = read(d / "settings.json")["observed"]
    flags = status(d / "engine.log")
    info = read(d / "first-comparison.json")
    first = read(d / "result.json")["episodes"][0]
    insist(
        observed[PARAM] is False
        and info["aftermath"] is False
        and info["persistent"] is False
        and first["id"] == ref["frame"]
        and first["formats"][0] == info["format"] == ref["format"]
        and info["identical"]
        and first["frame_sha256"][0] == info["sha256"] == ref["rgb_sha256"],
        "Профиль или снимок расходятся с эталоном",
    )
    with np.load(d / (first["id"] + "-frames.npz"), allow_pickle=False) as stream:
        insist(
            c.digest(stream["q_rad"][:1]) == ref["q_sha256"]
            and c.digest(stream["rgb"][:1]) == ref["rgb_sha256"],
            "Не воспроизводится исходный вид",
        )
    return dict(
        checks,
        kit_diagnostics=dict(
            flags=flags,
            probe_result_sha256=REFERENCE,
            first_rgb=info,
            first_comparison_sha256=file_sha(d / "first-comparison.json"),
        ),
    )


def setup():
    ref = reference()
    base.SELF = SELF
    base.PROFILE = PROFILE
    base.SCRIPT_NAMES = (*base.SCRIPT_NAMES, "isaac_capped_noaf")
    base.safety_audit = audit
    f.SingleStage = Stage
    c.SERIAL = {**c.SERIAL, PARAM: False}
    base.settings()
    check_cli(c.renderer_options(REF, True), REF)
    return ref


if __name__ == "__main__":
    setup()
    base.main()
