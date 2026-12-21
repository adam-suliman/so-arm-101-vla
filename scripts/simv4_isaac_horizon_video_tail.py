"""Досъёмка sx1hold малыми блоками с сохранением первых пяти подтверждённых блоков."""

from __future__ import annotations

from pathlib import Path
import sys

import simv4_isaac_horizon_video as hz
from simv4_isaac_compact import read, file_sha, insist

v = hz.clip
SELF = Path(__file__).resolve()
OLD = hz.HOME / "sx1hold-clip"
FIXED = {
    "source": "67c70f65da391b0cf64f102685169be9850f93d5d5b7b2534f272c412652aa6b",
    "wrist-000": "367394f71fd7b6b953a78de76ad4e059e2afddde75b5dc9711dd0a66c55ed239",
    "overview-000": "e8d46c21ea31e1242fcd78f6964ce6587c54ffacbd3cc29f628a401e2bee4ad6",
    "wrist-132": "88339f176c386143ddf86a6ab4ac565c453a47274384cfa0198840cf8c6b5ce7",
    "overview-132": "35b080b7a78eb5b8ac7c016a4a7ccf30f95119076f54107610adbec8ef9dc847",
    "wrist-264": "5a87ed6e16231421aa9c537e158cb54c78027e0764f15892b4413b593b3c83a6",
}
PREFIX = (
    (0, "wrist", 132),
    (0, "overview", 132),
    (132, "wrist", 132),
    (132, "overview", 132),
    (264, "wrist", 132),
)
TAIL = tuple(
    sorted(
        (i, view, min(length, hz.FRAMES - i))
        for view, first, length in (("overview", 264, 60), ("wrist", 396, 57))
        for i in range(first, hz.FRAMES, length)
    )
)
ALL = PREFIX + TAIL
_block = v.block
_preflight = v.base.preflight


def source():
    old = hz.source()
    for name, sha in FIXED.items():
        insist(file_sha(OLD / (name + ".json")) == sha, "Подмена начального блока " + name)
    insist(read(OLD / "source.json") == old, "Первый рендер имел другие условия")
    insist(len(TAIL) == 14 and all(48 <= n <= 64 for _, _, n in TAIL), "Неправильный размер блока")
    for view in v.CAMERAS:
        insist(
            [i for start, camera, n in ALL if view == camera for i in range(start, start + n)]
            == list(range(hz.FRAMES)),
            "Пропуск или повтор состояния",
        )
    return dict(
        old,
        original_files=FIXED,
        script_tail_sha256=file_sha(SELF),
        block_starts=sorted({start for start, _, _ in ALL}),
        layout=[list(t) for t in ALL],
    )


def block(meta, start, camera, count):
    chunk = start, camera, count
    if chunk in TAIL:
        return _block(meta, *chunk)
    insist(chunk in PREFIX, "Сторонний блок")
    key = v.label(start, camera)
    item = read(OLD / (key + ".json"))
    d = v.c.folder(hz.HOME, item["folder"])
    insist(d.name == f"sx1hold-clip-{key}-r00", "Неверный исходный каталог")
    job = hz.request(read(OLD / "source.json"), d, *chunk)
    insist(v.proof(d, job) == item, "Нарушение проверенной части")
    return d, item


def preflight():
    # Бывает временное уменьшение доступного commit на 200 МиБ.
    # Три независимые серии проверок до запуска. Порог каждой не меняется.
    for i in range(3):
        try:
            return _preflight()
        except RuntimeError as err:
            if i == 2 or "Недостаточно стабильного commit" not in str(err):
                raise
            print("NO_KIT_STARTED", i + 1, flush=True)


def configure(render=False):
    hz.configure()
    v.SELF = SELF
    v.RUN = "sx1hold-clip-tail"
    v.OUT = hz.HOME / v.RUN
    v.chunks = lambda: TAIL if render else ALL
    v.source = source
    v.block = block
    v.base.preflight = preflight


def main():
    if sys.argv[1:2] == ["encode"]:
        import simv4_isaac_horizon_video_encode as enc

        enc.configure()
        configure()
        sys.argv.pop(1)
        enc.encode.main()
        enc.input_archive()
    else:
        configure(sys.argv[1:2] == ["render"])
        v.main()


if __name__ == "__main__":
    main()
