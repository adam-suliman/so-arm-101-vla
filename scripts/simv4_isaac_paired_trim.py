"""Отдельный парный запуск с возвратом свободных буферов собственного процесса Kit.

Рендер, сцены, планировщик, прогноз, физика и монитор бюджета взяты из paired.
Временные параметры аллокатора живут только внутри процесса съёмки.
"""

from __future__ import annotations

import ctypes as ct
import gc
import os
from pathlib import Path
import sys
import time

import simv4_isaac_paired as paired
import simv4_isaac_compact as compact
from simv4_isaac_contract import file_sha, read
from simv4_isaac_compact import insist

SELF = Path(__file__).resolve()
ROOT = compact.ROOT
TBB = compact.SIM / "extscache/omni.usd.libs-1.0.1+69cbf6ad.wx64.r.cp311/bin/tbbmalloc.dll"
EXPECTED = "f80fa85f8aae734b203ada7cd5349bfbb38077e708c20d829b8c53455cf078de"
MEMORY_PROFILE = "tbb2020.3-soft512-lfh-v1"
RENDER_PROFILE = compact.PROFILE
MIB = 2**20
SOFT_LIMIT = 512 * MIB


class Counters(ct.Structure):
    _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32), ("values", ct.c_size_t * 9)]


def private_bytes():
    k = ct.windll.kernel32
    f = k.K32GetProcessMemoryInfo
    k.GetCurrentProcess.restype = ct.c_void_p
    f.argtypes = [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32]
    f.restype = ct.c_int
    data = Counters()
    data.cb = ct.sizeof(data)
    insist(f(k.GetCurrentProcess(), ct.byref(data), data.cb), "Не удалось измерить private commit")
    return int(data.values[-1])


def release_lfh():
    # WinNT.h, HeapOptimizeResources = 3, HEAP_OPTIMIZE_RESOURCES_INFORMATION {version=1, flags=0}.
    f = ct.windll.kernel32.HeapSetInformation
    f.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_size_t]
    f.restype = ct.c_int
    info = (ct.c_uint32 * 2)(1, 0)
    return bool(f(None, 3, ct.byref(info), ct.sizeof(info)))


def loaded_tbb():
    # Работаем только с уже загруженным аллокатором ровно этой сборки USD.
    k = ct.windll.kernel32
    k.GetModuleHandleW.argtypes = [ct.c_wchar_p]
    k.GetModuleHandleW.restype = ct.c_void_p
    mod = k.GetModuleHandleW(TBB.name)
    insist(mod, "USD не загрузил TBB")
    path = ct.create_unicode_buffer(32768)
    k.GetModuleFileNameW.argtypes = [ct.c_void_p, ct.c_wchar_p, ct.c_uint32]
    k.GetModuleFileNameW.restype = ct.c_uint32
    insist(
        k.GetModuleFileNameW(mod, path, len(path))
        and Path(path.value).resolve() == TBB.resolve()
        and file_sha(TBB) == EXPECTED,
        "Неизвестная версия аллокатора TBB",
    )
    dll = ct.CDLL(str(TBB), handle=mod)
    malloc = dll.scalable_malloc
    malloc.argtypes = [ct.c_size_t]
    malloc.restype = ct.c_void_p
    free = dll.scalable_free
    free.argtypes = [ct.c_void_p]
    free.restype = None
    obj = malloc(8)
    insist(obj, "Не инициализирован TBB")
    free(obj)
    mode = dll.scalable_allocation_mode
    mode.argtypes = [ct.c_int, ct.c_ssize_t]
    mode.restype = ct.c_int
    # TBBMALLOC_SET_SOFT_HEAP_LIMIT. При превышении лимита разрешены новые выделения.
    insist(mode(1, SOFT_LIMIT) == 0, "Не применён режим аллокатора")
    clean = dll.scalable_allocation_command
    clean.argtypes = [ct.c_int, ct.c_void_p]
    clean.restype = ct.c_int
    return clean


class TrimStage(compact.Stage):
    def __init__(self, app, directory):
        self.ledger = directory / "allocator.json"
        self.hist = []
        self.prune = loaded_tbb()
        self.clean("gpu_foundation")
        super().__init__(app, directory)

    def clean(self, phase):
        start = time.monotonic()
        a = private_bytes()
        gc.collect()
        b = private_bytes()
        # TBBMALLOC_CLEAN_ALL_BUFFERS, OK=0 и NO_EFFECT=4 по scalable_allocator.h v2020.3.
        flag = self.prune(0, None)
        insist(flag in (0, 4), "Неизвестный ответ TBB")
        c = private_bytes()
        lfh = release_lfh()
        d = private_bytes()
        self.hist.append(
            dict(
                phase=phase,
                private=[a, b, c, d],
                tbb_result=flag,
                heap_optimized=lfh,
                ms=round((time.monotonic() - start) * 1000, 2),
            )
        )
        compact.save(
            self.ledger,
            dict(profile=MEMORY_PROFILE, tbb=EXPECTED, soft_bytes=SOFT_LIMIT, events=self.hist),
        )
        print(
            "ALLOCATOR",
            phase,
            "before/after MiB",
            a // MIB,
            d // MIB,
            "delta",
            round((a - d) / MIB, 2),
            flush=True,
        )

    def create_texture(self):
        self.clean("materials")
        super().create_texture()
        self.clean("texture")

    def tick(self):
        start = time.monotonic()
        super().tick()
        if time.monotonic() - start > 0.30 and len(self.hist) < 12:
            self.clean("slow_update")

    def image(self, hold):
        first = not getattr(self, "has_rgb", False)
        result = super().image(hold)
        if first:
            self.has_rgb = True
            self.clean("first_rgb")
        return result


def trace(rgb):
    path = rgb / "allocator.json"
    log = read(path)
    insist(
        log["profile"] == MEMORY_PROFILE
        and log["tbb"] == EXPECTED
        and log["soft_bytes"] == SOFT_LIMIT
        and "first_rgb" in [r["phase"] for r in log["events"]],
        "Не подтверждён профиль памяти",
    )
    return dict(profile=MEMORY_PROFILE, renderer=RENDER_PROFILE, trace_sha256=file_sha(path))


def activate_eval():
    import simv4_isaac_paired_eval as pair

    if "isaac_paired_trim" in pair.SCRIPTS:
        return pair
    pair.SCRIPTS = (*pair.SCRIPTS, "isaac_paired_trim")
    original = pair.render_record
    verify = pair.verify

    def record(home, rgb, raw, sub, create=False):
        return dict(original(home, rgb, raw, sub, create), allocator=trace(rgb))

    def proof(home, raw, sub):
        return dict(verify(home, raw, sub), allocator=read(home / "render.json")["allocator"])

    pair.render_record = record
    pair.verify = proof
    return pair


def main():
    insist(file_sha(TBB) == EXPECTED, "Профиль доступен только для локальной сборки TBB 2020.3")
    if sys.argv[1:] == ["--inspect"]:
        print(MEMORY_PROFILE, TBB.relative_to(ROOT), EXPECTED, "own_private_bytes", private_bytes())
        return
    # Обе точки входа ведут сюда и в дочерних процессах. Другие модули на диске не меняются.
    paired.SELF = compact.SELF = SELF
    compact.PROFILE = RENDER_PROFILE + "+" + MEMORY_PROFILE
    if os.environ.get(compact.WORKER):
        compact.Stage = TrimStage
        return compact.main()
    regular_step = paired.step

    def stage(a, mode):
        if mode == "render":
            # Импортировать NumPy/SciPy только после выхода Kit с RTX.
            previous = compact.launch

            def run(*args, **kwargs):
                previous(*args, **kwargs)
                activate_eval()

            compact.launch = run
            try:
                regular_step(a, mode)
            finally:
                compact.launch = previous
        else:
            activate_eval()
            regular_step(a, mode)

    paired.step = stage
    paired.main()


if __name__ == "__main__":
    main()
