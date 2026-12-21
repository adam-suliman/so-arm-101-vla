"""100 полноценных шагов и проверка сохранения, без управления приводами."""

import time
import ctypes as ct
import os
import sys
import platform
import argparse
import threading
import importlib.metadata
import psutil
import numpy as np
import torch
from rabbit_v3_runtime import (
    ROOT,
    BASE_HASH,
    EXP,
    OUT,
    DEST,
    DATA,
    REV,
    VLM,
    STATE,
    WRIST,
    TASK,
    SPLIT,
    N,
    load,
    autocast,
    write,
    digest,
    save_bundle,
)
from rabbit_v3_engine import Engine, inputs, B
from lerobot.datasets.lerobot_dataset import LeRobotDataset


class Monitor:
    def __init__(self):
        lib = self.lib = ct.WinDLL(
            str(os.path.join(os.environ["SystemRoot"], "System32", "nvml.dll"))
        )
        self.handle = ct.c_void_p()
        assert lib.nvmlInit_v2() == 0
        assert lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)) == 0
        self.proc = psutil.Process()
        self.samples = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        u = (ct.c_uint * 2)()
        w = ct.c_uint()
        temp = ct.c_uint()
        while not self.done.is_set():
            if self.lib.nvmlDeviceGetUtilizationRates(self.handle, ct.byref(u)) == 0:
                self.lib.nvmlDeviceGetPowerUsage(self.handle, ct.byref(w))
                self.lib.nvmlDeviceGetTemperature(self.handle, 0, ct.byref(temp))
                self.samples.append(
                    (
                        time.perf_counter(),
                        u[0],
                        w.value / 1000,
                        temp.value,
                        self.proc.memory_info().rss / 2**20,
                    )
                )
            self.done.wait(0.20)

    def report(self, start, end):
        v = np.array([s for s in self.samples if start <= s[0] <= end])
        if not len(v):
            raise RuntimeError("NVML unavailable")
        return dict(
            samples=len(v),
            gpu_mean=float(v[:, 1].mean()),
            gpu_max=float(v[:, 1].max()),
            gpu_p10=float(np.percentile(v[:, 1], 10)),
            watts_mean=float(v[:, 2].mean()),
            temp_max=float(v[:, 3].max()),
            rss_mib=float(v[:, 4].max()),
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )

    def close(self):
        self.done.set()
        self.thread.join()
        self.lib.nvmlShutdown()


def config(mode, total):
    return dict(
        mode=mode,
        steps=total,
        seed=42,
        source="lerobot/smolvla_base",
        base_revision=REV,
        base_sha256=BASE_HASH,
        vlm_revision=VLM,
        batch_size=B,
        accumulation=1,
        train_episodes=85,
        validation_episodes=20,
        test_episodes=19,
        train_frames=N,
        split_sha256=digest(DEST / SPLIT),
        stats_sha256=DATA["stats_sha256"],
        camera=WRIST,
        state=STATE,
        task=TASK,
        fps=30,
        chunk=50,
        image_size=[512, 512],
        photometric_augmentation=False,
        train_expert_only=True,
        train_state_proj=True,
        precision="bf16 autocast",
        optimizer="AdamW fused",
        weight_decay=1e-10,
        betas=[0.9, 0.95],
        eps=1e-8,
        grad_clip=10,
        warmup=300,
        lr=1e-4,
        lr_end=2.5e-6,
        decay="LeRobot cosine",
        executable=str(os.path.relpath(sys.executable, ROOT)),
        argv=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        gpu=torch.cuda.get_device_name(),
        gpu_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
        ram_mib=psutil.virtual_memory().total / 2**20,
        packages={
            k: importlib.metadata.version(k)
            for k in [
                "torch",
                "torchvision",
                "transformers",
                "lerobot",
                "datasets",
                "av",
                "pyarrow",
            ]
        },
        cuda=torch.version.cuda,
        script_hashes={
            p.name: digest(p) for p in sorted((ROOT / "scripts").glob("*rabbit_v3*.py"))
        },
    )


@torch.inference_mode()
def reload_probe(path):
    p, pre, post = load(path)
    p.eval()
    ds = LeRobotDataset(
        DATA["dataset_id"],
        root=DEST.resolve(),
        episodes=DATA["validation_episode_indices"],
        video_backend="pyav",
    )
    frame = ds[99]
    obs = {STATE: frame[STATE][None], WRIST: frame[WRIST][None], "task": [TASK]}
    timings = []
    for i in range(4):
        p.reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with autocast():
            pred = post(p.predict_action_chunk(pre(obs)))
        torch.cuda.synchronize()
        timings.append(1000 * (time.perf_counter() - t))
        assert pred.shape == (1, 50, 6) and torch.isfinite(pred).all()
    return dict(
        inference_ms=timings,
        median_warm_ms=float(np.median(timings[1:])),
        first=pred[0, 0].tolist(),
    )


def pilot(mode):
    monitor = Monitor()
    torch.manual_seed(42)
    started = time.perf_counter()
    rec = config(mode, 10000)
    bundle = load()
    data = inputs(bundle)
    engine = Engine(bundle, data, mode, 10000)
    rec["parameters"] = sum(v.numel() for v in engine.params)
    rec["parity"] = engine.parity(bundle[1])
    print("warmup", mode, flush=True)
    engine.start()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
    values = []
    events[0].record()
    for i in range(100):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        values.append(engine.step(i))
        events[i + 1].record()
    torch.cuda.synchronize()
    end = time.perf_counter()
    engine.check(100)
    vals = torch.stack(values).cpu().numpy()
    assert np.isfinite(vals).all()
    times = [e.elapsed_time(n) for e, n in zip(events, events[1:])][10:]
    rec.update(
        steps_done=100,
        ms_per_step=(end - start) * 1000 / 90,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        examples_per_sec=90 * B / (end - start),
        loss_first=float(vals[0, 0]),
        loss_last=float(vals[-1, 0]),
        loss_avg_last10=float(vals[-10:, 0].mean()),
        perf=monitor.report(start, end),
    )
    print("measured", rec["ms_per_step"], rec["perf"], rec["loss_last"], flush=True)
    dir = OUT / "pilot" / mode
    checkpoint = dir / "pretrained_model"
    if checkpoint.exists():
        checkpoint = dir / f"repeat-{time.time_ns()}" / "pretrained_model"
    save_bundle(bundle, checkpoint, rec)
    rec["checkpoint"] = checkpoint.as_posix()
    rec["probe"] = reload_probe(checkpoint)
    rec["overall"] = monitor.report(started, time.perf_counter())
    rec["overall_sec"] = time.perf_counter() - started
    monitor.close()
    write(EXP / f"pilot-{mode}.json", rec)
    print("Pilot complete", mode, rec["probe"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["eager", "graph", "graph-sdpa"])
    pilot(parser.parse_args().mode)
