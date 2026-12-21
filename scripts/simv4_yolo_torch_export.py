"""CPU-only TorchScript conversion, identical single-class head as simv4_yolo_export.py."""

from simv4_yolo_export import ROOT, EXP, OUT, sha
import json
import os
import ctypes


def main():
    import psutil

    dest = EXP / "rabbit-yolo26s.torchscript"
    info = EXP / "torchscript.json"
    if info.exists() or dest.exists():
        raise FileExistsError("A released TorchScript model already exists")
    if os.name == "nt":
        memory = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise OSError("GlobalMemoryStatusEx")
        if (memory[4] >> 20) <= 5100 or (memory[2] >> 20) < 2200:
            raise RuntimeError("Need free commit >5100 MiB, RAM >=2200 MiB")
    process = psutil.Process()

    def report(label):
        info = process.memory_info()
        print(
            label,
            "current",
            getattr(info, "private", info.rss) >> 20,
            "peak",
            getattr(info, "peak_pagefile", info.rss) >> 20,
            flush=True,
        )

    import torch
    import numpy as np
    import ultralytics

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    profile = json.loads((ROOT / "models/rabbit-yolo26s-nms-v1/inference.json").read_bytes())
    desc = json.loads((EXP / "export.json").read_bytes())
    pt = ROOT / profile["weights"]
    if profile != desc["profile"] or sha(pt) != profile["sha256"]:
        raise ValueError("Native profile differs from the ONNX version")
    report("imports")
    net = ultralytics.YOLO(str(pt), verbose=False).model.cpu().float().eval()
    head = net.model[-1]
    head.end2end = False
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    head.xyxy = False
    net.fuse(verbose=False)
    if head.end2end or net.end2end or head.nc != 1:
        raise RuntimeError("Expected NMS single-class head")
    report("weights")
    with np.load(OUT / "reference.npz", allow_pickle=False) as z:
        image = np.full((1, 3, 640, 640), 114, dtype=np.float32)
        image[0, :, 80:560] = z["rgb"].transpose(2, 0, 1)
        image /= 255.0
        ref = z["native"]
    x = torch.from_numpy(image)
    with torch.no_grad():
        net(x)
        traced = torch.jit.trace(net, x, strict=False, check_trace=False)
        report("trace")
        results = []
        for batch in (1, 3):
            y = traced(x.expand(batch, -1, -1, -1).contiguous())
            if tuple(y.shape) != (batch, 5, 8400):
                raise ValueError(f"Trace batch {batch} produced {y.shape}")
            a = y.numpy()
            np.testing.assert_allclose(
                a[:, :4], np.repeat(ref[:, :4], batch, axis=0), rtol=5.0e-5, atol=0.005
            )
            np.testing.assert_allclose(
                a[:, 4], np.repeat(ref[:, 4], batch, axis=0), rtol=2.0e-5, atol=0.0001
            )
            results.append(
                dict(
                    batch=batch,
                    box_delta=float(np.max(abs(a[:, :4] - ref[:, :4]))),
                    score_delta=float(np.max(abs(a[:, 4] - ref[:, 4]))),
                )
            )
            print("REFERENCE", results[-1], flush=True)
            report("checked")
    tmp = dest.with_suffix(".torchscript.tmp")
    torch.jit.save(traced, str(tmp))
    data = dict(
        file=dest.name,
        sha256=sha(tmp),
        profile=profile,
        onnx_sha256=desc["sha256"],
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        end2end=False,
        dtype="float32",
        dims=["batch", 5, 8400],
        reference=results,
    )
    if info.exists() or dest.exists():
        raise FileExistsError("A released TorchScript model already exists")
    tmp.replace(dest)
    info.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("DONE", data["sha256"], flush=True)
    report("saved")


if __name__ == "__main__":
    main()
