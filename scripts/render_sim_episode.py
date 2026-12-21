"""Encode the actual recorded RGB sequence as a local MP4 preview."""

import argparse
from pathlib import Path

import av
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    output = args.episode.parent / "preview.mp4"
    with np.load(args.episode, allow_pickle=False) as data, av.open(str(output), "w") as container:
        frames = data["rgb"]
        stream = container.add_stream("libx264", rate=args.fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for rgb in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(output)) as check:
        decoded = sum(1 for _ in check.decode(video=0))
    if decoded != len(frames):
        raise RuntimeError(f"MP4 readback has {decoded} frames, expected {len(frames)}")
    print(f"Encoded and verified {decoded} frames: {output}")


if __name__ == "__main__":
    main()
