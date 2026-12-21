"""Stream the SO-101 wrist camera to a local Rerun viewer."""

import argparse
import json

import rerun as rr
import rerun.blueprint as rrb
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

from rerun_local import local_rerun_viewer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=json.loads, help="OpenCV camera configuration")
    settings = parser.parse_args().camera
    settings.pop("type")
    camera = OpenCVCamera(OpenCVCameraConfig(**settings))
    image_path = "observation/images/wrist"
    port = 9877

    camera.connect()
    try:
        rr.init("so101_wrist")
        with local_rerun_viewer(port) as viewer:
            rr.connect_grpc(
                f"rerun+http://127.0.0.1:{port}/proxy",
                default_blueprint=rrb.Blueprint(
                    rrb.Spatial2DView(name="Wrist camera", origin=image_path)
                ),
            )
            frame = camera.async_read(timeout_ms=2000)
            rr.log(image_path, rr.Image(frame).compress(jpeg_quality=85))
            height, width, _ = frame.shape
            print(
                f"Wrist camera: {width}x{height}. Close Rerun or press Ctrl+C to stop.", flush=True
            )
            while viewer.poll() is None:
                frame = camera.async_read(timeout_ms=2000)
                rr.log(image_path, rr.Image(frame).compress(jpeg_quality=85))
    finally:
        camera.disconnect()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
