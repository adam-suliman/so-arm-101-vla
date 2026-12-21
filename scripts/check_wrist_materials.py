"""Проверка архива и выбор реальных поз для оценки камеры. Оборудование не используется."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/flora-rabbit-real-v2"
DEST = ROOT / "experiments/rabbit-wrist-fit-v1"
SPLIT = (
    ROOT
    / "outputs/h200-preserved-outputs/data/training-splits/baseline/meta/train_validation_split.json"
)
CACHE = ROOT / ".cache/wrist-fit"
VIDEO = "videos/observation.images.wrist/"
FRAME = 12


def check(path):
    from scipy.spatial.transform import Rotation

    samples = pq.read_table(
        DATA / "data", columns=["episode_index", "frame_index", "action", "observation.state"]
    )
    episodes = {r["episode_index"]: r for r in pq.read_table(DATA / "meta/episodes").to_pylist()}
    cfg = json.loads((ROOT / "outputs/sim/vla-cu96h0fx/run.json").read_bytes())
    kin = dict(np.load(ROOT / "outputs/sim/vla-probe-spceqkm2/kin.npz"))
    scene = cfg["scene"]
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))["items"]
        assert archive.testzip() is None and len(manifest) == 63
        for item in manifest:
            payload = archive.read(item["file"])
            assert (
                len(payload) == item["bytes"]
                and hashlib.sha256(payload).hexdigest() == item["sha256"]
            )
        index = json.loads(archive.read("02_real_poses/frame-index.json"))
        assert index["order"] == cfg["joint_names"] and index["fps"] == 30
        for row in index["rows"]:
            source = episodes[row["episode_index"]]
            for field in samples.column_names:
                assert row[field] == samples[field][row["index"]].as_py()
            assert (
                row["video_frame_0_based"]
                == round(source[VIDEO + "from_timestamp"] * 30) + row["frame_index"]
            )
            assert row["video"] == VIDEO + "chunk-%03d/file-%03d.mp4" % (
                source[VIDEO + "chunk_index"],
                source[VIDEO + "file_index"],
            )
        usd = json.loads(archive.read("04_leisaac/usd-frames.json"))
        base = usd["prims"]["/World/Robot/base"]
        table = usd["prims"]["/World/Workcell/counter_right_main_group"]["max_world_m"][2]
        np.testing.assert_allclose(base["origin_world_m"], kin["base"][:3, 3], atol=1e-7)
        np.testing.assert_allclose(scene["robot_base_xyz_m"], base["origin_world_m"], atol=1e-7)
        np.testing.assert_allclose(
            [table, base["min_world_m"][2]], scene["table_surface_z_m"], atol=1e-7
        )
        assert len(usd["revolute_joints"]) == 6
        for i, joint in enumerate(usd["revolute_joints"]):
            assert joint["path"].endswith("/" + index["order"][i]) and joint["axis"] == "Z"
            for j in (0, 1):
                mat = np.eye(4)
                mat[:3, :3] = Rotation.from_quat(
                    np.roll(joint[f"localRot{j}_wxyz"], -1)
                ).as_matrix()
                mat[:3, 3] = joint[f"localPos{j}_m"]
                expected = kin["before"][i] if j == 0 else np.linalg.inv(kin["after"][i])
                np.testing.assert_allclose(mat, expected, atol=1e-7)
    selection = {}
    train = json.loads(SPLIT.read_bytes())["train_episode_indices"]
    CACHE.mkdir(exist_ok=True, parents=True)
    for i in (5, 31, 32, 35, 6, 33, 34, 36, 40):
        assert i in train
        meta = episodes[i]
        ix = meta["dataset_from_index"] + FRAME
        states = np.stack(samples["observation.state"].slice(ix - 6, 9).to_pylist())
        assert np.ptp(states[:, 5]) < 0.01 and samples["frame_index"][ix].as_py() == FRAME
        file = VIDEO + "chunk-%03d/file-%03d.mp4" % (
            meta[VIDEO + "chunk_index"],
            meta[VIDEO + "file_index"],
        )
        n = round(meta[VIDEO + "from_timestamp"] * 30) + FRAME
        cap = cv2.VideoCapture(str(DATA / file))
        try:
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, frame = cap.read()
            assert ok and frame.shape == (480, 640, 3)
            assert cv2.imwrite(str(CACHE / f"{i}_{FRAME}.png"), frame)
        finally:
            cap.release()
        selection[str(i)] = dict(video=file, video_index=n, frame=FRAME, state=states[6].tolist())
    return dict(
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        manifest_files=len(manifest),
        matched_rows=len(index["rows"]),
        matched_usd_joints=6,
        base_origin_m=base["origin_world_m"],
        table_m=table,
        base_bottom_m=base["min_world_m"][2],
        selected_from_baseline_train=selection,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    checked = check(parser.parse_args().archive)
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "sources.json").write_text(json.dumps(checked, indent=2) + "\n", encoding="utf8")
    print(
        checked["manifest_files"],
        "files,",
        checked["matched_rows"],
        "records,",
        checked["matched_usd_joints"],
        "joints",
    )
