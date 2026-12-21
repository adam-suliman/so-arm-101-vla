"""Проверить реальные пары action/state и собрать партии для изолированной проверки привода."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_rabbit_frames import AXES, episodes, write_json

DEST = Path("experiments/rabbit-motion-v1")
CACHE = Path(".cache/rabbit-motion-v1")


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    all_rows = list(episodes())
    db, hashes, good = {}, set(), []
    for row in all_rows:
        path = row["file"]
        root = next(p for p in path.parents if p.name == row["dataset"])
        if root not in db:
            table = pq.read_table(root / "data")
            db[root] = (
                table["episode_index"].to_numpy(),
                *[
                    np.stack(table[key].to_pylist()).astype("<f4")
                    for key in ["observation.state", "action"]
                ],
            )
        indices, s, a = db[root]
        mask = indices == row["episode"]
        s, a = s[mask], a[mask]
        h = sha256(s.tobytes() + a.tobytes()).hexdigest()
        assert len(a) == row["count"] and h not in hashes
        hashes.add(h)
        if not row["excluded"]:
            meta = {
                key: row[key]
                for key in (
                    "uid",
                    "source",
                    "dataset",
                    "episode",
                    "split",
                    "outcome",
                    "video",
                    "video_start",
                )
            }
            good.append((dict(**meta, frames=len(a), motion_sha256=h), s, a))
    meta = [r for r, _, _ in good]
    sessions = {r["uid"].split(":")[0] for r in meta}
    assert all(
        len({r["split"] for r in meta if r["uid"].split(":")[0] == k}) == 1 for k in sessions
    )
    n = max(len(a) for _, _, a in good)

    def padded(a):
        return np.pad(a, ((0, n - len(a)), (0, 0)), mode="edge")

    state = np.stack([padded(s) for _, s, _ in good])
    action = np.stack([padded(a) for _, _, a in good])
    np.savez(
        CACHE / "motion.npz",
        state=state,
        action=action,
        count=[r["frames"] for r in meta],
        split=[r["split"] for r in meta],
        uid=[r["uid"] for r in meta],
    )
    print("Total", len(hashes), "used", len(good), "states", sum(len(s) for _, s, _ in good))
    write_json(
        DEST / "episodes.json",
        dict(
            schema=1,
            axes=AXES,
            fps=30,
            task=all_rows[0]["task"],
            unique=len(hashes),
            used=meta,
            excluded={r["uid"]: r["excluded"] for r in all_rows if r["excluded"]},
        ),
    )


if __name__ == "__main__":
    main()
