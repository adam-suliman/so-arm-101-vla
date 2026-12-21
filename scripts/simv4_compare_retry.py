"""Вторичное парное сравнение на уже известных 192 положениях у кромки."""

from pathlib import Path
import numpy as np
from simv4_report import read, ROOT, OUT, EXP, digest, seal, inspect, protocol
from collections import Counter


def main():
    choice = EXP / "selection-primary.json"
    cfg = read(choice)
    for path, sha in cfg["files"].items():
        assert digest(ROOT / path) == sha
    item = protocol()["sets"]["flush"]
    old = OUT / "final-flush"
    new = OUT / "supp-flush-loop"
    a, c, sa = inspect(old, item, cfg)
    b, d, sb = inspect(new, {**item, "mode": "feedback"}, cfg)
    assert c == d
    pairs = []
    for x, y, z in zip(a, b, c, strict=True):
        assert x["id"] == y["id"] == z["id"]
        trial = y.get("decisions", [])
        first = trial[0] if trial else {}
        pa = x.get("prediction", {})
        pb = first.get("prediction", {})
        record = dict(
            id=x["id"],
            before=x["outcome"],
            after=y["outcome"],
            retry=y.get("scans", 0) > 1,
            reason=first.get("reason"),
            success_before=x["success"],
            success_after=y["success"],
            same_rgb=pa.get("rgb_sha256") == pb.get("rgb_sha256") and bool(pa.get("rgb_sha256")),
            same_predictions=pa.get("actions") == pb.get("actions") and bool(pa.get("actions")),
        )
        with np.load(old / (x["id"] + ".npz")) as fa, np.load(new / (x["id"] + ".npz")) as fb:
            if "track" in fa and "track" in fb:
                end = y["events"][0]["end"]
                assert y["events"][0]["phase"] == "scan" and end == len(fa["scan_track"])
                n = next(
                    (
                        v["end"]
                        for v in y["events"]
                        if v["phase"] in ("lift", "transfer")
                        and v["phase"]
                        == ("lift" if first["reason"] == "failed_lift" else "transfer")
                    ),
                    None,
                )
                if n is not None:
                    ta = fa["track"][: n - end]
                    tb = fb["track"][end:n]
                    record.update(
                        length=n - end,
                        same_commands=np.array_equal(
                            fa["commands"][: n - end], fb["commands"][end:n]
                        ),
                        same_states=np.array_equal(ta, tb),
                        max_state_deg=float(np.max(np.degrees(np.abs(ta[:, :6] - tb[:, :6])))),
                    )
                    record.update(
                        old_first_both_ticks=int(np.sum(ta[:, 19:].min(1) > 0.005)),
                        new_first_both_ticks=int(np.sum(tb[:, 19:].min(1) > 0.005)),
                    )
        pairs.append(record)
    diff = [z for z in pairs if z["before"] != z["after"] or z["retry"]]
    delta = Counter((x["success_before"], x["success_after"]) for x in pairs)
    result = dict(
        kind="post_hoc_paired_same_starts_do_not_pool",
        selection_sha256=digest(choice),
        source_sha256=digest(Path(__file__)),
        n=len(c),
        before=sa,
        after=sb,
        changes=diff,
        episodes=pairs,
        same={
            k: sum(x.get(k, False) for x in pairs)
            for k in ("same_rgb", "same_predictions", "same_commands", "same_states")
        },
        gained=delta[(False, True)],
        lost=delta[(True, False)],
        both_success=delta[(True, True)],
        both_failed=delta[(False, False)],
    )
    seal(EXP / "results-retry-paired.json", result)
    print(
        "PAIRED",
        len(c),
        sa["success"],
        sb["success"],
        sa["full"],
        sb["full"],
        sb["feedback"]["retried"],
        result["same"],
    )
    for x in diff:
        print("CHANGE", x["id"], x["before"], x["reason"], x["after"], x.get("same_states"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Для проверки нужны включённые assert")
    main()
