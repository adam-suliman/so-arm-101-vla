"""Разбор завершённого эпизода Observer в отдельной сессии Codex."""

import json
from pathlib import Path
from session import SID
from stand import RUNS, a, read


def review(name):
    if not name.startswith("episode-") or Path(name).name != name:
        raise ValueError("Укажите имя каталога episode-*")
    root = (RUNS / name).resolve()
    a.insist(root.parent == RUNS.resolve(), "Чужой каталог")
    manifest = read(root / "manifest.json")
    a.insist(manifest["instance"] == SID.read_text().strip(), "Чужой сеанс")
    if (
        manifest.get("pipeline") == "observer"
        and manifest.get("source") == "real"
        and manifest.get("actuate") is True
        and manifest.get("pickup_area") in ("mat", "visible")
    ):
        from observer_replay import review_observer

        result = review_observer(root, root / "observer", manifest["pickup_area"])
    else:
        raise ValueError("Ожидался эпизод Observer")
    (root / "review-pending.json").unlink(missing_ok=True)
    return result


def collect(root, report, images):
    if (root / "start-check.json").is_file():
        report["startup"] = read(root / "start-check.json")
    if (root / "initial.json").exists():
        report["initial"] = read(root / "initial.json")
    if (root / "health.jsonl").exists():
        health = [json.loads(row) for row in (root / "health.jsonl").read_bytes().splitlines()]
        if health and ("failure" in report or any(row.get("recheck") for row in health)):
            report["drive_health"] = dict(
                samples=len(health),
                last=health[-2:],
                rechecks=[row for row in health if row.get("recheck")][-3:],
            )
    if (root / "decisions.jsonl").exists():
        lines = (root / "decisions.jsonl").read_bytes().splitlines()
        report["decisions"] = [
            {k: r[k] for k in ("input", "selected")} for r in map(json.loads, lines[-3:])
        ]
    for pick in sorted(root.glob("pick-*"), key=lambda f: f.stat().st_mtime_ns):
        if not pick.is_dir() or not (pick / "plan.json").exists():
            continue
        # На повторе оставляем для просмотра последний набор, оба факта сохраняются в журнале.
        images.clear()
        plan = read(pick / "plan.json")
        report.setdefault("attempts", []).append(
            dict(
                name=pick.name,
                pose=plan["observation"],
                status=read(pick / "done.json")["result"]
                if (pick / "done.json").exists()
                else "interrupted",
                hz=read(pick / "motor.json")["control_hz"]
                if (pick / "motor.json").exists()
                else plan["control_hz"],
            )
        )
        for file in ("before", "end-lift", "end-transfer", "goal-0", "goal-3", "stopped"):
            path = pick / (file + ".png")
            if path.is_file():
                images.append(path)
    if (root / "recovery/overview/done.json").exists():
        report["separate_recovery"] = read(root / "recovery/overview/done.json")
    if (root / "events.jsonl").exists():
        events = [json.loads(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
        from collections import Counter

        report["all_decisions"] = dict(
            Counter(r["action"] for r in events if r["event"] == "decision")
        )
        report["all_views"] = sum(r["event"] == "seen" for r in events)
        if (root / "system2/decisions.jsonl").exists():
            rows = [
                json.loads(line)
                for line in (root / "system2/decisions.jsonl").read_bytes().splitlines()
            ]
            report["system2"] = [
                dict(
                    phase=r["state"]["phase"],
                    action=r["action"],
                    view=r["view"],
                    reason=r["requested"]["reason"],
                    requested=r["requested"]["action"],
                )
                for r in rows
            ]
            if rows:
                report["latest_telemetry"] = rows[-1]["state"].get("telemetry")
            report["decisions_source"] = (
                "decisions is the local baseline. system2 and events show what was actually selected."
            )
        report["events"] = [
            r
            for r in events
            if r["event"]
            in (
                "goal_evidence",
                "result",
                "at_view",
                "new_search",
                "rejected",
                "learned_recovery",
                "recovered",
                "play",
                "error",
                "camera_recovered",
                "start_choice",
                "load_check",
            )
        ][-10:]
        report["seen_outside_mat"] = any(
            r["event"] == "seen" and r.get("on_mat") is False for r in events
        )
    if "failure" in report:
        from scan_evidence import tracking, gaps, startup_evidence, search_evidence

        report["start_evidence"] = startup_evidence(root)
        report["sightings"] = search_evidence(root)
        if not images:
            for good in (True, False):
                candidate = next(
                    (r for r in reversed(report["sightings"]) if r["suit"] == good), None
                )
                if candidate:
                    images.append(root / candidate["folder"] / "detected.png")
        report["tracking"] = tracking(root)
        report["detector_timeouts"] = gaps(root)
        if report["detector_timeouts"] and not images:
            clue = root / report["detector_timeouts"][-1]["folder"] / "display.png"
            if clue.is_file():
                images.append(clue)
        for name in ("before.png", "stopped.png"):
            path = root / name
            if path.exists() and not any(path.read_bytes() == p.read_bytes() for p in images):
                images.append(path)
    if not images:
        shots = sorted(root.glob("trial-*-view-*/display.png"))
        images.extend(shots[-1:])
