"""Reconstruct the interrupted observation from the immutable real SO-101 log."""

from stand import np, read, json, RUNS, save
from experience import last_scan, events, prior_episode, VIEW_ERROR


def startup_evidence(root):
    """Read-only evidence for the critic. A record never authorizes movement."""
    if not (root / "initial.json").is_file():
        return {}
    initial = read(root / "initial.json")
    result = {
        k: initial[k]
        for k in (
            "order",
            "measured",
            "goal",
            "loads_raw",
            "temperature",
            "min_edge_mm",
            "max_change",
            "at_view",
            "calibration",
        )
        if k in initial
    }
    if (root / "start-check.json").is_file():
        check = read(root / "start-check.json")
        result["check"] = {
            k: check.get(k) for k in ("stable", "free", "safe", "refusal", "allowed")
        }
        if "clearance" in check:
            result["check"]["clearance"] = check["clearance"]
    failure = read(root / "failure.json") if (root / "failure.json").is_file() else {}
    if failure.get("operator_stop"):
        return result
    folder = root
    if failure.get("error") == VIEW_ERROR:
        folder, _, _ = prior_episode(root.parent, current=root, historical=True)
    if folder is None or not (folder / "startup-view/steps.jsonl").exists():
        return result
    from return_after_scan import interrupted_return

    fault = (
        interrupted_return(folder, read(folder / "failure.json"))
        if (folder / "failure.json").is_file()
        else None
    )
    if fault and initial.get("calibration") == fault["calibration"]:
        last = fault["last"]
        if folder != root and (
            max(abs(np.array(last["action"]) - initial["goal"])) >= 0.15
            or max(abs(np.array(fault["last_measurement"]) - initial["measured"])) >= 0.5
        ):
            return result
        result["interrupted_return"] = dict(
            source=folder.name,
            phase=last["phase"],
            commands=fault["commands"],
            planned=fault["planned"],
            last_command=last["action"],
            last_feedback=last["state"],
            failure=fault["failure"],
            measured_rounded=fault["last_measurement"],
        )
    return result


def tracking(root):
    scan = last_scan(root)
    if not scan or not str(scan.get("failure")).startswith("Отставание ["):
        return None
    folder = root / scan["folder"]
    plan = read(folder / "plan.json")
    final = scan["last"]
    x = np.fromstring(scan["failure"].partition("[")[2].rstrip("]"), sep=" ")
    target = np.array(final["action"])
    limit = np.array(plan["joint_error_limit_deg"])
    if x.shape != (6,) or target.shape != (6,) or limit.shape != (5,) or not np.isfinite(x).all():
        return None
    errors = abs(target[:5] - x[:5])
    joints = [
        name
        for name, err, bound in zip(plan["joints"][:5], errors, limit, strict=True)
        if err + 0.005 >= bound
    ]
    samples = [json.loads(line) for line in (folder / "steps.jsonl").read_bytes().splitlines()[-6:]]
    return dict(
        folder=folder.name,
        commands=scan["commands"],
        planned=scan["planned"],
        joints=plan["joints"],
        possible_joints=joints,
        limits_deg=limit.tolist(),
        measured_rounded=x.tolist(),
        previous_command=target.tolist(),
        delta_deg_approx=errors.round(4).tolist(),
        note="Fault position rounded to .01 degrees. No new target was sent after that sample.",
        preceding=[dict(t=r["time"], state=r["state"], target=r["action"]) for r in samples],
    )


def gaps(root):
    rows = []
    for file in sorted(root.glob("trial-*-view-*/detections.json")):
        evidence = read(file)
        history = evidence["history"]
        if evidence["reason"] == "station_timeout" and history:
            rows.append(
                dict(
                    folder=file.parent.name,
                    reason=evidence["reason"],
                    frames=len(history),
                    boxes=history[-1]["boxes"][:2],
                    max_ms=max(r.get("ms", 0) for r in history),
                )
            )
    return rows


def search_evidence(root):
    """Summarize observed hints without treating an occluded target as a grasp."""
    from discovery import visible_evidence, credible

    sightings = []
    for event in events(root):
        if event["event"] != "seen" or event.get("hint") is None:
            continue
        folder = root / event["folder"]
        if folder.parent != root or not folder.name.startswith("trial-"):
            continue
        image, row = visible_evidence(folder)
        if row is None:
            continue
        sightings.append(
            dict(
                folder=folder.name,
                hint_mm=np.round(np.array(event["hint"]) * 1000, 1).tolist(),
                reject=row.get("reject"),
                suit=credible(image, row),
                box=row["boxes"][:1],
            )
        )
    return sightings


def summarize(root):
    folder = root / "system2"
    decisions = [
        json.loads(line) for line in (folder / "decisions.jsonl").read_bytes().splitlines()
    ]
    samples = []
    for file in sorted(folder.glob("*.reply")):
        reply = read(file)
        later = folder / f"{int(file.stem) + 1:03}.req"
        if "moving" in reply and later.exists():
            samples.append(
                dict(phase=reply["moving"], sent=reply["sent"], next_request=read(later)["t"])
            )
    overlap = []
    dt = []
    count = 0
    history = events(root)
    for event in history:
        if event["event"] != "play":
            continue
        path = root / event["run"] / "steps.jsonl"
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if not rows:
            continue
        count += len(rows)
        dt.extend(np.diff([r["time"] for r in rows]))
        # play precedes start of motor clock, so this end estimate is conservative.
        end = event["t"] + rows[-1]["time"]
        for s in samples:
            if event["t"] <= s["sent"] <= s["next_request"] < end:
                overlap.append(dict(**s, run=event["run"], earliest_end=end))
    return dict(
        episode=root.name,
        model=read(folder / "meta.json"),
        decisions=len(decisions),
        skill_requests=sum(d["requested"]["action"] == "skill" for d in decisions),
        views=[d["view"] for d in decisions if d["action"] == "scan"],
        steps_in_play=count,
        mean_hz=round(len(dt) / sum(dt), 3) if dt else None,
        completed_scans=sum(
            e["event"] == "end" and e["run"].startswith("scan-") and e["result"] == "complete"
            for e in history
        ),
        overlapping_requests=overlap,
        detector_timeouts=gaps(root),
        tracking_stop=tracking(root),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("episode")
    path = (RUNS / parser.parse_args().episode).resolve()
    if path.parent != RUNS.resolve() or not path.name.startswith("episode-"):
        parser.error("Expected an episode ID")
    report = summarize(path)
    output = RUNS / "system2" / (path.name + ".json")
    save(output, report)
    print(output, "decisions", report["decisions"], "overlap", len(report["overlapping_requests"]))
