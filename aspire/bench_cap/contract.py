"""Non-actuating decisions for one foreground SO-101 observation.

This module has no robot, simulator, CLI, or server dependencies. Both ends
reconstruct the same finite menu from a received and an issued observation.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from native_cap.contract import hashes, read, read_bytes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASES = {
    "start": {"observe", "return_view"},
    "load_check": {"reobserve"},
    "search": {"skill", "scan", "reframe", "widen", "revisit", "pick", "already", "reobserve"},
    "empty": {"retry"},
    "verify": {"return_view"},
}
DESCRIPTIONS = {
    "skill": "Use the current learned search proposal, if listed.",
    "observe": "Stay at the current pose for a new detection.",
    "reobserve": "Recheck camera or load at rest.",
    "return_view": "Request the independently checked return to VIEW.",
    "reframe": "Reframe the current visual hint.",
    "widen": "Widen the clipped view.",
    "revisit": "Revisit the old sighting for a fresh detection.",
    "pick": "Request the already checked pick plan, only with confirmed goal.",
    "already": "Report the existing goal placement for local checking.",
    "retry": "Request a fresh search after an empty grasp.",
}
MAX_VIEWS = 18


def catalog():
    return {
        **DESCRIPTIONS,
        **{f"scan_{i}": f"Request available survey ID {i}." for i in range(MAX_VIEWS)},
    }


def source(name):
    if name not in catalog():
        raise ValueError("Unknown SO-101 selection")
    return f"result = propose_so101({name!r})\n"


def signatures():
    files = [HERE / f for f in ("contract.py", "server.py", "planner.py", "host.py")]
    files.extend(
        ROOT / "real" / f
        for f in ("system2.py", "session.py", "codex_profiles.py", "cap_bridge.py")
    )
    return {
        **hashes(),
        **{f.relative_to(ROOT).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files},
    }


def choices(payload):
    if not isinstance(payload, dict):
        raise ValueError("Missing observation")
    phase = payload.get("phase")
    allowed = payload.get("allowed")
    if (
        not isinstance(phase, str)
        or phase not in PHASES
        or not isinstance(allowed, list)
        or not allowed
        or not all(isinstance(s, str) and s in PHASES[phase] for s in allowed)
        or len(set(allowed)) != len(allowed)
        or any(payload.get(k) for k in ("end", "moving", "interrupted"))
    ):
        raise ValueError("Missing current SO-101 decision menu")
    result = {a: (a, -1) for a in allowed if a not in ("scan", "skill")}
    if "scan" in allowed:
        raw = payload.get("views", [])
        if not isinstance(raw, list) or not all(isinstance(v, dict) for v in raw):
            raise ValueError("Invalid search views")
        views = [v.get("id") for v in raw]
        if (
            not views
            or not all(type(i) is int and 0 <= i < MAX_VIEWS for i in views)
            or len(set(views)) != len(views)
        ):
            raise ValueError("Invalid search views")
        result.update({f"scan_{i}": ("scan", i) for i in views})
    if "pick" in result:
        search = payload.get("search") or {}
        goal = payload.get("sightings") or {}
        if (
            not isinstance(payload.get("plan"), dict)
            or not payload.get("plan")
            or search.get("ik") is not True
            or search.get("pose") is not True
            or search.get("target") is not False
            or goal.get("drop_confirmed") is not True
            or (goal.get("square") or {}).get("covers_drop") is not True
        ):
            raise ValueError("No confirmed local pick and delivery plan")
    if "skill" in allowed:
        proposal = payload.get("skill") or {}
        if (
            type(proposal.get("view")) is not int
            or (proposal.get("action"), proposal["view"]) not in result.values()
        ):
            raise ValueError("Skill points outside the current menu")
        result["skill"] = ("skill", -1)
    if not result:
        raise ValueError("No available decision")
    return result


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def snapshot(folder, index):
    if type(index) is not int or index < 1 or index % 2 == 0 or (folder / "closed").exists():
        raise ValueError("Expected a current observation")
    req = read(folder / f"{index:03}.req")
    state = read(folder / f"{index:03}.reply")
    count = state.get("_images")
    if (
        req.get("tool") != "cap_observe"
        or req.get("args") != {}
        or not isinstance(state.get("observation"), str)
        or not state["observation"].strip()
        or type(count) is not int
        or not 1 <= count <= 8
    ):
        raise ValueError("Missing SO-101 evidence")
    images = [sha256(read_bytes(folder / f"{index:03}-{j}.jpg")).hexdigest() for j in range(count)]
    return state, dict(
        index=index, observation=state["observation"], state=digest(state), images=images
    )


def proposed(record, state, name):
    options = choices(state)
    if name not in options:
        raise ValueError("Choose one of " + ", ".join(options))
    action, view = options[name]
    return dict(
        **record,
        program=name,
        action=action,
        view=view,
        source_sha256=sha256(source(name).encode()).hexdigest(),
    )


def match(folder, index, state, args):
    """Cross-check independently supplied ID, real frames, named program, and controller state."""
    original, record = snapshot(folder, index)
    if digest({k: v for k, v in original.items() if k not in ("_images", "sent")}) != digest(state):
        raise ValueError("Observation differs from the current controller state")
    step = read(folder / f"{index + 1:03}.req")
    if (
        step.get("tool") != "cap_step"
        or digest(step.get("args")) != digest(args)
        or (folder / f"{index + 2:03}.req").exists()
    ):
        raise ValueError("Stale or modified step request")
    receipt = read(folder / f"{index:03}.proposal.json")
    expected = proposed(record, original, receipt["program"])
    if (
        digest(receipt) != digest(expected)
        or not isinstance(args, dict)
        or type(args.get("view")) is not int
        or any(args.get(k) != expected[k] for k in ("observation", "action", "view"))
    ):
        raise ValueError("CAP proposal differs from the live selection")
    return expected
