"""Опыт Astra. Из ответа модели читаются имена проверенных навыков, не код и не команды моторов."""

import hashlib
import json
from pathlib import Path

from stand import np, read, save
from session import SID
from brain import APPROVED

CAMERA_GAPS = {"Задержка камеры", "Устарел кадр"}
VIEW_ERROR = "Нужен стабильный VIEW"
SKILLS = {"scan_camera": "reobserve", "start_view": "return_view", "load_check": "reobserve"}


def choices_for(key):
    if key == "search_edge":
        return ["widen", "reframe", "scan", "reobserve"]
    if key == "start_position":
        return ["observe", "return_view", "stop"]
    return ["stop"] + ([SKILLS[key]] if key in SKILLS else [])


def events(root):
    path = root / "events.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.is_file() else []


def last_scan(root):
    """Последняя команда обзора до первого захвата. Используется только для сверки состояния."""
    history = events(root)
    moves = [r for r in history if r["event"] == "play"]
    if not moves or any(r["stage"] != "scan" for r in moves) or any(root.glob("pick-*")):
        return None
    name = moves[-1]["run"]
    if not name.startswith("scan-") or Path(name).name != name:
        return None
    folder = root / name
    if not (folder / "steps.jsonl").is_file() or not (folder / "plan.json").is_file():
        return None
    rows = (folder / "steps.jsonl").read_bytes().splitlines()
    if not rows:
        return None
    step = json.loads(rows[-1])
    plan = read(folder / "plan.json")
    if (
        step["phase"] != "Обзор"
        or plan["stage"] != "scan"
        or plan["series"] != root.name
        or plan["control"] != "auto_once"
        or plan["source"] != "real"
    ):
        return None
    failure = read(folder / "failure.json")["error"] if (folder / "failure.json").exists() else None
    return dict(
        episode=root.name,
        folder=name,
        calibration=plan["calibration_sha256"],
        failure=failure,
        last=step,
        commands=len(rows),
        planned=plan["count"],
    )


def matches_scan(scan, state):
    if not scan or scan["calibration"] != state["calibration"]:
        return False
    goal, x = np.array(state["goal"]), np.array(state["measured"])
    action = np.array(scan["last"]["action"])
    return bool(
        goal.shape == x.shape == action.shape == (6,)
        and np.max(abs(action - goal)) < 0.15
        and np.max(abs(goal - x)) < 4.0
        and min(goal[-1], x[-1]) > 23
        and state["min_edge_mm"] > 53
    )


def isolated_legacy_reading(folder, scan, state):
    """Исключительно для старого журнала с одиночным выбросом во время пустого обзора."""
    profile = state.get("thermal_profile")
    if not profile or not (folder / "health.jsonl").is_file():
        return False
    limit = read(folder / scan["folder"] / "plan.json").get("stop_temp_c")
    if limit is None or not scan["failure"].endswith(f"предел {limit} C"):
        return False
    history = [json.loads(row) for row in (folder / "health.jsonl").read_bytes().splitlines()[-5:]]
    if len(history) < 5 or history[-1].get("recheck") != {}:
        return False
    raw = np.array([r["temp"] for r in history], float)
    current = np.array(state["temperature"])
    return bool(
        raw.shape == (5, 6)
        and current.shape == (6,)
        and np.all(raw[:-1] < limit)
        and np.sum(raw[-1] >= limit) == 1
        and 0 < history[-1]["t"] - history[-2]["t"] < 0.5
        and np.all(current < profile["limit_c"])
        and np.max(abs(current - np.median(raw[:-1], axis=0))) < 5.0
    )


def refused_before_motion(folder):
    """Skip only an unambiguous refusal at the initial VIEW check."""
    if not (folder / "failure.json").is_file():
        return False
    failure = read(folder / "failure.json")
    if failure.get("operator_stop") or failure.get("error") != VIEW_ERROR or events(folder):
        return False
    if any(
        any(folder.glob(pattern))
        for pattern in (
            "outcome.json",
            "*/steps.jsonl",
            "*/plan.json",
            "pick-*",
            "scan-*",
            "overview",
            "startup-view",
            "after-return.json",
            "system2/decisions.jsonl",
        )
    ):
        return False
    path = folder / "decisions.jsonl"
    if path.exists():
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        if (
            len(rows) != 1
            or rows[0].get("selected") != "stop"
            or rows[0].get("input", {}).get("phase") != "start"
        ):
            return False
    return True


def prior_episode(base, *, current=None, historical=False):
    """A real return, an operator stop, or an unknown run interrupts the chain."""
    skipped = []
    for folder in sorted(base.glob("episode-*"), key=lambda p: p.name, reverse=True):
        if folder == current:
            continue
        if current and folder.name.partition("-")[2] > current.name.partition("-")[2]:
            if historical:
                continue
            return None, skipped, "Есть более новый эпизод"
        if refused_before_motion(folder):
            skipped.append(folder.name)
            continue
        if any(
            p.name.partition("-")[2] > folder.name.partition("-")[2]
            for p in base.glob("return-*")
            if not historical or p.name.partition("-")[2] < current.name.partition("-")[2]
        ):
            return None, skipped, "После обзора уже запускался отдельный возврат"
        if not (folder / "manifest.json").is_file():
            return None, skipped, "Отсутствует журнал предыдущего запуска"
        if (folder / "failure.json").is_file() and read(folder / "failure.json").get(
            "operator_stop"
        ):
            return None, skipped, "Последняя остановка выполнена оператором"
        return folder, skipped, None
    return None, skipped, "Нет предыдущего движения"


def previous_scan(root, state):
    """Не переходить через другой проход, остановку оператором или неизвестную запись."""
    folder, _, _ = prior_episode(root.parent, current=root)
    if folder is None:
        return None
    failure = read(folder / "failure.json") if (folder / "failure.json").is_file() else {}
    error = failure.get("error")
    meta = read(folder / "manifest.json")
    if meta.get("instance") != SID.read_text().strip() or meta.get("policy") != APPROVED:
        return None
    scan = last_scan(folder)
    if not matches_scan(scan, state):
        return None
    if error in CAMERA_GAPS and scan["failure"] == error:
        return scan
    if (
        error
        and error.startswith("Температура [")
        and error == scan["failure"]
        and isolated_legacy_reading(folder, scan, state)
    ):
        return dict(scan, legacy_spike=True)
    if not failure and not scan["failure"] and (folder / "outcome.json").exists():
        if read(folder / "outcome.json").get("result") == "stop":
            return scan
    return None


def incident(root, report):
    if report.get("failure", {}).get("operator_stop"):
        return "operator_stop"
    if "incomplete_evidence" in report:
        return "unknown"
    error = report.get("failure", {}).get("error", "")
    state = report.get("initial", {})
    if error in ("System 2 · остановка по решению Astra", "no_pose") and any(
        item["suit"] and item["reject"] == "truncated_box" for item in report.get("sightings", [])
    ):
        return "search_edge"
    if report.get("system2") and report["system2"][-1].get("phase") == "load_check":
        return "load_check"
    if error in CAMERA_GAPS:
        scan = last_scan(root)
        if scan and scan["failure"] == error:
            report["scan"] = scan
            return "scan_camera"
    if error == VIEW_ERROR and state and not state["at_view"]:
        scan = previous_scan(root, state)
        if scan:
            report["previous_scan"] = scan
            return "start_view"
    if report.get("start_evidence", {}).get("interrupted_return") or (
        error == VIEW_ERROR
        and report.get("startup", {}).get("stable")
        and report["startup"].get("free")
    ):
        return "start_position"
    return "other-" + hashlib.sha256(error.encode("utf-8")).hexdigest()[:12]


def learned(root, key, calibration):
    path = root.parent / "codex" / "lessons" / (key + ".json")
    if not path.is_file():
        return None
    data = read(path)
    if (
        data.get("kind") != key
        or data.get("instance") != SID.read_text().strip()
        or data.get("policy") != APPROVED
        or not calibration
        or data.get("calibration") != calibration
        or data.get("choice") not in choices_for(key)
    ):
        return None
    return data


def remember(root, dest, meta, report, key, reply):
    allowed = choices_for(key)
    if reply.get("choice") not in allowed or not all(
        isinstance(reply.get(k), str) and reply[k].strip()
        for k in ("diagnosis", "lesson", "repair")
    ):
        raise ValueError("Не подтверждён формат урока Astra")
    entry = dict(
        kind=key,
        episode=root.name,
        review=dest.name,
        instance=meta["instance"],
        policy=meta.get("policy"),
        calibration=report.get("initial", {}).get("calibration"),
        **{k: reply[k] for k in ("choice", "diagnosis", "lesson", "repair")},
    )
    save(root / ("review-" + dest.name + ".json"), entry)
    cache = root.parent / "codex" / "lessons" / (key + ".json")
    if not cache.exists() or read(cache)["episode"] <= root.name:
        save(cache, entry)
    return entry
