"""Regression checks for the documented entry point, replay and skill promotion."""

import copy
import json
import subprocess
import sys

import pytest

import launch
import replay
import evolve
import skills
import session
from bench_cap import contract, host, planner
from bench_cap.plan_receipts import verify_closed
from native_cap.contract import read, write
from real import cap_bridge, system2


def forbidden(*args, **kwargs):
    raise AssertionError("Device, process or account access during a local check")


def test_default_and_check_never_query_the_model(monkeypatch):
    monkeypatch.setattr(launch.profiles, "catalog", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert launch.main([]) == 0
    assert launch.main(["--check"]) == 0


def test_local_replay_without_packages(tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", "-X", "utf8", str(replay.ROOT / "launch.py")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        encoding="utf8",
        timeout=20,
    )
    assert "inside / partial" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "args",
    [
        ["--r"],
        ["--run", "--plan"],
        ["--continuous"],
        ["--check", "--run"],
        ["--plan", "--continuous"],
        ["--ready", "--no-learn"],
        ["--model", "sol"],
        ["--plan", "--grana-port", "65536"],
        ["--run", "--overhead", "-1"],
        ["--check", "--overhead", "1"],
        ["--stop", "--run"],
        ["--show-config", "--run"],
    ],
)
def test_ambiguous_modes_cannot_start_a_trial(monkeypatch, args):
    monkeypatch.setattr(launch.profiles, "catalog", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    with pytest.raises(SystemExit) as error:
        launch.main(args)
    assert error.value.code == 2


def test_stop_persists_with_no_cli_or_hardware(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    monkeypatch.setattr(launch.profiles, "catalog", forbidden)
    assert launch.main(["--stop"]) == 0
    assert launch.main(["--check"]) == 0
    assert (tmp_path / "STOP").exists()


def test_no_previous_thread_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "STORE", tmp_path)
    monkeypatch.setattr(session, "SID", tmp_path / "instance.txt")
    first = session.instance_id()
    assert first == session.instance_id()
    assert not (tmp_path / "thread.txt").exists()


def test_stages_use_different_profiles_without_changing_global_config(capsys, monkeypatch):
    models = {
        "gpt-6.3-astra": dict(efforts=["max", "low"], tiers=["priority", "default"]),
        "gpt-6.2-sol": dict(efforts=["low"], tiers=["ultrafast", "default"]),
    }
    monkeypatch.setattr(launch.profiles, "catalog", lambda: models)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert (
        launch.main(
            [
                "--show-config",
                "--model",
                "sol",
                "--review-model",
                "astra",
                "--evolve-reasoning",
                "low",
                "--evolve-speed",
                "standard",
            ]
        )
        == 0
    )
    profiles = json.loads(capsys.readouterr().out)
    assert profiles["decision"] == launch.profiles.PRESETS["sol"]
    assert profiles["review"] == launch.profiles.PRESETS["astra"]
    assert profiles["evolve"]["service_tier"] == "default"
    with pytest.raises(SystemExit):
        launch.main(["--run", "--model", "astra", "--speed", "ultrafast"])


def test_transports_are_private_and_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(system2.shutil, "which", lambda _: "codex.exe")
    endpoint = "http://127.0.0.1:5000/" + ("X" * 42)
    args = planner.cli(tmp_path, endpoint, observer=True)
    assert "--ephemeral" in args and "read-only" in args and "shell_tool" in args
    assert any(a.startswith("mcp_servers.cap.url=") for a in args)
    assert any(a.startswith("mcp_servers.so101.command=") for a in args)
    for url in ["http://localhost:5000/x", "https://example.org", endpoint + "/../admin"]:
        with pytest.raises(ValueError):
            host.attach(system2.command(tmp_path), url)


def test_both_real_mcp_transports():
    rows = replay.replay(native=True)
    assert [r["action"] for r in rows] == [
        "observe",
        "scan",
        "revisit",
        "scan",
        "pick",
        "return_view",
    ]
    assert [r["view"] for r in rows if r["action"] == "scan"] == [5, 0]


def test_restarted_stdio_bridge_never_reuses_a_request(tmp_path):
    write(tmp_path / "001.req", dict(tool="cap_observe", args={}))
    original = (tmp_path / "001.req").read_bytes()
    with pytest.raises(RuntimeError):
        cap_bridge.exchange(tmp_path, 1, "cap_step", {})
    assert (tmp_path / "001.req").read_bytes() == original
    (tmp_path / "closed").touch()
    with pytest.raises(RuntimeError):
        cap_bridge.exchange(tmp_path, 2, "cap_observe", {})
    assert not (tmp_path / "002.req").exists()


def test_changed_evidence_and_stale_step_are_rejected(tmp_path):
    row = replay.episode()["steps"][0]
    write(tmp_path / "001.req", dict(tool="cap_observe", args={}))
    replay.publish(tmp_path, 1, row)
    packet, proof = contract.snapshot(tmp_path, 1)
    write(tmp_path / "001.proposal.json", contract.proposed(proof, packet, row["program"]))
    write(tmp_path / "002.req", dict(tool="cap_step", args=row["requested"]))
    replay.verify(tmp_path, 1, row)
    path = tmp_path / "001-0.jpg"
    data = path.read_bytes()
    path.write_bytes(data + b"changed")
    with pytest.raises(ValueError):
        replay.verify(tmp_path, 1, row)
    path.write_bytes(data)
    with pytest.raises(ValueError):
        replay.verify(tmp_path, 1, dict(row, requested=dict(row["requested"], view=True)))
    write(tmp_path / "003.req", dict(tool="cap_observe", args={}))
    with pytest.raises(ValueError):
        replay.verify(tmp_path, 1, row)


@pytest.mark.parametrize("fault", ["extra", "wrong_type", "tamper", "closed"])
def test_strict_reconciliation_of_completed_session(tmp_path, fault):
    rows = replay.local(tmp_path, replay.episode()["steps"])
    if fault == "extra":
        write(tmp_path / "013.req", {})
    elif fault == "wrong_type":
        rows[3]["view"] = False  # JSON false and zero compare equal in Python.
    elif fault == "tamper":
        path = tmp_path / "009.reply"
        payload = read(path)
        payload["search"]["ik"] = 1
        write(path, payload)
    elif fault == "closed":
        write(tmp_path / "012.reply", dict(end="false", interrupted=False))
    with pytest.raises(ValueError):
        verify_closed(tmp_path, rows)


@pytest.mark.parametrize("field", ["plan", "pose", "ik", "target", "confirmed", "square", "moving"])
def test_pick_needs_current_evidence(field):
    state = replay.episode()["steps"][4]["state"]
    assert "pick" in contract.choices(state)
    if field == "plan":
        state["plan"] = None
    if field in ("pose", "ik", "target"):
        state["search"][field] = field == "target"
    if field == "confirmed":
        state["sightings"]["drop_confirmed"] = False
    if field == "square":
        state["sightings"]["square"]["covers_drop"] = False
    if field == "moving":
        state["moving"] = True
    with pytest.raises(ValueError):
        contract.choices(state)


def test_fresh_reference_reproduces_all_recorded_proposals(tmp_path):
    skill = skills.current_skill("visible", tmp_path, tmp_path / "new-library")
    states = [x["state"] for x in replay.episode()["steps"] if "skill" in x["state"]]
    assert len(states) == 4
    for state in states:
        assert skill.propose(state["search"], state["views"]) == state["skill"]
    assert read(tmp_path / "skill.json")["selection"]["source"] == "built-in"


@pytest.mark.parametrize("bad", [True, False, 0.0, -5, 99])
def test_skill_expansion_cannot_change_view_type_or_leave_menu(bad):
    state = copy.deepcopy(replay.episode()["steps"][3]["state"])
    args = dict(observation=state["observation"], action="skill", reason="demo", view=-1)
    state["skill"]["view"] = bad
    with pytest.raises(RuntimeError):
        system2.validate_step(state, args)


def test_one_way_holdout_gate():
    stats = dict(total=20, found=8, score=7.944386)
    heldout = {"reference": stats, "selected": dict(stats, score=7.808495)}
    result = evolve.release_check(heldout, set(heldout))
    assert not result["passed"] and result["regression_against"] == "reference"
    heldout["selected"] = dict(stats, score=7.98)
    assert evolve.release_check(heldout, set(heldout))["passed"]
    heldout["incumbent"] = dict(stats, score=8.9, found=9)
    assert evolve.release_check(heldout, set(heldout))["regression_against"] == "incumbent"
    for change in (dict(found=25), dict(total=19), dict(score=float("nan"))):
        with pytest.raises(ValueError):
            evolve.release_check(dict(heldout, selected=dict(stats, **change)), set(heldout))
