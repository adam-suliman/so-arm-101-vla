"""Физический протокол с проверкой хватки и одной повторной попыткой без сброса мира."""

import json
import time
import numpy as np
from src.simv4_cases import OUT, CELL, SETUP, HZ, reset_pose, save, fingerprint
from src.simv4_wrist import stations
from src.simv4_action import scan_motion
from src.simv4_feedback import control, test_slip
from src.simv4_score import score, summary


class Episode:
    def __init__(self, sim, renderer, case, directory, snapshot, slip):
        self.sim = sim
        self.renderer = renderer
        self.case = case
        self.dir = directory
        self.snapshot = snapshot
        self.slip = slip
        self.issued = []
        self.commands = []
        self.samples = []
        self.events = []
        self.obs = []
        self.stress = []
        self.t = 0

    def drive(self, command, name):
        submitted = command
        if self.slip and name == "transfer" and not self.stress:
            submitted = test_slip(command)
            self.stress.append([self.t, self.t + len(command)])
        result = self.sim.step(submitted)
        self.samples.append(result)
        self.issued.append(command)
        self.commands.append(submitted)
        self.events.append(dict(phase=name, begin=self.t, end=self.t + len(command)))
        self.t += len(command)
        assert self.t <= 75 * HZ
        return result[:, :6].copy()

    def sense(self):
        cmd, obs = scan_motion(stations())
        self.obs.append(self.t + obs)
        measured = self.drive(cmd, "scan")
        states = self.samples[-1][obs - 1]
        # Сведения о положении тел известны только модели камеры в симуляторе и оценщику.
        frames = [
            (q.copy(), self.renderer.wrist(q, state[6:13], self.case["goal"]))
            for q, state in zip(measured[obs - 1], states, strict=True)
        ]
        if self.snapshot:
            dest = self.dir / (self.case["id"] + f"-scan{len(self.obs)}.npz")
            np.savez(dest, rgb=[im for _, im in frames], q_rad=[q for q, _ in frames])
        return frames

    def evaluate(self, client, keep):
        decisions = control(self.sense, self.drive, client.predict, return_on_miss=True)
        trace = np.vstack(self.samples)
        start = self.events[[i for i, e in enumerate(self.events) if e["phase"] == "scan"][-1]][
            "end"
        ]
        last = decisions[-1]
        # На станции камеры по пяти осям надо действительно оказаться, а не только записать команду.
        error = np.rad2deg(np.abs(trace[-1, :5] - stations()[0, :5]))
        back = bool(self.events[-1]["phase"] in ("home", "scan_ready") and error.max() <= 3.0)
        result = dict(
            decisions=decisions,
            events=self.events,
            scans=len(self.obs),
            total_steps=self.t,
            return_on_miss=True,
            intervention=self.stress,
            eval_from=start,
            seconds_total=self.t / HZ,
            returned=back,
            home_tolerance_deg=3.0,
            final_q_deg=np.rad2deg(trace[-1, :6]).tolist(),
            actual_home_error_deg=error.tolist(),
        )
        if self.stress:
            begin, end = self.stress[0]
            # Инъекция считается состоявшейся лишь если хват действительно был и оба контакта пропали.
            from src.simv4_cases import vertices, TABLE

            tip = vertices(trace[:end, 6:13])[:, :, 2].min(1) - TABLE
            both = (trace[:end, 19:].min(1) > 0.005) & (tip > 0.020) & (trace[:end, 5] < 0.65)
            result["provoked_loss"] = bool(
                np.all(both[begin - 6 : begin])
                and (trace[begin:end, 19:].max(axis=1) < 0.005).any()
                and np.abs(tip[end - 1]) < 0.015
            )
        if last["reason"] in ("no_search", "unreachable"):
            result.update(outcome=last["reason"], success=False, full=False, detail=last["detail"])
        else:
            result.update(score(trace[start:], self.case["goal"]))
        result["recovered"] = bool(result["success"] and len(decisions) > 1)
        if keep:
            np.savez(
                self.dir / (self.case["id"] + ".npz"),
                issued=np.vstack(self.issued),
                commands=np.vstack(self.commands),
                track=trace,
                ends=[e["end"] for e in self.events],
                observations=np.concatenate(self.obs),
            )
        return result


def evaluate(sim, args):
    from src.simv4_render import Renderer
    from simv4_client import connect
    from so101_kinematics import SO101Kinematics

    d = OUT / args.run
    d.mkdir(parents=True, exist_ok=False)
    from src.simv4_cases import requested_cases

    seq = requested_cases(args)
    from src.simv4_manifest import files

    save(
        d / "run.json",
        dict(
            args=vars(args),
            cases=seq,
            hash=fingerprint(seq),
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            files=files(args),
        ),
    )
    render = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = connect(args.checkpoint, d)
    save(
        d / "policy.json",
        dict(sha256=client.sha, checkpoint=args.checkpoint, views=stations().tolist()),
    )
    rows = []
    now = time.perf_counter()
    try:
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as out:
            for j, case in enumerate(seq):
                t = time.perf_counter()
                original = reset_pose(case)
                initial = sim.reset(original, stations()[0], case["goal"])
                wait = 0
                while (
                    np.linalg.norm(initial[13:16]) > 0.025 or np.linalg.norm(initial[16:19]) > 0.5
                ) and wait < 90:
                    initial = sim.step(np.tile(stations()[0], (15, 1)))[-1]
                    wait += 15
                row = dict(
                    id=case["id"],
                    initial=initial.tolist(),
                    extra_settle_steps=wait,
                    reset_xy_drift_mm=float(np.linalg.norm(initial[6:8] - original[:2]) * 1000),
                )
                if np.linalg.norm(initial[13:16]) > 0.025 or np.linalg.norm(initial[16:19]) > 0.5:
                    row.update(outcome="reset_unstable", success=False, full=False)
                    if args.save_tracks:
                        np.savez(d / (case["id"] + ".npz"), reset=initial)
                else:
                    ep = Episode(sim, render, case, d, j < args.snapshots, args.slip)
                    row.update(ep.evaluate(client, args.save_tracks))
                row["wall"] = time.perf_counter() - t
                rows.append(row)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "FEEDBACK",
                    row["id"],
                    row.get("scans"),
                    row["outcome"],
                    row.get("provoked_loss"),
                    row.get("height_mm"),
                    round(row["wall"], 2),
                    flush=True,
                )
                if j % 10 == 0:
                    save(d / "progress.json", summary(rows))
    finally:
        client.close()
    totals = summary(rows)
    totals.update(
        retried=sum(r.get("scans", 0) > 1 for r in rows),
        recovered=sum(r.get("recovered", False) for r in rows),
        actual_losses=sum(r.get("provoked_loss", False) for r in rows),
        returned=sum(r.get("returned", False) for r in rows),
        first_success=sum(r.get("scans") == 1 and r.get("success", False) for r in rows),
        recovered_after_forced=sum(
            bool(r.get("recovered") and r.get("provoked_loss")) for r in rows
        ),
        wall=time.perf_counter() - now,
    )
    save(d / "result.json", totals)
    print("SIMV4_FEEDBACK", totals, flush=True)
