"""Контрольная серия с исходной SmolVLA real-v3. Только RGB, q и постоянная инструкция."""

from __future__ import annotations
import hashlib
import time
import json
import numpy as np
from simv4_budget import ROOT, OUT, check
from src.simv4_cases import SETUP, CELL, HZ, cases, reset_pose, fingerprint, save
from src.simv4_score import score, summary
from src.simv4_action import LIMITS
from src.rabbit_sim import state_for_policy, MotionPlan


class Native:
    """Тот же VLA-checkpoint и процессоры, 10 шагов Эйлера и блок из 50 команд."""

    native_chunks = True

    def __init__(self, budget=2150, adapter=None):
        check(3900, budget + 1350, commit=1100)
        import simv4_smol as s
        from lerobot.policies.factory import make_pre_post_processors
        from h200_train_entry import CAMERA_MAP, STATE, WRIST

        self.s = s
        s.resource_setup(budget)
        self.sha = s.BASE_SPEC["sha256"]
        for row in s.BASE_SPEC["files"]:
            if row["path"] == "model.safetensors":
                continue
            assert hashlib.sha256((s.BASE / row["path"]).read_bytes()).hexdigest() == row["sha256"]
        self.policy = s.base_policy().cuda()
        if adapter:
            from safetensors import safe_open
            from safetensors.torch import load_file

            p = OUT / adapter
            bundle = json.loads((p / "info.json").read_bytes())
            assert bundle["schema"] == "simv4-raw-50"
            trained = p / "best.safetensors"
            with safe_open(str(trained), framework="pt") as f:
                assert f.metadata()["source"] == self.sha
            self.sha = hashlib.sha256(trained.read_bytes()).hexdigest()
            assert self.sha == json.loads((p / "result.json").read_bytes())["weights_sha256"]
            loaded = load_file(str(trained))
            names = dict(self.policy.named_parameters())
            assert set(loaded) == set(bundle["layers"])
            for name, new in loaded.items():
                assert names[name].shape == new.shape
                names[name].data = new.to(device="cuda")
            del loaded
        cfg = self.policy.config
        cfg.device = "cuda"
        assert (
            cfg.chunk_size == 50
            and cfg.n_obs_steps == 1
            and cfg.num_steps == 10
            and not cfg.adapt_to_pi_aloha
        )
        self.pre, self.post = make_pre_post_processors(
            cfg,
            str(s.BASE),
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(s.VLM)},
                "device_processor": {"device": "cuda"},
                "rename_observations_processor": {"rename_map": CAMERA_MAP},
            },
        )
        self.wrist = WRIST
        self.state = STATE
        self.graph = None

    def _capture(self, batch, noise):
        # Запоминаем только CPU-константы, создаваемые LeRobot для одних и тех же форм.
        # Подмена ограничена функцией capture и двумя модулями в отдельном процессе.
        torch = self.s.torch
        import lerobot.policies.common.flow_matching as flow
        import lerobot.policies.smolvla.modeling_smolvla as mdl

        class Wrapper:
            constants = {}

            def __getattr__(self, k):
                return getattr(torch, k)

            def tensor(self, data, *a, **kw):
                if isinstance(data, (list, tuple, float, int)) and str(
                    kw.get("device", "")
                ).startswith("cuda"):
                    key = (repr(data), repr(a), repr(kw))
                    if key not in self.constants:
                        self.constants[key] = torch.tensor(data, *a, **kw)
                    return self.constants[key]
                return torch.tensor(data, *a, **kw)

        net = self.policy

        def call():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return net.predict_action_chunk(dict(self.buf), noise=self.z)

        self.buf = {k: v.clone() for k, v in batch.items() if torch.is_tensor(v)}
        self.z = noise.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ref = call().clone()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.visual = self._encode(batch).clone()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        wrapper = Wrapper()
        vlm = net.model.vlm_with_expert
        old_vision = vlm.embed_image
        try:
            mdl.torch = flow.torch = wrapper
            vlm.embed_image = lambda _: self.visual
            with torch.cuda.stream(stream):
                for _ in range(2):
                    call()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.pred = call()
        finally:
            mdl.torch = flow.torch = torch
            vlm.embed_image = old_vision
        self._const = wrapper
        self.graph.replay()
        torch.cuda.synchronize()
        error = float((ref - self.pred).abs().max())
        assert error < 0.0001, error
        print("NATIVE_GRAPH", error, "MiB", torch.cuda.max_memory_reserved() / 2**20, flush=True)

    def _encode(self, batch):
        images, _ = self.policy.prepare_images(batch)
        assert len(images) == 1
        return self.policy.model.vlm_with_expert.embed_image(images[0])

    def predict(self, frames, seed=None):
        torch = self.s.torch
        start = time.perf_counter()
        ((q, rgb),) = frames
        if seed is not None:
            torch.manual_seed(seed)
            self.policy.reset()
        with torch.no_grad():
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
            obs = {
                self.wrist: image[None],
                self.state: torch.tensor(state_for_policy(q, SETUP), dtype=torch.float32)[None],
                "task": [CELL["task_instruction"]],
            }
            batch = self.pre(obs)
            z = self.policy.model.sample_noise(
                (1, 50, self.policy.config.max_action_dim), device=torch.device("cuda")
            )
            if self.graph is None:
                self._capture(batch, z)
            for k, v in self.buf.items():
                v.copy_(batch[k])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.visual.copy_(self._encode(batch))
            self.z.copy_(z)
            self.graph.replay()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actions = self.post(self.pred.clone())
            a = actions.float().cpu().numpy().astype(float)
            if a.shape != (1, 50, 6) or not np.isfinite(a).all():
                raise ValueError("bad native output")
            return dict(
                actions=a[0].tolist(),
                policy_ms=(time.perf_counter() - start) * 1000,
                peak_vram_mb=round(torch.cuda.max_memory_reserved() / 2**20),
            )


def native_series(sim, args):
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics
    from simv4_client import Client

    d = OUT / args.run
    d.mkdir(parents=True, exist_ok=False)
    horizon = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())["policy"][
        "actions_per_replan"
    ]
    episodes = cases(args.split, args.count, args.begin)
    assert args.split == "sector" and SETUP["policy_steps"] % horizon == 0
    src = OUT / getattr(args, "handoff", "sector24")
    profile = json.loads((src / "run.json").read_bytes())
    IDs = [c["id"] for c in profile["cases"]]
    init = np.load(src / "initial.npz")
    observed = np.load(src / "input.npz")["rgb"]
    assert set(c["id"] for c in episodes) <= set(IDs)
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = Client(args.checkpoint or "real-v3-native", d)
    records = []
    save(
        d / "run.json",
        dict(
            args=vars(args),
            cases=episodes,
            hash=fingerprint(episodes),
            hz=HZ,
            horizon=horizon,
            setup=SETUP,
            sha256=client.sha,
            source_sha=profile["hash"],
        ),
    )
    t0 = time.perf_counter()
    try:
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for case in episodes:
                i = IDs.index(case["id"])
                t = time.perf_counter()
                assert init["uid"][i] == case["id"]
                start = init["home"][i]
                obs = sim.reset(reset_pose(case), start, case["goal"])
                plan = MotionPlan(SETUP, LIMITS, start)
                row = dict(id=case["id"], initial=obs.tolist())
                track, cmds, outputs, per_query = [], [], [], []
                for k in range(0, SETUP["policy_steps"], horizon):
                    rgb = renderer.wrist(obs[:6], obs[6:13], case["goal"])
                    if k == 0:
                        row["initial_mae"] = float(np.abs(rgb.astype(float) - observed[i]).mean())
                        assert row["initial_mae"] < 1.0
                    pred = client.predict([(obs[:6], rgb)], seed=case["seed"] if not k else None)
                    if "error" in pred:
                        raise RuntimeError(pred)
                    per_query.append(pred["policy_ms"])
                    outputs.append(pred["actions"])
                    commands = np.asarray([q for q, _, _ in plan.block(pred["actions"], horizon)])
                    part = sim.step(commands)
                    track.append(part)
                    cmds.append(commands)
                    obs = part[-1]
                trace = np.vstack(track)
                row.update(score(trace, case["goal"]))
                row.update(
                    queries=len(per_query),
                    inference_ms=np.percentile(per_query, [50, 95]).tolist(),
                    wall=round(time.perf_counter() - t, 4),
                    peak_vram_mb=pred["peak_vram_mb"],
                )
                if args.save_tracks:
                    np.savez(
                        d / (case["id"] + ".npz"),
                        commands=np.vstack(cmds),
                        track=trace,
                        raw=outputs,
                    )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "BASELINE",
                    case["id"],
                    row["outcome"],
                    row["wall"],
                    row["inference_ms"],
                    flush=True,
                )
                records.append(row)
                save(d / "progress.json", summary(records))
    finally:
        client.close()
    totals = dict(summary(records), wall=time.perf_counter() - t0)
    save(d / "result.json", totals)
    print("SIMV4_RESULT", totals, flush=True)
