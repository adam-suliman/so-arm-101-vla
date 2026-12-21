"""Точные окна LeRobot и граф оптимизации для одной инструкции, камеры и batch=8."""

import math
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from rabbit_v3_runtime import (
    DATA,
    DEST,
    STATE,
    WRIST,
    TASK,
    N,
    DT,
    CACHE,
    BASE_HASH,
    read,
    digest,
    SPLIT,
    autocast,
)

B = 8
SEED = 42


def samples(count):
    rng = torch.Generator().manual_seed(SEED)
    # Случайная перестановка кадров. Последние пять переходят в следующий батч.
    return torch.cat([torch.randperm(N, generator=rng) for _ in range(math.ceil(B * count / N))])[
        : B * count
    ].view(-1, B)


def inputs(bundle):
    p, pre, _ = bundle
    data = pq.read_table(DEST / "data/chunk-000/file-000.parquet").slice(0, N)
    raw = {
        k: torch.tensor(data[k].to_pylist(), dtype=torch.float32, device="cuda")
        for k in [STATE, "action"]
    }
    assert digest(DEST / "meta/stats.json") == DATA["stats_sha256"]
    stats = read(DEST / "meta/stats.json")
    norm = {}
    for k in raw:
        mean, std = [
            torch.tensor(stats[k][field], dtype=torch.float32, device="cuda")
            for field in ("mean", "std")
        ]
        norm[k] = (raw[k] - mean) / (std + 1e-8)
    s = p.prepare_state(norm)
    a = p.prepare_action(norm)
    end = torch.empty(N, dtype=torch.long)
    for e in DATA["episodes"][:85]:
        top = e["start"] + e["frames"]
        end[e["start"] : top] = top - 1
    ids = torch.arange(N)[:, None] + torch.arange(50)
    ok = (ids <= end[:, None]).cuda()
    ids = torch.minimum(ids, end[:, None]).cuda()
    sample = pre({STATE: raw[STATE][:B], "action": raw["action"][ids[:B]], "task": [TASK] * B})
    assert torch.allclose(sample[STATE], norm[STATE][:B], atol=1e-6)
    assert torch.allclose(sample["action"], norm["action"][ids[:B]], atol=1e-6)
    spec = read(CACHE / "cache.json")
    assert spec["base"] == BASE_HASH and spec["split"] == digest(DEST / SPLIT)
    fp = CACHE / "train.bf16"
    assert spec["sha256"] == digest(fp)
    emb = (
        torch.from_file(str(fp), shared=False, size=N * 64 * 960, dtype=DT).view(N, 64, 960).cuda()
    )
    return s, a, ids, ok, emb, sample


def sdpa(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
    q, k, v = [x.transpose(1, 2) for x in [query_states, key_states, value_states]]
    g = q.shape[1] // k.shape[1]
    return (
        F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(g, 1),
            v.repeat_interleave(g, 1),
            attn_mask=attention_mask[:, None],
            dropout_p=0.0,
        )
        .transpose(1, 2)
        .reshape(batch_size, -1, q.shape[1] * head_dim)
    )


class Engine:
    def __init__(self, bundle, data, mode, steps):
        self.policy = p = bundle[0]
        p.train()
        self.mode = mode
        self.net = m = p.model
        self.vision = m.vlm_with_expert
        self.params = [v for v in p.parameters() if v.requires_grad]
        self.states, self.actions, self.ids, self.ok, self.vision_cache, sample = data
        self.idx = torch.arange(B, device="cuda")
        self.t = torch.ones(B, device="cuda") * 0.45
        self.noise = torch.randn(B, 50, 32, device="cuda")
        self.lr = torch.tensor(1e-4, device="cuda")
        self.optim = torch.optim.AdamW(
            self.params,
            lr=self.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=1e-10,
            capturable=True,
            fused=True,
        )
        # Используем исходный LambdaLR LeRobot без выполнения лишних шагов оптимизации.
        cfg = p.config.get_scheduler_preset()
        cfg.num_decay_steps = steps
        cfg.num_warmup_steps = 300
        dummy = torch.optim.SGD([torch.zeros(1)], lr=1e-4)
        lr_fn = cfg.build(dummy, steps).lr_lambdas[0]
        self.rates = torch.tensor(
            [lr_fn(i) * 1e-4 for i in range(steps)], dtype=torch.float32, device="cuda"
        )
        self.order = samples(steps).cuda()
        torch.manual_seed(SEED)
        self.times = m.sample_time(B * steps, torch.device("cuda")).view(steps, B)
        self.sampling = torch.Generator(device="cuda").manual_seed(SEED)
        assert not m.add_image_special_tokens and not m.prefix_length
        with torch.no_grad(), autocast():
            self.lang = self.vision.embed_language_tokens(sample[OBS_LANGUAGE_TOKENS]) * math.sqrt(
                960
            )
            self.scale = torch.tensor(math.sqrt(960), device="cuda", dtype=DT)
            mask = sample[OBS_LANGUAGE_ATTENTION_MASK]
            valid = torch.cat(
                [
                    torch.ones(B, 64, device="cuda", dtype=torch.bool),
                    mask,
                    torch.ones(B, 51, device="cuda", dtype=torch.bool),
                ],
                1,
            )
            att = torch.zeros_like(valid, dtype=DT)
            att[:, -51:] = 1
            self.mask = make_att_2d_masks(valid, att)
            self.positions = valid.long().cumsum(1) - 1
        if mode == "graph-sdpa":
            self.vision.get_attention_interface = lambda: sdpa
        self.graph = None

    def loss(self):
        # Эквивалент SmolVLA.forward для фиксированной фразы без пустых камер.
        # Переменная часть префикса включает обучаемую state_proj.
        state = self.states[self.idx]
        actions = self.actions[self.ids[self.idx]]
        valid = self.ok[self.idx]
        m = self.net
        prefix = torch.cat(
            [self.vision_cache[self.idx] * self.scale, self.lang, m.state_proj(state)[:, None]], 1
        )
        t = self.t[:, None, None]
        x = m.action_in_proj(t * self.noise + (1 - t) * actions)
        code = create_sinusoidal_pos_embedding(
            self.t,
            self.vision.expert_hidden_size,
            m.config.min_period,
            m.config.max_period,
            device=x.device,
        ).to(x.dtype)
        suffix = m.action_time_mlp_out(
            F.silu(m.action_time_mlp_in(torch.cat([x, code[:, None].expand_as(x)], 2)))
        )
        (_, out), _ = self.vision.forward(
            attention_mask=self.mask,
            position_ids=self.positions,
            inputs_embeds=[prefix, suffix],
            use_cache=False,
        )
        pred = m.action_out_proj(out[:, -50:].float())
        diff = F.mse_loss(self.noise - actions, pred, reduction="none")[:, :, :6]
        return (diff * valid.unsqueeze(-1)).sum() / (valid.sum() * 6).clamp_min(1)

    def parity(self, pre):
        # Реальные кадры, включая конец эпизода, с независимым декодированием LeRobot.
        ds = LeRobotDataset(
            DATA["dataset_id"],
            root=DEST.resolve(),
            episodes=DATA["train_episode_indices"],
            video_backend="pyav",
            delta_timestamps={"action": [k / 30 for k in range(50)]},
        )
        index = [0, 15, 48, DATA["episodes"][0]["frames"] - 1, 11630, 17733, 25000, N - 1]
        self.idx.copy_(torch.tensor(index))
        frames = [ds[i] for i in index]
        batch = pre(
            {
                **{
                    k: torch.stack([r[k] for r in frames])
                    for k in [WRIST, STATE, "action", "action_is_pad"]
                },
                "task": [TASK] * B,
            }
        )
        assert torch.equal(self.ok[self.idx], ~batch["action_is_pad"].cuda())
        assert torch.allclose(self.states[self.idx, :6], batch[STATE], atol=1e-6)
        assert torch.allclose(self.actions[self.ids[self.idx], :6], batch["action"], atol=1e-6)
        orig = self.vision.get_attention_interface
        if self.mode == "graph-sdpa":
            self.vision.get_attention_interface = lambda: self.vision.eager_attention_forward
        with autocast():
            ref, _ = self.policy(batch, noise=self.noise, time=self.t)
        ref.backward()
        layers = [
            self.net.state_proj.weight,
            self.net.action_out_proj.weight,
            self.net.action_in_proj.weight,
        ]
        grads = [v.grad.detach().clone() for v in layers]
        self.optim.zero_grad(set_to_none=True)
        self.vision.get_attention_interface = orig
        with autocast():
            calc = self.loss()
        calc.backward()
        cos = [
            float(F.cosine_similarity(v.grad.flatten().float(), g.flatten().float(), dim=0))
            for v, g in zip(layers, grads)
        ]
        self.optim.zero_grad(set_to_none=True)
        out = dict(
            reference=float(ref.detach()), fast=float(calc.detach()), grad_cosine=cos, indices=index
        )
        print("parity", out, flush=True)
        if min(cos) < 0.99 or abs(out["fast"] / out["reference"] - 1) > 0.005:
            raise ValueError(out)
        return out

    def body(self):
        self.optim.zero_grad(set_to_none=True)
        with autocast():
            self.value = self.loss()
        self.value.backward()
        self.norm = torch.nn.utils.clip_grad_norm_(self.params, 10.0, foreach=True)
        self.optim.step()

    def start(self):
        initial = [v.detach().cpu().clone() for v in self.params]
        self.lr.zero_()
        # Прогрев в отдельном потоке. Восстановление и весов, и состояния AdamW перед шагом 1.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.body()
        torch.cuda.current_stream().wait_stream(stream)
        if self.mode != "eager":
            self.graph = torch.cuda.CUDAGraph()
            self.optim.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph, stream=stream):
                self.body()
        with torch.no_grad():
            for v, src in zip(self.params, initial):
                v.copy_(src)
            for st in self.optim.state.values():
                for tensor in st.values():
                    tensor.zero_()
        torch.cuda.synchronize()
        self.sample_param = self.net.action_out_proj.weight
        self.probe = self.sample_param.detach().clone()

    def step(self, i):
        self.idx.copy_(self.order[i])
        self.t.copy_(self.times[i])
        self.noise.normal_(generator=self.sampling)
        self.lr.copy_(self.rates[i])
        if self.graph is None:
            self.body()
        else:
            self.graph.replay()
        return torch.stack((self.value.detach(), self.norm.detach()))

    def check(self, count):
        assert int(self.optim.state[self.sample_param]["step"]) == count
        assert not torch.equal(self.probe, self.sample_param)
        assert torch.isfinite(self.sample_param).all()
