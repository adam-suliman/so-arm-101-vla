"""SmolVLA с обучаемым зрительным адаптером для девяти запястных кадров.

Интерфейс входа — последовательность измеренных q и RGB. Обучение использует
вспомогательный пространственный надзор. В рабочем процессе нет параметров
камеры, функции IK, карты коврика, границ цветов или аналитики по азимутам.
"""

from __future__ import annotations
import json
import math
import time
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from simv4_budget import OUT, ROOT, check
import simv4_smol as s
from simv4_marks_net import MarkNet
from src.benchmark_sources import matches_source
from src.simv4_manifest import digest
from safetensors.torch import load_file


def read(path):
    return json.loads(path.read_bytes())


def sensor_weights():
    choice = read(OUT / "marksselect/choice.json")
    model = OUT / choice["selected"]["network"]
    assert digest(model / "best.safetensors") == choice["weights"][model.name]
    return model


class SoftEye(nn.Module):
    """Сеть тепловых карт и обученная на синтетике проекция. Вход (N,9,120,160,3)."""

    def __init__(self):
        super().__init__()
        path = sensor_weights()
        self.marks = MarkNet()
        self.marks.load_state_dict(load_file(str(path / "best.safetensors")))
        self.marks.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    def forward(self, pixels):
        assert pixels.shape[1:] == (9, 120, 160, 3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            uv, score = self.marks.read(pixels.flatten(0, 1))
        return uv.view(-1, 9, 4, 2), score.view(-1, 9, 4)


def select(score):
    """Номер лучшего кадра для двух частей задания. На оценку координат влияют и другие виды."""
    s = torch.stack((score[:, :, :3].mean(2), score[:, :, 3]), dim=2)
    return s.max(1)


def choose(x, ids):
    return torch.gather(
        x, 1, ids.reshape(*ids.shape, *([1] * (x.ndim - 2))).expand(-1, -1, *x.shape[2:])
    )


def image_tokens(policy, pixels, ids):
    x = choose(pixels, ids).flatten(0, 1).permute(0, 3, 1, 2).float().div_(255.0)
    images = policy.prepare_images({s.CAM: x})[0][0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        visual = policy.model.vlm_with_expert.embed_image(images)
    assert visual.shape[1:] == (16, 960)
    return visual.reshape(-1, 2, 2, 2, 2, 2, 960).mean((3, 5)).reshape(-1, 2, 4, 960).bfloat16()


class Embed(nn.Module):
    """Дифференцируемая проекция обученных контрольных точек и агрегация между кадрами."""

    def __init__(self):
        super().__init__()
        with np.load(sensor_weights() / "mapping.npz", allow_pickle=False) as z:
            self.register_buffer("nominal", torch.tensor(z["nominal"], dtype=torch.float32))
            self.register_buffer(
                "proj", torch.tensor(z["weights"][:, [0, 0, 0, 1]], dtype=torch.float32)
            )
        i, j = torch.triu_indices(5, 5)
        self.register_buffer("i", i)
        self.register_buffer("j", j)
        self.register_buffer("grid", torch.tensor([79.5, 59.5]))
        self.register_buffer(
            "state_center", torch.tensor(s.normalize_q(np.zeros((1, 6)))[0], dtype=torch.float32)
        )
        self.register_buffer(
            "state_slope",
            torch.tensor(
                (s.normalize_q(np.ones((1, 6))) - s.normalize_q(np.zeros((1, 6))))[0],
                dtype=torch.float32,
            ),
        )

    def forward(self, q, uv, scores):
        ids = select(scores).indices
        u = (q - self.nominal)[..., :5] * 100.0
        state = choose(q, ids) * self.state_slope + self.state_center
        bias = torch.ones_like(u[:, :, :1])
        basis = torch.cat((bias, u, u[..., self.i] * u[..., self.j]), -1)
        uv = (uv - self.grid) / 80.0
        f = torch.cat((torch.ones_like(uv[..., :1]), uv), -1)
        v = (f[..., None] * basis[:, :, None, None, :]).flatten(-2)
        num = torch.einsum("bjpc,jpck->bjpk", v, self.proj[..., :63, :])
        den = torch.einsum("bjpc,jpck->bjpk", v[..., 21:], self.proj[..., 63:, :])
        hidden = (num / (1.0 + den).clamp_min(0.005)).clamp(-3.0, 3.0)

        def robust(z, weight, best):
            init = choose(z, best[:, None])
            w = (weight / weight.amax(1, keepdim=True).clamp_min(0.1)).pow(10).unsqueeze(-1)
            for _ in range(3):
                diff = (z - init).square().mean(-1, keepdim=True)
                share = w / (1.0 + diff / 0.000225)
                init = (z * share).sum(1, keepdim=True) / share.sum(1, keepdim=True).clamp_min(
                    1.0e-9
                )
            return init[:, 0]

        shape = robust(hidden[:, :, :3].flatten(2), scores[:, :, :3].mean(-1), ids[:, 0]).reshape(
            -1, 3, 2
        )
        point = robust(hidden[:, :, 3], scores[:, :, 3], ids[:, 1])
        # Представление оси инвариантно к перестановке её концов.
        dx, dy = F.normalize(shape[:, 1] - shape[:, 2], dim=-1, eps=1.0e-5).unbind(-1)
        center = 0.55 * shape[:, 0] + 0.225 * (shape[:, 1] + shape[:, 2])
        axis = torch.stack([dx * dx - dy * dy, 2 * dx * dy], -1)
        goal = torch.zeros_like(axis)
        role = torch.ones_like(center[:, :1])
        rep = torch.stack(
            (torch.cat([center, axis, -role], 1), torch.cat([point, goal, role], 1)), 1
        )
        return state.flatten(0, 1), rep.flatten(0, 1)


def angles_encode(y, role):
    """Периодический код разворота. Остальные углы абсолютные, в радианах."""
    factor = role[:, None] + 3.0
    a = y[..., 4] * factor
    return torch.cat([y[..., :4], torch.stack((torch.cos(a), torch.sin(a)), 2), y[..., 5:6]], 2)


def angles_decode(out, role):
    # Общая ветвь окружности для последовательных фаз, без скачка у границы углов.
    pair = out[..., 4:6]
    x, y = pair.unbind(-1)
    c = pair.mean(1, keepdim=True)
    a, b = c.unbind(-1)
    angle = (torch.atan2(b, a) + torch.atan2(a * y - b * x, a * x + b * y)) / (role[:, None] + 3.0)
    return torch.cat([out[..., :4], angle[..., None], out[..., 6:7]], 2)


class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(20, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, 24),
        )
        i, j = torch.triu_indices(5, 5)
        self.register_buffer("i", i)
        self.register_buffer("j", j)

    def forward(self, p):
        raw = torch.cat([p, p[:, self.i] * p[:, self.j]], 1)
        return torch.cat([raw, p[:, :4]], 1) + self.model(raw)


class EyePolicy(s.KeyPolicy):
    def __init__(self, policy, depth):
        super().__init__(policy, depth)
        self.bank = Bank().cuda()
        self.mean = torch.zeros(7, device="cuda")
        self.std = torch.ones(7, device="cuda")
        self.trainable = [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def forward(self, visual, q, p):
        # Только шесть показаний сустава передаются в state_proj. Визуальные
        # признаки участвуют в запросах движений, их проекция обучается по командам.
        m = self.net
        b = q.shape[0]
        summary = self.bank(p)
        design = torch.cat([self.codes.expand(b, -1, -1), summary[:, None].expand(-1, 4, -1)], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = m.state_proj(F.pad(q, (0, 26)))[:, None]
            prefix = torch.cat((visual * math.sqrt(960), self.lang.expand(b, -1, -1), state), dim=1)
            act = m.action_in_proj(design)
            suffix = m.action_time_mlp_out(
                F.silu(m.action_time_mlp_in(torch.cat([act, self.t1.expand_as(act)], 2)))
            )
            (_, out), _ = self.vision.forward(
                attention_mask=self.mask.expand(b, -1, -1),
                position_ids=self.pos.expand(b, -1),
                inputs_embeds=[prefix, suffix],
                use_cache=False,
            )
        return m.action_out_proj(out.float())[..., :7]

    def decode(self, y, rep):
        return angles_decode(y * self.std + self.mean, rep[:, -1])


class Service:
    """Источник ответа на один обзор. Никакой информации о сцене через канал не поступает."""

    def __init__(self, checkpoint):
        import cv2

        cv2.setNumThreads(1)
        where = OUT / checkpoint
        spec = read(where / "info.json")
        for filename, sha in spec["sources"].items():
            if not matches_source(filename, digest(ROOT / filename), sha):
                raise ValueError("Изменился " + filename)
        self.sha = digest(where / "best.safetensors")
        assert self.sha == read(where / "result.json")["weights_sha256"]
        check(4500, 3980, 1150, commit=4000)
        s.resource_setup(2620)
        self.policy = s.base_policy().cuda()
        self.policy.config.resize_imgs_with_padding = (256, 256)
        self.sensor = SoftEye().cuda().eval()
        self.embed = Embed().cuda().eval()
        self.model = EyePolicy(self.policy, spec["config"]["depth"])
        self.model.restore(load_file(str(where / "best.safetensors")))
        self.model.eval().requires_grad_(False)
        self.threshold = float(read(OUT / "marksselect/choice.json")["selected"]["threshold"])

    @torch.no_grad()
    def predict(self, frames):
        import cv2

        assert len(frames) == 9
        t = time.perf_counter()
        h = hashlib.sha256()
        for _, img in frames:
            h.update(img)
        sha = h.hexdigest()
        rgb = np.stack(
            [cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA) for _, im in frames]
        )
        q = torch.as_tensor(np.stack([r[0] for r in frames]), dtype=torch.float32, device="cuda")[
            None
        ]
        images = torch.as_tensor(rgb, device="cuda")[None]
        uv, scores = self.sensor(images)
        conf, ids = select(scores)
        co = conf[0].tolist()
        common = dict(rgb_sha256=sha, confidence=co, indices=ids[0].tolist())
        if co[0] < 0.4:
            return dict(error="rabbit_missing", **common)
        if co[1] < self.threshold:
            return dict(error="target_missing", **common)
        states, features = self.embed(q, uv, scores)
        visual = image_tokens(self.policy, images, ids).flatten(0, 1)
        torch.cuda.synchronize()
        mid = time.perf_counter()
        key = (
            self.model.decode(self.model(visual, states, features), features)
            .cpu()
            .numpy()
            .reshape(8, 6)
        )
        if not np.isfinite(key).all():
            return dict(error="nonfinite_actions", **common)
        return dict(
            **common,
            actions=key.tolist(),
            vision_ms=(mid - t) * 1000,
            policy_ms=(time.perf_counter() - mid) * 1000,
        )
