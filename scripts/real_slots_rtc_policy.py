"""RTC для одноступенчатого slots-4. Загружается только в CUDA-процессе."""

import hashlib
import time

import numpy as np
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from simv4_slots_model import Wrist
from src.simv4_horizon import state, POSE_SCALE, POSE_OFFSET, HORIZON, STRIDE
from src.simv4_slot_clock import reference
from src.slots_rtc import OVERLAP, MAX_PREFIX, validate_prefix


class GraphRTC(RTCProcessor):
    """Динамический хвост и маска с постоянными адресами для CUDA Graph."""

    def __init__(self, config):
        super().__init__(config)
        self.tail = torch.zeros((1, HORIZON, 32), device="cuda")
        self.mask = torch.zeros(HORIZON, device="cuda")
        self.masks = {
            d: RTCProcessor.get_prefix_weights(self, d, OVERLAP, HORIZON).cuda()
            for d in range(1, MAX_PREFIX + 1)
        }

    def set_prefix(self, prefix, delay):
        validate_prefix(prefix, delay)
        if prefix is None:
            self.mask.zero_()
            self.tail.zero_()
            return
        # Те же единицы, что и у выхода flow matching. Только первые шесть
        # каналов декодируются как суставы. Код времени на входе не меняем.
        norm = ((np.asarray(prefix) - POSE_OFFSET) / POSE_SCALE).astype(np.float32)
        self.tail[0, :OVERLAP, :6].copy_(torch.from_numpy(norm))
        self.mask.copy_(self.masks[delay])

    def get_prefix_weights(self, start, end, total):
        if end != OVERLAP or total != HORIZON:
            raise ValueError("Изменился горизонт RTC")
        return self.mask

    def denoise_step(
        self,
        x_t,
        prev_chunk_left_over,
        inference_delay,
        time,
        original_denoise_step_partial,
        execution_horizon=None,
    ):
        # LeRobot запрашивает веса внутри denoise_step. Маска уже содержит
        # фактическую длину префикса этого запроса, включая нулевую при старте.
        return super().denoise_step(x_t, self.tail, 0, time, original_denoise_step_partial, OVERLAP)


class RtcWrist(Wrist):
    def __init__(self, checkpoint, budget=2640):
        super().__init__(checkpoint, budget)
        if self.args.denoise != 1 or self.policy.config.num_steps != 1:
            raise ValueError("RTC slots-4 рассчитан на один шаг Euler")
        cfg = RTCConfig(
            enabled=True,
            execution_horizon=OVERLAP,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
            max_guidance_weight=1.0,
        )
        self.guide = GraphRTC(cfg)
        self.policy.config.rtc_config = self.policy.model.config.rtc_config = cfg
        self.policy.rtc_processor = self.policy.model.rtc_processor = self.guide

    @torch.no_grad()
    def act(self, q, rgb, features, index, *, prefix=None, delay=0):
        stamp = time.perf_counter()
        self.guide.set_prefix(prefix, delay)
        if self.graph is None:
            if prefix is not None or index != 0:
                raise ValueError("Сначала нужен прогрев без префикса")
            result = super().act(q, rgb, features, index)
            self._verify_graph(np.asarray(result["actions"]))
            return result
        # Повторяем входы неизменённого Wrist.act. Его контрольный unit.sample
        # не знает о RTC и проверяется только при прогреве без префикса.
        state_now = state(q, features, index)
        x = torch.as_tensor(state_now[None], device="cuda")
        slots = torch.tensor([index // STRIDE], dtype=torch.long, device="cuda")
        batch = self.unit.inputs(rgb[None], x)
        code = self.unit.code(x, slots)
        self.z.copy_(code)
        for key, val in batch.items():
            self.buf[key].copy_(val)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.visual.copy_(self._encode(batch))
        self.graph.replay()
        values = self.pred[0].float().cpu().numpy() * POSE_SCALE + POSE_OFFSET
        code_np = code[0].float().cpu().contiguous().numpy()
        if index in (0, 130, 300):
            np.testing.assert_allclose(
                reference(state_now, index, self.args.clock, self.args.hint),
                code_np,
                atol=1e-6,
                rtol=0.0,
            )
        if values.shape != (HORIZON, 6) or not np.isfinite(values).all():
            raise ValueError("Некорректный выход RTC")
        return dict(
            actions=values.tolist(),
            ms=(time.perf_counter() - stamp) * 1000,
            initial_sha=hashlib.sha256(code_np.tobytes()).hexdigest(),
        )

    def _verify_graph(self, base):
        """До подключения руки проверяем весь переход, свободный хвост и сброс."""
        test = base[:OVERLAP] + 0.013
        for d in (1, MAX_PREFIX, 0):
            self.guide.set_prefix(test if d else None, d)
            self.graph.replay()
            got = self.pred[0].float().cpu().numpy() * POSE_SCALE + POSE_OFFSET
            expected = base.copy()
            if d:
                w = RTCProcessor.get_prefix_weights(self.guide, d, OVERLAP, HORIZON).numpy()
                expected[:OVERLAP] += (test - base[:OVERLAP]) * w[:OVERLAP, None]
            np.testing.assert_allclose(got, expected, atol=2e-6, rtol=0.0)
